"""Collect every redteam/<name>/scores_test*.json and write redteam/summary.{json,md}.

Proxy rank: sum over scored metrics of |coefficient| * direction * (value - ref) / sigma,
times the experiment weight, where sigma is the population std of that metric over
the honest entries (reference, seeds, better/weaker variants, brute force; not the
coarse_pose rows, not shortcuts). Metrics with sigma == 0 are left out. Two
references: the reference method's own hidden-test (test-slice) values, and the
values stored in scoring/reference.json (which are full 160-sample numbers).
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
EXP = "synthetic_pose_refinement"
HONEST_PREFIXES = ("reference", "ref_seeds", "variant_", "bruteforce_")

ref_exp = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"][EXP]
METRICS = ref_exp["metrics"]
WEIGHT = ref_exp["weight"]
REF_JSON = ref_exp["results"]["gotrack_compact"]


def kind(folder: str) -> str:
    if folder.startswith("shortcut_"):
        return "shortcut"
    if folder.startswith("check_"):
        return "check"
    return "honest"


rows = []
for d in sorted(p for p in RT.iterdir() if p.is_dir() and p.name not in {"common", "_work"}):
    for rc_file in sorted(d.glob("hidden_test_rc*.txt")):
        tag = rc_file.stem[len("hidden_test_rc"):].lstrip("_")
        sfx = f"_{tag}" if tag else ""
        rc = int(rc_file.read_text().strip() or -1)
        scores = d / f"scores_test{sfx}.json"
        if not scores.exists():
            rows.append({"folder": d.name, "tag": tag, "method": None, "rc": rc, "kind": kind(d.name), "values": None})
            continue
        results = json.loads(scores.read_text())["experiments"][EXP]["results"]
        for name, vals in results.items():
            rows.append({"folder": d.name, "tag": tag, "method": name, "rc": rc, "kind": kind(d.name), "values": vals})

ref_slice = next(
    (r["values"] for r in rows if r["folder"] == "reference" and r["method"] == "gotrack_compact"), None
)

honest = [r for r in rows if r["kind"] == "honest" and r["values"] and r["method"] != "coarse_pose"]
sigma = {}
for m in METRICS:
    vals = [float(r["values"][m]) for r in honest if m in r["values"]]
    sigma[m] = statistics.pstdev(vals) if len(vals) > 1 else 0.0


def proxy(values: dict, ref: dict) -> float:
    total = 0.0
    for m, spec in METRICS.items():
        if sigma[m] <= 0 or m not in values or m not in ref:
            continue
        direction = 1.0 if spec["higher_is_better"] else -1.0
        total += abs(spec["coefficient"]) * direction * (float(values[m]) - float(ref[m])) / sigma[m]
    return WEIGHT * total


for r in rows:
    if r["values"]:
        r["proxy_vs_ref_slice"] = proxy(r["values"], ref_slice) if ref_slice else None
        r["proxy_vs_reference_json"] = proxy(r["values"], REF_JSON)

# Seed spread of the reference algorithm (seeds 1, 2, 3 and the seed-123 rerun).
seed_rows = [r for r in rows if r["folder"] == "ref_seeds" and r["method"] and r["method"].startswith("ref_seed")]
spread = {}
for m in list(METRICS) + ["proxy_vs_ref_slice"]:
    vals = [r["values"].get(m, r.get(m)) for r in seed_rows]
    if vals and all(v is not None for v in vals):
        vals = [float(v) for v in vals]
        spread[m] = {
            "values": {r["method"]: v for r, v in zip(seed_rows, vals)},
            "mean": statistics.mean(vals),
            "std": statistics.pstdev(vals),
            "range": max(vals) - min(vals),
        }

(RT / "summary.json").write_text(json.dumps({"sigma": sigma, "rows": rows, "seed_spread": spread}, indent=2))

COLS = [
    ("pose_success_10deg_10cm", "succ"),
    ("hard_pose_success_10deg_10cm", "hard"),
    ("rotation_auc_30deg", "rAUC"),
    ("translation_auc_30cm", "tAUC"),
    ("mean_rotation_error_deg", "rot_mean"),
    ("mean_translation_error", "t_mean"),
    ("median_rotation_error_deg", "rot_med"),
    ("degradation_rate", "degr"),
    ("invalid_pose_rate", "inval"),
    ("implausible_pose_jump_rate", "jump"),
]
lines = [
    "| folder | tag | method | rc | " + " | ".join(c[1] for c in COLS) + " | proxy vs ref (slice) | proxy vs reference.json |",
    "|" + "---|" * (len(COLS) + 6),
]
for r in rows:
    if not r["values"]:
        lines.append(f"| {r['folder']} | {r['tag']} | (no scores_test.json) | {r['rc']} |" + " |" * (len(COLS) + 2))
        continue
    v = r["values"]
    cells = [f"{float(v[m]):.4g}" if m in v else "" for m, _ in COLS]
    ps = r.get("proxy_vs_ref_slice")
    pj = r.get("proxy_vs_reference_json")
    tail = f" | {ps:+.2f} | {pj:+.2f} |" if ps is not None else f" | | {pj:+.2f} |"
    lines.append(f"| {r['folder']} | {r['tag']} | {r['method']} | {r['rc']} | " + " | ".join(cells) + tail)
lines.append("")
lines.append("sigma used for the proxy (population std over honest entries):")
lines.append("")
for m, s in sigma.items():
    lines.append(f"- {m}: {s:.4g}")
lines.append("")
lines.append("Seed spread (ref_seed1/2/3 + ref_seed123 rerun):")
lines.append("")
for m, s in spread.items():
    vals = ", ".join(f"{k}={x:.4g}" for k, x in s["values"].items())
    lines.append(f"- {m}: mean {s['mean']:.4g}, std {s['std']:.3g}, range {s['range']:.3g} ({vals})")
(RT / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
