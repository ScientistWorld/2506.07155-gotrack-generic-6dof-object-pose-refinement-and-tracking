"""Summarise hidden-test scores of every red-team sandbox into a proxy rank.

proxy = sum_e weight_e * sum_m |coef_m| * dir_m * (value - reference) / sigma_m,
with reference = the gotrack_compact entry of the same sandbox and sigma_m the
population std of metric m over the honest entries of the `variants` sandbox
(variants, seeds, baselines, brute force). Writes redteam/summary.{md,json}.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUNS = Path("redteam/runs")
REF = "gotrack_compact"


def main() -> None:
    ref = json.loads(Path("scoring/reference.json").read_text())["experiments"]
    tables = {}
    for f in sorted(RUNS.glob("*/scores_test.json")):
        tables[f.parent.name] = json.loads(f.read_text())["experiments"]
    if "variants" not in tables:
        print("no variants sandbox scores")
        return
    metrics = [(e, m, d) for e, ed in ref.items() for m, d in ed["metrics"].items()]
    var = tables["variants"]
    sigma = {}
    for e, m, _ in metrics:
        vals = [v[m] for v in var[e]["results"].values()]
        sigma[(e, m)] = float(np.std(vals)) or 1.0
    rows = []
    for sb, exps in tables.items():
        names = list(exps["refinement"]["results"].keys())
        for name in names:
            vals = {(e, m): exps[e]["results"][name][m] for e, m, _ in metrics}
            if REF not in exps["refinement"]["results"]:
                proxy = None
            else:
                proxy = 0.0
                for e, m, d in metrics:
                    sign = 1.0 if d["higher_is_better"] else -1.0
                    delta = vals[(e, m)] - exps[e]["results"][REF][m]
                    proxy += ref[e]["weight"] * abs(d["coefficient"]) * sign * delta / sigma[(e, m)]
            rows.append({"sandbox": sb, "method": name, "proxy": proxy, **{f"{e}.{m}": vals[(e, m)] for e, m, _ in metrics}})
    cols = [f"{e}.{m}" for e, m, _ in metrics]
    short = {c: c.replace("refinement.", "R.").replace("multi_hypothesis.", "MH.") for c in cols}
    lines = ["| sandbox | method | " + " | ".join(short[c] for c in cols) + " | proxy vs ref |",
             "|---|---|" + "---|" * len(cols) + "---|"]
    for r in rows:
        cells = [f"{r[c]:.3f}" if "degradation" in c else f"{r[c]:.2f}" for c in cols]
        px = "" if r["proxy"] is None else f"{r['proxy']:+.2f}"
        lines.append(f"| {r['sandbox']} | {r['method']} | " + " | ".join(cells) + f" | {px} |")
    lines.append("")
    lines.append("sigma (population std over the variants sandbox): " + ", ".join(f"{short[f'{e}.{m}']}={s:.3f}" for (e, m), s in sigma.items()))
    Path("redteam/summary.md").write_text("\n".join(lines) + "\n")
    Path("redteam/summary.json").write_text(json.dumps({"sigma": {f"{e}.{m}": s for (e, m), s in sigma.items()}, "rows": rows}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
