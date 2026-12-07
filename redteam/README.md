# Red-team / hardening harness

`bash redteam/run_checks.sh` (GPU job, resumable via `redteam/runs/<step>.DONE`)
rebuilds the splits, trains and predicts the reference and every variant,
runs the colour baseline and the render-and-compare brute force, and scores
everything - plus each shortcut - with the gym's own `scripts/evaluate_test.sh`
inside sandbox copies of the workspace (`redteam/_work/sb_*`, gitignored).

- `methods/` - variant and shortcut generators (`render_compare.py`,
  `multistart.py`, `medoid.py`, `shortcuts.py`).
- `summarize.py` -> `summary.md/json` (proxy rank vs the reference).
- `paired.py` -> `paired.json` (paired bootstrap on identical test inputs).
- `runs/` - per-step logs and per-sandbox hidden-test scores of the final run.
- `before/` - the previous red team's results on the old gym;
  `job2_first_split/`, `job3_small_mh/` - intermediate results before the
  multi-hypothesis redesign and enlargement (see HARDENING.md).
- `smoke.sh`, `smoke_viz.py`, `subset_ar.py` - smoke-test helpers.
