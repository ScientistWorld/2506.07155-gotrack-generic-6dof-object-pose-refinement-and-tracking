# Train/Test Evaluation Design Notes

Checked the existing train/test split, wrapper scripts, metric schema, and score-stub state.

Changes made:

- Replaced the raw even/odd sample split with a stratified split by initial rotation error in both `eval/train/` and `eval/test/`. This keeps train and test difficulty closer while preserving disjoint slices.
- Added pose-derived anti-shortcut metrics to both slices: hard-case success, median errors, mean improvement over the coarse pose, degradation rate, invalid pose rate, and implausible jump rate.
- Set self-reported `uses_pnp_ransac` and `uses_learned_flow` to diagnostic-only scoring coefficients because a future method can spoof those fields without doing the paper's computation.
- Added required metric descriptions in `scoring/reference.json` and shifted most experiment weight to the executable synthetic benchmark.
- Confirmed `scripts/evaluate_test.sh` calls `eval/test/`, writes `scoring/scores_test.json`, and does not write train or legacy score files.
- Confirmed there are no train/test cross-imports and no `scoring/scores_train.json` or `scoring/scores_test.json` stubs.
- Confirmed `bash -n` passes for both `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`.

Runtime concerns for the next iteration:

- The evaluator still reads `data/synthetic/test.npz`, which contains target poses for scoring. If future ResearchGym packaging exposes that NPZ unchanged to scientist agents, a method could game the benchmark by copying target poses. A stronger future design would split public method inputs from private scoring labels.
- The new metrics were added by source edit only, per this iteration's rules. The runner iteration should execute the train/test evaluators and inspect whether any metric saturates on the current reproduction.
- `scoring/TARGETS.md` still describes the old self-reported flags as constraint metrics, but that file was outside this iteration's allowed edit scope. The effective scoring constraints are now the pose-derived degradation, validity, and jump-rate metrics in `reference.json`.
- The paper BOP entry remains reference-only context, not an executable train/test target.
