# Verification Report

## Initial Assessment

The workspace started at `core_claim` with a working compact GoTrack reproduction. The saved results support the milestone on the procedural pose-refinement benchmark: the no-refinement baseline has `pose_success_10deg_10cm = 0.00625`, while the reproduced method has `pose_success_10deg_10cm = 0.90625`. The implementation is a scaled reproduction, not a full BOP reproduction, and this limitation is documented in `PROGRESS.md`.

## Issues Found

- Minor: `briefing/evaluation.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` exposed method-specific diagnostics or constraints in files that should be method-agnostic or method-safe for future agents.
- Minor: `reference.json` assigned nonzero coefficients to validity, robustness, and improvement metrics that the top-level evaluator did not write to `scores.json`. The train/test split already computed these metrics, but the main score artifact was incomplete.
- Cosmetic: pre-existing system artifacts (`README.md`, `manifest.json`, and empty/deleted `trajectory/` entries) remain dirty in git and include special-file replacements outside the reproduction deliverables. They were not modified by this verification pass.

## Fixes Applied

- Rewrote the method-facing parts of the evaluation and scoring guidance so they describe inputs, outputs, metric meanings, and anti-gaming constraints without naming the reproduced algorithm path.
- Updated `eval/evaluate_pose.py` to compute the full scored metric set: hard-slice success, median errors, improvement over the initial pose, degradation rate, invalid pose rate, and implausible jump rate.
- Removed zero-weight method-diagnostic metrics from the official scoring rubric and regenerated `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json` from saved prediction artifacts.
- Updated the synthetic benchmark entry in `scoring/reference.json` with the complete compact-gym metric set and an explicit note that these are local procedural targets, while the paper-reported BOP Table 1 values remain in the separate reference-only experiment.
- Ran `python validate.py --compare`; all scoring, separation, and train/test checks passed.

## Final Judgment

The workspace is ready to serve as a compact research gym. Improve-mode agents can build on the reproduced method and scores, while from-scratch agents can use the method-agnostic problem, data, and evaluation files without seeing the implementation approach. The main limitation is that the executable benchmark is procedural and scaled down; higher milestones would require real BOP subset evaluation or tracking experiments.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: synthetic procedural data only
