# Verification Report

## Initial Assessment

The workspace started at `core_claim` with a working compact GoTrack reproduction. The saved results support the milestone on the procedural pose-refinement benchmark: the no-refinement baseline has `pose_success_10deg_10cm = 0.00625`, while the reproduced method has `pose_success_10deg_10cm = 0.90625`. The implementation is a scaled reproduction, not a full BOP reproduction, and this limitation is documented in `PROGRESS.md`.

## Issues Found

- Minor: a harder pose-perturbation expansion had been added to docs, `reference.json`, and default scripts, but no completed `scores.json` result existed for that experiment. Leaving it as an active target would make the gym overstate what was reproduced.
- Minor: `briefing/problem.md` and `briefing/evaluation.md` contained avoidable implementation/default-artifact details in method-agnostic files.
- Minor: `scoring/EXPERIMENTS.md` listed experiments that were not present in `scoring/scores.json`, contrary to the gym contract.
- Limitation: the visible synthetic dataset contains evaluation-only labels and correspondence fields; `scoring/CONSTRAINTS.md` now explicitly forbids using them at inference time, but this compact gym does not hide them cryptographically.
- Cosmetic: pre-existing system artifacts (`README.md`, `manifest.json`, and empty/deleted `trajectory/` entries) remain dirty in git and include special-file replacements outside the reproduction deliverables. They were not modified by this verification pass.

## Fixes Applied

- Removed the unscored hard expansion from active targets, `scoring/reference.json`, `scoring/EXPERIMENTS.md`, `scripts/run.sh`, and `scripts/reproduce.sh`.
- Kept `synthetic_pose_refinement` as the sole executable scored experiment and restored its reference weight to `0.999`; the paper-reported BOP entry remains as low-weight context only.
- Clarified method-agnostic problem and evaluation text so it defines the task, output format, and metrics without naming the reproduced method artifact.
- Tightened `scoring/CONSTRAINTS.md` to mark target poses, correspondence fields, target masks/depth labels, sample IDs, and any held-out-label derivatives as unavailable to methods at inference time.
- Updated `PROGRESS.md` and `MILESTONES.md` to reflect that the hard expansion is future work, not a current milestone basis.
- Ran `python validate.py --compare`; all scoring, separation, and train/test checks passed.

## Final Judgment

The workspace is ready to serve as a compact research gym at `core_claim`. Improve-mode agents can build on the reproduced method and scores, while from-scratch agents can use the method-agnostic problem, data, and evaluation files without seeing the implementation approach. The main limitation is that the executable benchmark is procedural and scaled down; higher milestones would require completed additional settings, real benchmark subset evaluation, or tracking experiments.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: synthetic procedural data only
