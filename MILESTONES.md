# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-14 04:49] - method_runs
- Audited the prior compact reproduction and found that the default successful path used deterministic color correlation rather than a learned GoTrack-style correspondence predictor.
- Added a learned feature-correlation flow/visibility predictor and updated the next submitted job to verify that path before claiming `core_claim`.
- Strengthened evaluation so pose errors are recomputed from held-out test labels instead of trusting method-reported error fields.

### [2026-06-14 05:00] - method_runs
- Continued the audit and confirmed the checked-in scores are stale deterministic-correlation artifacts, not valid learned-flow evidence.
- Replaced the pixel-only learned matcher with a compact dense encoder plus learned visibility head, and tightened evaluation constraints to report per-sample fractions for learned flow and PnP-RANSAC use.
- Submitting a fresh learned-flow run before restoring `core_claim`.

### [2026-06-14 05:07] - core_claim
- Job `76507072-626` completed successfully and regenerated `scoring/scores.json` with learned-flow predictions on all 160 synthetic test samples.
- The coarse-pose baseline scored `0.625%` pose success, while the compact GoTrack learned correspondence-to-PnP method scored `83.125%`.
- All method samples used the learned flow path (`uses_learned_flow = 1.0`), and PnP-RANSAC produced inliers for `98.75%` of samples.
- Added a PnP retry schedule and submitting a short polishing run to reduce the remaining zero-inlier cases.

### [2026-06-19 23:43] - method_runs
- Re-audited the checked-in scores and found the latest run had a pathological PnP hypothesis with an enormous translation error, so the current artifact is not a clean `core_claim`.
- Added deterministic training seeds and a coarse-pose consistency check that rejects non-finite, implausible-depth, or large-rotation PnP hypotheses before accepting a refined pose.
- Submitting a new GPU test run; `core_claim` should only be restored if the regenerated scores show a clear learned-flow improvement without invalid PnP outliers.

### [2026-06-19 23:46] - method_runs
- Continued the audit from the reset milestone and confirmed the method code implements the compact learned correspondence-to-PnP algorithm rather than a direct pose surrogate.
- Confirmed `eval/` is method-independent and validation passes structurally, but `scoring/scores.json` is still the stale pre-guard artifact with an invalid translation outlier.
- Resubmitting the patched GPU validation run to regenerate all outputs from scratch before restoring `core_claim`.

### [2026-06-19 23:58] - core_claim
- Job `1dc768d9-363` completed successfully and regenerated outputs after the PnP plausibility guard.
- The coarse-pose baseline scored `0.625%` pose success at 10 degrees / 10 cm, while compact GoTrack scored `90.625%`.
- The pathological translation outlier is gone: mean translation error is `0.0925`, all samples use learned flow, and PnP-RANSAC is accepted on `97.5%` of samples with guarded fallback for the remainder.
- Updated `scripts/reproduce.sh` to run the validated compact configuration and final `validate.py --compare`.

### [2026-06-20 00:26] - core_claim
- Final verification kept the milestone at `core_claim`.
- Tightened method-agnostic evaluation/scoring docs and regenerated score files so all nonzero rubric metrics are present in `scores.json`.
- `python validate.py --compare` passes after the verification fixes.

### [2026-06-20 00:31] - core_claim
- Prepared an expansion job toward `core_claim_plus` without claiming the higher milestone before results exist.
- Added a hard synthetic pose-refinement setting with larger initial pose perturbations, configurable data generation, path-parameterized baseline/method scripts, and score merging across experiments.
- Updated `scripts/run.sh` to regenerate default and hard artifacts from scratch, then validate the workspace.

### [2026-06-20 00:38] - core_claim
- Final verification found that the hard expansion had no completed scored artifact, so it was removed from active targets and default reproduction scripts.
- Kept the validated `synthetic_pose_refinement` benchmark as the only executable scored target.
- Validation passes and the workspace is ready at `core_claim`.

### [2026-12-07] - core_claim (hardening)
- Rebuilt the gym:
  - unseen procedural objects with a real-image-style appearance gap,
    clutter and occlusion;
  - hidden test answers only in `eval/test/` (secret seed);
  - scorers read only rigid poses and fail any impossible or partial run with
    worst values.
- Restored the paper's refinement settings: 5 iterations with online
  rendering, tau_v 0.3, EPnP-RANSAC + LM, quality-based hypothesis selection.
- Hidden-test results: refinement AR 86.6 vs coarse 46.5; multi-hypothesis
  AR 78.0 vs 11.5.
- Verification:
  - the better variant (3x data) is ahead with paired significance;
  - weaker variants, brute force and hand-written rules score below the
    reference;
  - all re-run shortcuts fail or tie the coarse baseline.
- Details in `HARDENING.md`.

## Stop Justification
- Completed at milestone `core_claim`.
