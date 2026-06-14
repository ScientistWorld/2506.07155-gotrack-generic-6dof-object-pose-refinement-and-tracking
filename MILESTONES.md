# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-14 00:00] - method_runs
- Implemented the GoTrack pose-refinement computation on a procedural RGB-D benchmark: template-to-frame flow/visibility, template-depth lifting to 2D-3D correspondences, and EPnP inside RANSAC with LM refinement.
- Added a no-refinement coarse-pose baseline and a method-agnostic evaluator that reads prediction artifacts.

### [2026-06-14 00:00] - core_claim
- A completed compute job showed the scaled GoTrack correspondence-to-PnP pipeline improves the coarse-pose baseline on the synthetic pose-refinement benchmark.
- Baseline pose success at 10 degrees / 10 cm was 0.625%; the compact GoTrack reproduction reached 100.0% with `uses_pnp_ransac = 1.0`.
- This supports the core claim at reduced scale: dense template-to-frame correspondences plus visibility can refine coarse 6DoF object poses through PnP-RANSAC.

## Stop Justification
- Not stopped. Current packaged environment is being re-verified for `core_claim`.
