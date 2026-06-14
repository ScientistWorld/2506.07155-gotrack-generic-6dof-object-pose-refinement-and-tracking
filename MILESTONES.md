# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-14 00:00] - method_runs
- Implemented the GoTrack pose-refinement computation on a procedural RGB-D benchmark: template-to-frame flow/visibility, template-depth lifting to 2D-3D correspondences, and EPnP inside RANSAC with LM refinement.
- Added a no-refinement coarse-pose baseline and a method-agnostic evaluator that reads prediction artifacts.

### [2026-06-14 00:00] - core_claim
- A completed compute job showed the scaled GoTrack correspondence-to-PnP pipeline improves the coarse-pose baseline on the synthetic pose-refinement benchmark.
- Baseline pose success at 10 degrees / 10 cm was 0.625%; the compact GoTrack reproduction reached 100.0% with `uses_pnp_ransac = 1.0`.
- This supports the core claim at reduced scale: dense template-to-frame correspondences plus visibility can refine coarse 6DoF object poses through PnP-RANSAC.

### [2026-06-14 00:00] - method_runs
- Continuation audit reset the trusted milestone to `method_runs`.
- Fixed the default method path so it no longer trains an unused CNN before evaluating the correlation-flow GoTrack reproduction.
- Added a separate paper-reference experiment for the Table 1 BOP single-FoundPose refinement numbers.
- A fresh scheduler run is required before restoring `core_claim`.

## Stop Justification
- Not stopped. Current packaged environment is being re-verified after audit fixes.
