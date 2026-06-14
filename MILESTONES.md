# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-14 04:49] - method_runs
- Audited the prior compact reproduction and found that the default successful path used deterministic color correlation rather than a learned GoTrack-style correspondence predictor.
- Added a learned feature-correlation flow/visibility predictor and updated the next submitted job to verify that path before claiming `core_claim`.
- Strengthened evaluation so pose errors are recomputed from held-out test labels instead of trusting method-reported error fields.

## Stop Justification
- Not stopped. A learned-flow verification job is being submitted.
