# Progress

## What Works

- Read the GoTrack paper and identified the core reproducible claim: template-to-frame flow and visibility can refine coarse 6DoF object poses through 2D-3D correspondences and PnP-RANSAC.
- Cloned the official GoTrack repository into `method/gotrack_official/` for reference.
- Implemented a compact GoTrack-style reproduction on a procedural RGB-D pose-refinement benchmark.
- Added an independent evaluator that reads method and baseline prediction artifacts, recomputes pose errors from the held-out test dataset, and writes `scoring/scores.json`.
- Continuation audit found the method and evaluator separation sound, but tightened the default method path to avoid training an unused CNN before running the all-pairs flow estimator.
- Current iteration found that the deterministic all-pairs color matcher was too weak as a milestone basis. The default submitted path now trains a compact dense encoder and learned visibility head before applying the unchanged depth-lifting and PnP-RANSAC pose stage.

## Results Achieved

Paper reference: Table 1 reports that GoTrack refinement of a single FoundPose hypothesis improves the seven-core-BOP average from FoundPose `ARMSPD=52.2, AR=37.2` to GoTrack `ARMSPD=66.4, AR=56.0`, while still using one neural network. The runnable local benchmark is a scaled procedural substitute because full BOP data, CAD assets, DINOv2/CroCoV2 training, and leaderboard-scale evaluation are too large for the first portable reproduction.

CPU job `28c4a43f-adb` completed with exit code 0 and validated the full environment. The coarse-pose baseline scored `0.625%` on pose success at 10 degrees / 10 cm, while the first compact learned-flow run also scored `0.625%`. Rotation AUC improved slightly (`34.66` to `35.41`), but translation AUC decreased (`4.98` to `4.67`), so this is only `method_runs`, not `core_claim`.

The weak result indicated that the initial sparse repeated texture was a poor fit for the tiny CNN and short CPU training run. The current code now regenerates the synthetic benchmark with identifiable continuous surface texture and predicts template-to-frame flow by all-pairs feature correlation before the unchanged PnP-RANSAC pose-estimation stage.

CPU job `beb1b7af-ed9` completed with exit code 0 after that change. The coarse-pose baseline remained difficult at `0.625%` pose success, `34.66` rotation AUC, and `4.98` translation AUC. The compact GoTrack-style method reached `100.0%` pose success, `99.13` rotation AUC, `98.51` translation AUC, `0.414` degrees mean rotation error, and `0.0061` mean translation error, with `uses_pnp_ransac = 1.0`. This supports the core claim on the scaled synthetic benchmark.

Continuation audit change: the default `scripts/method.sh` path now skips CNN training unless `FLOW_MODE=network`. For the default `FLOW_MODE=correlation` reproduction, it generates the procedural RGB-D samples, estimates template-to-frame flow by all-pairs feature matching, lifts correspondences through template depth, and solves pose with PnP-RANSAC. A new scheduler run is pending to re-establish `core_claim` after this cleanup.

CPU test job `d11e5c40-a35` completed with exit code 0 after the audit cleanup. It regenerated the synthetic benchmark, ran the coarse-pose baseline, ran the compact GoTrack all-pairs flow-to-PnP method, wrote `scoring/scores.json`, and passed `python validate.py --compare` in the container. The reproduced scores remained stable: baseline `0.625%` pose success versus GoTrack compact `100.0%`, with `uses_pnp_ransac = 1.0`.

Continuation audit found that the checked-in `scoring/scores.json` is still a stale deterministic-correlation artifact and must not be used to restore `core_claim`. The method has been tightened to use a learned dense correspondence encoder plus learned visibility head, and evaluation now reports `uses_pnp_ransac` and `uses_learned_flow` as fractions across all evaluated samples. A fresh scheduler run is pending to replace the stale scores; until it demonstrates improvement over the coarse-pose baseline with `uses_learned_flow = 1.0`, the milestone remains `method_runs`.

## Deviations From Paper

- The full paper trains a DINOv2 plus CroCoV2/DPT model on MegaPose-GSO and evaluates on BOP and tracking datasets. This workspace currently uses a procedural cuboid dataset to keep the first reproduction runnable within the available environment.
- The compact default learned model is a small dense encoder with feature correlation and a learned visibility head rather than the full frozen DINOv2/CroCoV2/DPT network. It preserves the central algorithmic path: learn template-to-frame flow and visibility, lift depth to 2D-3D correspondences, and solve pose by PnP-RANSAC.
- The deterministic all-pairs matcher remains available only as a diagnostic fallback and is not the basis for the current milestone claim.
- The first benchmark focuses on pose refinement, not the frame-to-frame tracking extension.

## What Remains

- Higher milestones would require adding real BOP subset evaluation, the full learned DINOv2/CroCoV2 flow network, or the frame-to-frame tracking propagation experiment.
- Current milestone is `method_runs` pending the learned-flow verification job. If the learned-flow path improves over the no-refinement baseline, the next update can restore `core_claim` for the scaled pose-refinement task.

## Issues

- Full BOP reproduction is large and dependency-heavy. The official code is retained for reference, but the first runnable gym uses a compact substitute dataset.
