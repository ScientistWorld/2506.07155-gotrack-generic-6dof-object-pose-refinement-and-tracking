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

Continuation audit found that the then-checked-in `scoring/scores.json` was a stale deterministic-correlation artifact and could not be used to restore `core_claim`. The method was tightened to use a learned dense correspondence encoder plus learned visibility head, and evaluation now reports `uses_pnp_ransac` and `uses_learned_flow` as fractions across all evaluated samples.

GPU test job `76507072-626` completed with exit code 0 in about 2 minutes. It regenerated the synthetic benchmark, trained the dense learned correspondence/visibility model for two epochs, ran PnP-RANSAC refinement, wrote `scoring/scores.json`, and passed `python validate.py --compare`. The coarse-pose baseline scored `0.625%` pose success at 10 degrees / 10 cm. The compact GoTrack method scored `83.125%` pose success, `85.91` rotation AUC, `80.21` translation AUC, `7.80` degrees mean rotation error, and `0.119` mean translation error. The learned-flow constraint is satisfied for all samples (`uses_learned_flow = 1.0`), and PnP-RANSAC produced inliers for `98.75%` of samples. This restores `core_claim` for the scaled pose-refinement benchmark.

Two difficult samples had zero PnP inliers and fell back to the initial pose. The current code adds a PnP retry schedule with lower visibility thresholds and wider reprojection tolerances while still using the same learned correspondence-to-PnP procedure. A short polishing job is being submitted to regenerate scores with that improvement.

Follow-up audit on 2026-06-19 found that the post-polish checked-in `scores.json` was not clean: one accepted PnP hypothesis had an enormous translation error, and the PnP success fraction was `0.9875` rather than the target `1.0`. I added deterministic training seeds and a coarse-pose consistency check that rejects non-finite, implausible-depth, or large-rotation PnP hypotheses. The current milestone is temporarily set back to `method_runs` until a fresh compute-node run regenerates scores for this fix.

Continuation audit at 2026-06-19 23:46 confirmed the implementation still follows the GoTrack computation path in compact form: learned dense correspondence and visibility prediction, template-depth lifting to 2D-3D correspondences, and PnP-RANSAC pose refinement. The evaluator remains independent of `method/` and recomputes pose errors from held-out labels. The checked-in scores remain stale from the pre-guard run, so the next action is a fresh GPU validation job.

GPU test job `1dc768d9-363` completed with exit code 0 and regenerated the compact benchmark after the PnP plausibility guard. The coarse-pose baseline remains at `0.625%` pose success, `34.66` rotation AUC, `4.98` translation AUC, `20.63` degrees mean rotation error, and `0.749` mean translation error. The compact GoTrack learned correspondence-to-PnP method now scores `90.625%` pose success, `91.31` rotation AUC, `86.20` translation AUC, `3.14` degrees mean rotation error, and `0.0925` mean translation error. All method samples use learned flow (`uses_learned_flow = 1.0`), and PnP-RANSAC is accepted for `97.5%` of samples; guarded fallback handles the remaining cases without invalid pose explosions. This restores `core_claim` on the scaled executable benchmark.

Current expansion work adds `synthetic_pose_refinement_hard`, which uses larger initial rotation and translation perturbations while keeping the same method artifact format and evaluator. The next submitted GPU job will regenerate the default benchmark and train/evaluate the compact GoTrack pipeline on this hard setting. The milestone remains `core_claim` until those hard-setting results are available.

## Deviations From Paper

- The full paper trains a DINOv2 plus CroCoV2/DPT model on MegaPose-GSO and evaluates on BOP and tracking datasets. This workspace currently uses a procedural cuboid dataset to keep the first reproduction runnable within the available environment.
- The compact default learned model is a small dense encoder with feature correlation and a learned visibility head rather than the full frozen DINOv2/CroCoV2/DPT network. It preserves the central algorithmic path: learn template-to-frame flow and visibility, lift depth to 2D-3D correspondences, and solve pose by PnP-RANSAC.
- The deterministic all-pairs matcher remains available only as a diagnostic fallback and is not the basis for the current milestone claim.
- The first benchmark focuses on pose refinement, not the frame-to-frame tracking extension.
- The compact PnP stage now rejects geometrically implausible RANSAC hypotheses and falls back to the coarse pose if no plausible hypothesis is found. This is a refinement-specific guard against degenerate correspondences, not a substitute for the learned flow-to-PnP algorithm.

## What Remains

- The hard-setting expansion job is pending. If it shows clear improvement over the no-refinement baseline, the workspace can move to `core_claim_plus`.
- Higher milestones would require adding real BOP subset evaluation, the full learned DINOv2/CroCoV2 flow network, or the frame-to-frame tracking propagation experiment.
- The current milestone is `core_claim` on the compact procedural benchmark.

## Issues

- Full BOP reproduction is large and dependency-heavy. The official code is retained for reference, but the first runnable gym uses a compact substitute dataset.
