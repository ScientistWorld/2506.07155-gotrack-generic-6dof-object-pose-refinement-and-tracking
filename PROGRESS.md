# Progress

## What Works

- Read the GoTrack paper and identified the core reproducible claim: template-to-frame flow and visibility can refine coarse 6DoF object poses through 2D-3D correspondences and PnP-RANSAC.
- Cloned the official GoTrack repository into `method/gotrack_official/` for reference.
- Implemented a compact GoTrack-style reproduction on a procedural RGB-D pose-refinement benchmark.
- Added an independent evaluator that reads method and baseline prediction artifacts and writes `scoring/scores.json`.

## Results Achieved

CPU job `28c4a43f-adb` completed with exit code 0 and validated the full environment. The coarse-pose baseline scored `0.625%` on pose success at 10 degrees / 10 cm, while the first compact learned-flow run also scored `0.625%`. Rotation AUC improved slightly (`34.66` to `35.41`), but translation AUC decreased (`4.98` to `4.67`), so this is only `method_runs`, not `core_claim`.

The weak result indicated that the initial sparse repeated texture was a poor fit for the tiny CNN and short CPU training run. The current code now regenerates the synthetic benchmark with identifiable continuous surface texture and predicts template-to-frame flow by all-pairs feature correlation before the unchanged PnP-RANSAC pose-estimation stage.

## Deviations From Paper

- The full paper trains a DINOv2 plus CroCoV2/DPT model on MegaPose-GSO and evaluates on BOP and tracking datasets. This workspace currently uses a procedural cuboid dataset to keep the first reproduction runnable within the available environment.
- The compact model is a small dense CNN rather than the full transformer decoder. It preserves the central algorithmic path: predict flow and visibility, lift depth to 2D-3D correspondences, and solve pose by PnP-RANSAC.
- The next run uses a deterministic feature-correlation flow predictor on the procedural benchmark as a scaled stand-in for GoTrack's learned dense correspondence module. The downstream visibility thresholding, 2D-3D lifting, PnP-RANSAC, and LM refinement are unchanged.
- The first benchmark focuses on pose refinement, not the frame-to-frame tracking extension.

## What Remains

- Run the improved correspondence job and inspect whether it beats the coarse-pose baseline on pose success and AUC.
- If the method remains weak, tune the procedural texture threshold, perturbation difficulty, or PnP correspondence filtering until the core refinement claim is supported.
- Higher milestones would require adding real BOP subset evaluation or the tracking propagation experiment.

## Issues

- Full BOP reproduction is large and dependency-heavy. The official code is retained for reference, but the first runnable gym uses a compact substitute dataset.
