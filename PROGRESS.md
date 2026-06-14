# Progress

## What Works

- Read the GoTrack paper and identified the core reproducible claim: template-to-frame flow and visibility can refine coarse 6DoF object poses through 2D-3D correspondences and PnP-RANSAC.
- Cloned the official GoTrack repository into `method/gotrack_official/` for reference.
- Implemented a compact GoTrack-style reproduction on a procedural RGB-D pose-refinement benchmark.
- Added an independent evaluator that reads method and baseline prediction artifacts and writes `scoring/scores.json`.

## Results Achieved

No compute job has completed yet in this iteration. The first submitted job will train the compact flow/visibility model and evaluate it against the no-refinement baseline.

## Deviations From Paper

- The full paper trains a DINOv2 plus CroCoV2/DPT model on MegaPose-GSO and evaluates on BOP and tracking datasets. This workspace currently uses a procedural cuboid dataset to keep the first reproduction runnable within the available environment.
- The compact model is a small dense CNN rather than the full transformer decoder. It preserves the central algorithmic path: predict flow and visibility, lift depth to 2D-3D correspondences, and solve pose by PnP-RANSAC.
- The first benchmark focuses on pose refinement, not the frame-to-frame tracking extension.

## What Remains

- Run the first compute job and inspect whether the compact method beats the coarse-pose baseline.
- If the method only reaches `method_runs`, tune data scale, epochs, model width, or perturbation difficulty until the core refinement claim is supported.
- Higher milestones would require adding real BOP subset evaluation or the tracking propagation experiment.

## Issues

- Full BOP reproduction is large and dependency-heavy. The official code is retained for reference, but the first runnable gym uses a compact substitute dataset.
