# Overview

GoTrack is a generic RGB-only 6DoF object pose refinement and tracking method for unseen rigid objects. Its central idea is to predict optical flow and visibility between a rendered CAD template and the observed image, then solve pose from the resulting 2D-3D correspondences with PnP-RANSAC.

The packaged benchmark reproduces this core mechanism on a procedural RGB-D pose-refinement task and compares it with a no-refinement coarse-pose baseline.
