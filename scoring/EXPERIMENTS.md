# Experiments

## synthetic_pose_refinement

This experiment tests whether a method can improve a noisy coarse pose for an unseen rigid object using only a rendered template, target RGB crop, template depth, and camera intrinsics. It compares the refined pose against the no-refinement baseline and records whether the method used the required PnP-RANSAC pose-fitting path.
