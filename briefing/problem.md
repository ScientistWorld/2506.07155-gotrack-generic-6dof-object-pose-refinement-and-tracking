# Problem

Estimate the 6DoF pose of a rigid object from an RGB crop, camera intrinsics, a CAD model, and a coarse initial pose. The output pose should better align the projected object model with the observed image than the initial pose.

The runnable benchmark uses a procedural asymmetric cuboid with RGB-D renderings. Each sample provides a coarse-pose template view, a target image view, template depth, camera intrinsics, the initial pose, and the ground-truth target pose.

Success is measured by pose accuracy after refinement, compared with the baseline that keeps the coarse pose unchanged.
