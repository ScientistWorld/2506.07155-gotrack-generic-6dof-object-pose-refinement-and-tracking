# Direction

Future work should improve model-based 6DoF pose refinement from an RGB observation, object geometry, camera intrinsics, and a coarse initial pose. Strong directions include improving robustness to poor initial poses, occlusion, ambiguous surface appearance, and unstable predictions across difficult samples.

Do not use object-specific memorization, test-time access to ground-truth poses, or changes to the held-out benchmark data. Improvements should remain within the rigid-object pose-refinement problem rather than changing the task definition.
