# Experiments

## synthetic_pose_refinement

This experiment tests whether a method can improve a noisy coarse pose for an unseen rigid object using the available rendered reference view, observed target crop, depth, and camera intrinsics. It compares the refined pose against a no-refinement baseline and reports both accuracy gains and required validity constraints.

## synthetic_pose_refinement_hard

This experiment uses the same task interface as the default synthetic pose-refinement setting, but increases the initial pose noise. It checks whether a method still improves coarse pose estimates when the starting alignment is substantially worse.

## paper_bop_single_foundpose_refinement

This reference-only entry records the paper's reported BOP Table 1 averages for single-hypothesis refinement from FoundPose. The current compact environment does not execute this experiment; it is included to show the real benchmark target that a higher-milestone extension should implement.
