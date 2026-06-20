# Targets

Primary target: improve `pose_success_10deg_10cm` on `synthetic_pose_refinement`.

Benefit metrics: `pose_success_10deg_10cm`, `hard_pose_success_10deg_10cm`, `rotation_auc_30deg`, `translation_auc_30cm`, and the improvement-over-initial-pose metrics.

Constraint metrics: `degradation_rate`, `invalid_pose_rate`, and `implausible_pose_jump_rate` penalize methods that get high average accuracy by producing invalid poses, unstable jumps from the supplied initial pose, or regressions on many samples. Mean and median pose errors should improve together; a method should not rely on a small number of unusually easy cases.

The `paper_bop_single_foundpose_refinement` entry in `reference.json` records paper context. It is not currently an executable target in this compact gym; adding a real benchmark subset evaluation would make it a future higher-milestone target.
