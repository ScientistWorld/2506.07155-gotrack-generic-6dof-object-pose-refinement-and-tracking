# Targets

Primary target: improve `pose_success_10deg_10cm` on `synthetic_pose_refinement`.

Benefit metrics: `pose_success_10deg_10cm`, `rotation_auc_30deg`, and `translation_auc_30cm`.

Constraint metrics: `uses_pnp_ransac` and `uses_learned_flow` must remain 1.0 for GoTrack-family methods, and mean pose errors should not improve by bypassing the learned correspondence-to-PnP procedure. `mean_pnp_inliers` is reported as a diagnostic for correspondence support.
