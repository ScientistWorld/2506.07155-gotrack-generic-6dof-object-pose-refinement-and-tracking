# Evaluation

Evaluation reads prediction artifacts written by a method and does not call method code. A valid method writes `method/outputs/gotrack_compact_predictions.json` or an equivalent file with predicted pose matrices and per-sample diagnostics. Pose errors are recomputed by `eval/` from `pred_pose` and the held-out `data/synthetic/test.npz` ground truth.

Metrics:

- `pose_success_10deg_10cm`: percent of samples with rotation error below 10 degrees and translation error below 0.10 model units.
- `rotation_auc_30deg`: recall AUC over rotation-error thresholds from 0 to 30 degrees.
- `translation_auc_30cm`: recall AUC over translation-error thresholds from 0 to 0.30 model units.
- `mean_rotation_error_deg` and `mean_translation_error`: lower is better.
- `uses_pnp_ransac`: constraint metric indicating that predictions came through the correspondence-to-PnP path rather than direct pose regression.
- `uses_learned_flow`: constraint metric indicating that the correspondence field was produced by a trained flow/visibility predictor rather than the deterministic diagnostic matcher.
- `mean_pnp_inliers`: average number of inlier correspondences reported by PnP-RANSAC.

The baseline artifact is produced by `baseline/no_refinement.py`, which leaves the initial coarse pose unchanged.
