# Evaluation

Evaluation reads prediction artifacts written by a method and does not call method code. A valid method writes `method/outputs/gotrack_compact_predictions.json` or an equivalent file with predicted pose matrices and per-sample diagnostics.

Metrics:

- `pose_success_10deg_10cm`: percent of samples with rotation error below 10 degrees and translation error below 0.10 model units.
- `rotation_auc_30deg`: recall AUC over rotation-error thresholds from 0 to 30 degrees.
- `translation_auc_30cm`: recall AUC over translation-error thresholds from 0 to 0.30 model units.
- `mean_rotation_error_deg` and `mean_translation_error`: lower is better.
- `uses_pnp_ransac`: constraint metric indicating that predictions came through the correspondence-to-PnP path rather than direct pose regression.

The baseline artifact is produced by `baseline/no_refinement.py`, which leaves the initial coarse pose unchanged.
