# Evaluation

Evaluation reads prediction artifacts written by a method and does not call method code. A valid method writes a JSON file containing one entry per sample with `sample_id` and a 4x4 `pred_pose` matrix. By default, `scripts/evaluate.sh` reads `method/outputs/gotrack_compact_predictions.json`, but any method can pass its own prediction file and method name:

```bash
bash scripts/evaluate.sh path/to/predictions.json method_name
```

Pose errors are recomputed by `eval/` from the predicted pose and the held-out `data/synthetic/test.npz` ground truth.

Metrics:

- `pose_success_10deg_10cm`: fraction of samples with rotation error below 10 degrees and translation error below 0.10 model units.
- `hard_pose_success_10deg_10cm`: the same success criterion on the harder half of samples, ranked by initial rotation error.
- `rotation_auc_30deg`: recall AUC over rotation-error thresholds from 0 to 30 degrees.
- `translation_auc_30cm`: recall AUC over translation-error thresholds from 0 to 0.30 model units.
- `mean_rotation_error_deg`, `median_rotation_error_deg`, `mean_translation_error`, and `median_translation_error`: lower is better.
- `mean_rotation_improvement_deg` and `mean_translation_improvement`: improvement over the coarse initial pose.
- `degradation_rate`: fraction of samples where the predicted pose is meaningfully worse than the initial pose.
- `invalid_pose_rate`: fraction of outputs that are not finite, camera-facing rigid 4x4 poses.
- `implausible_pose_jump_rate`: fraction of outputs that move far from the supplied initial pose.

The reference baseline artifact is produced by `baseline/no_refinement.py`, which leaves the initial coarse pose unchanged.

The default executable experiment is `synthetic_pose_refinement`. The expansion experiment `synthetic_pose_refinement_hard` uses the same metrics and artifact format but evaluates a harder generated test set with larger initial pose perturbations.
