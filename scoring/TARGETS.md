# Targets

Primary target: improve `pose_success_10deg_10cm` on `synthetic_pose_refinement`.

Benefit metrics: `pose_success_10deg_10cm`, `rotation_auc_30deg`, and `translation_auc_30cm`.

Constraint metrics: `uses_pnp_ransac` and `uses_learned_flow` report the fraction of samples that use the learned correspondence-to-PnP path. GoTrack-family methods should keep both close to 1.0, and any fallback cases should be documented and minimized. Mean pose errors should not improve by bypassing the learned correspondence-to-PnP procedure.

The `paper_bop_single_foundpose_refinement` entry in `reference.json` records the paper's Table 1 context. It is not currently an executable target in this compact gym; adding a real BOP subset evaluation would make it a future higher-milestone target.
