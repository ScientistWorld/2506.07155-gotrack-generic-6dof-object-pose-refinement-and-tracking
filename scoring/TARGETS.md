# Targets

Both experiments are scored on the hidden test (`scoring/scores_test.json`);
the validation slice (`scoring/scores_train.json`) uses the same metrics.

## refinement (weight 0.65)

- Primary benefit: `ar` (mean of `ar_mspd` and `ar_mssd`) of the refined pose.
- Benefit: `ar_mspd` (image-plane accuracy, the paper's AR_MSPD) and `ar_mssd`
  (3D accuracy).
- Constraint: `degradation_rate` - the refiner should not make the supplied
  coarse pose worse. A method that gains accuracy on average by breaking many
  instances pays here.

## multi_hypothesis (weight 0.35)

- Primary benefit: `ar` of the single pose returned from five coarse
  hypotheses (one roughly right, four wrong, random order); `ar_mspd`,
  `ar_mssd` as above. This measures whether a method can tell a good refined
  pose from a bad one using the image.

Validity constraint for both: every instance must receive a finite rigid pose;
otherwise the whole run scores the worst value everywhere.

Paper context (`_paper_reported` in `reference.json`, BOP scale, not targets):
single-hypothesis refinement from FoundPose AR 37.2 -> 56.0 (AR_MSPD
52.2 -> 66.4); five GigaPose hypotheses AR 60.6 vs 56.3 for one.
