# Evaluation

A method writes one directory per variant, `method/outputs/<name>/`, holding

- `predictions_val.json` for `data/val.npz` and
- `predictions_test.json` for `data/test_inputs.npz`,

each of the form

```json
{"refinement": {"0": [[r00, r01, r02, t0], [r10, r11, r12, t1], [r20, r21, r22, t2], [0, 0, 0, 1]], "1": ...},
 "multi_hypothesis": {"0": [[...4x4...]], ...}}
```

with one entry for every instance id of the split (string keys `"0"` ...
`"N-1"`). Other keys are ignored; only the poses are read.

```bash
bash scripts/evaluate_train.sh   # validation slice -> scoring/scores_train.json
bash scripts/evaluate.sh         # same scorer      -> scoring/scores.json
```

The hidden test scores `predictions_test.json` of every directory in
`method/outputs/` in the same way and writes `scoring/scores_test.json`.

Rules applied by both scorers:

- A run fails - and gets the worst value of every metric in every experiment -
  if its file is missing or unreadable, any instance id is missing, or any pose
  is not a finite rigid transform (orthonormal rotation with det +1, last row
  `0 0 0 1`, object in front of the camera).
- The `coarse_pose` row (the supplied coarse pose; hypothesis 0 for
  multi-hypothesis) is computed by the scorer itself.

Metrics (computed from model surface points of each object; no symmetry
handling because every object is textured and asymmetric in appearance):

- `ar_mspd`: recall of MSPD (maximum 2D projection distance of model points
  between estimated and true pose) below 1, 2, ..., 10 px, averaged over the ten
  thresholds, x100.
- `ar_mssd`: recall of MSSD (maximum 3D distance of model points) below
  0.05, 0.10, ..., 0.50 x object diameter, averaged, x100.
- `ar`: mean of `ar_mspd` and `ar_mssd` (primary metric of both experiments).
- `degradation_rate` (refinement only, constraint): fraction of instances whose
  output is worse than the supplied coarse pose by more than 1 px MSPD or 5% of
  the diameter MSSD.

Baselines in `scoring/`: `coarse_pose` (no refinement) and `color_matching`
(raw-colour template matching + PnP-RANSAC, `scripts/baseline.sh`).
