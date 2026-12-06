# Constraints

- Inference may use only the inputs in `data.scene.INPUT_KEYS`: observed RGB,
  intrinsics, CAD model specs and coarse pose(s). Ground-truth poses, flow,
  visibility, masks or depth of the observation are training-time quantities
  only.
- Training may use any amount of procedurally generated data from training
  objects (`data/scene.py`), and the public validation split; it must not use
  hidden-test answers (they are not in the workspace) or tune on hidden-test
  scores.
- Do not modify `data/test_inputs.npz` or `data/val.npz`; predictions are
  scored against fixed answers for the original instances, and a missing
  instance fails the run.
- Outputs must be finite rigid 4x4 poses for every instance id.
- `eval/` must not import `method/`; scores come only from
  `scripts/evaluate_train.sh` / the hidden test.
