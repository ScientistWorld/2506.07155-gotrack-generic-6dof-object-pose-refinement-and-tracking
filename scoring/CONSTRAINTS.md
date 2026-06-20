# Constraints

Methods must use the same generated test set in `data/synthetic/test.npz`.

Methods may use the provided RGB views, depth, camera intrinsics, object geometry, and coarse initial pose. They must not use the ground-truth target pose, ground-truth correspondence fields, sample IDs as labels, or any values derived from held-out labels at inference time.

Evaluation code in `eval/` must stay method-agnostic and must not import from `method/`.

Do not increase the test image resolution, alter the test set, or evaluate on training samples when reporting scores for this gym.
