# Constraints

Methods must use the same generated test set in `data/synthetic/test.npz`.

A GoTrack-family method must train or use a learned predictor for template-to-frame correspondences and estimate pose through PnP-RANSAC. Directly regressing the final pose from images, using ground-truth flow at inference, or relying on the deterministic color-correlation diagnostic path is outside the intended constraint for milestone claims.

Evaluation code in `eval/` must stay method-agnostic and must not import from `method/`.

Do not increase the test image resolution, use ground-truth target pose at inference, or evaluate on training samples.
