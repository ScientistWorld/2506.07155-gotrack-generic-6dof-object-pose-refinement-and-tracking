# Method (reference implementation)

GoTrack refines a pose by registering an RGB-D template of the CAD model,
rendered at the current pose, to the observed crop with dense optical flow. A
network predicts template-to-image flow and, for every template pixel, the
probability that it is visible in the image. Visible template pixels (above a
threshold) are lifted to 3D object points with the template depth, and the pose
is fitted to the 2D-3D correspondences with EPnP inside RANSAC followed by
Levenberg-Marquardt on the inliers. The pose quality is the visibility-weighted
inlier ratio; with several hypotheses the refined pose with the highest quality
is returned. Pose refinement runs five iterations with online rendering.

The paper uses a frozen DINOv2 ViT-S backbone, a CroCo-v2 two-branch
transformer decoder and a DPT head on 280 px crops, trained on MegaPose-GSO
(1M images) with BCE on visibility plus visibility-weighted L1 on flow.

`method/gotrack_compact.py` keeps the computation and the paper's inference
settings (5 iterations, online rendering, visibility threshold 0.3, 400 RANSAC
iterations, EPnP + LM, weighted-inlier quality, quality-based hypothesis
selection; 2 px inlier threshold as in the official code) and scales the
network: a shared dilated CNN encoder, all-pairs feature correlation inside a
24 px search window (flow by soft-argmax in training, argmax + 3x3 soft-argmax
at inference) and a small visibility head on the matching statistics. It is
trained from scratch on 16k procedural pairs (6 epochs) with the paper's loss
plus a cross-entropy correspondence term on the correlation volume, which the
from-scratch encoder needs in place of pretrained DINOv2 features. The
official code is kept for reference in `method/gotrack_official/`.
