# Method

GoTrack refines object pose through dense correspondence estimation. It renders an RGB-D template at the coarse pose, compares the template with the target crop, predicts template-to-frame optical flow and a visibility mask, lifts visible template pixels through the template depth into 3D object-frame points, and estimates the refined pose with EPnP inside RANSAC. The pose confidence is the inlier ratio from the weighted correspondence set.

The full paper uses frozen DINOv2 ViT-S features, a CroCoV2-style two-branch transformer decoder, a DPT dense prediction head, 280 px crops, five refinement iterations, and 400 PnP-RANSAC iterations. Tracking adds frame-to-frame optical flow and reuses propagated inlier correspondences until the inlier ratio falls below a threshold.

This workspace includes the official public repository in `method/gotrack_official/` for reference. The runnable reproduction in `method/gotrack_compact.py` is scaled down: the default path trains a small learned feature-correlation flow/visibility predictor on generated RGB-D cuboid pairs instead of training the full frozen-DINOv2, CroCoV2 decoder, and DPT head on MegaPose-GSO. The core computational path remains the paper's learned flow plus visibility, depth lifting, weighted correspondences, and PnP-RANSAC pose fitting.
