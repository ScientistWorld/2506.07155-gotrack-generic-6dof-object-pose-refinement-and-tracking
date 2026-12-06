# Overview

GoTrack (Nguyen et al., 2025) refines the 6DoF pose of unseen rigid objects from
a single RGB image, a CAD model and a coarse pose, and scores its own estimates
without a separate scoring network. The paper evaluates on the BOP benchmark
(single- and multi-hypothesis refinement, Table 1) and on tracking datasets.

This gym reproduces the pose-refinement part on a procedural unseen-object
benchmark with a synthetic-to-real style appearance gap, clutter and
occlusion, scaled to fit a single GPU:

- `refinement`: refine one coarse pose (analogue of Table 1, single hypothesis).
- `multi_hypothesis`: five coarse poses, one of which is roughly right; return
  one pose (analogue of Table 1, 5 hypotheses).
