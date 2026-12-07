# Progress

## Current state (final hardening iteration)

The gym is a procedural unseen-object 6DoF pose-refinement benchmark with a
synthetic-to-real style appearance gap, clutter and occlusion. It has two
scored experiments (`refinement`, `multi_hypothesis`) scored with BOP-style
AR_MSPD / AR_MSSD on a hidden test whose answers live only in `eval/test/`.
`HARDENING.md` describes the redesign and its verification.

Reference (compact GoTrack, `method/gotrack_compact.py`): a learned flow +
visibility network, then 2D-3D lifting through the template depth, EPnP-RANSAC
+ LM, 5 iterations with online rendering, and selection by weighted inlier
ratio. Hidden-test results:

| method | refinement AR | multi-hypothesis AR |
|---|---|---|
| coarse pose | 46.54 | 11.45 |
| colour matching | 4.20 | 5.93 |
| compact GoTrack | 86.61 | 77.95 |

## Deviations from the paper

- From-scratch CNN correlation matcher instead of frozen DINOv2 + CroCo
  decoder + DPT head; 96 px crops instead of 280 px.
- Training adds a cross-entropy correspondence term to the paper's BCE + L1
  loss.
- Procedural objects instead of BOP / MegaPose-GSO; AR without VSD; tracking
  not covered.

## History

Earlier iterations built a single-cuboid benchmark. The red team showed that
its answers were readable and regenerable, and that raw colour matching and an
untrained encoder beat the trained reference. The final iteration replaced it
(see `HARDENING.md`, `redteam/before/`).
