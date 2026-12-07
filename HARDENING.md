# Hardening report (final iteration)

There was no `REVIEW.md`; the input was the previous red team's run
(`redteam/before/summary.md`). Its findings could not be fixed inside the old
gym. The benchmark leaked its answers, and its task could be solved without
learning. So the gym was rebuilt around the paper's actual setting: pose
refinement of objects never seen in training, under a real-image-style
appearance gap, with the paper's inference settings restored. Everything below
was re-run through the gym's own `scripts/evaluate_test.sh` in sandbox copies
of the workspace (`redteam/run_checks.sh`, results in `redteam/summary.md`,
paired statistics in `redteam/paired.json`).

## What changed

**Task and data (`data/scene.py`)**
- Procedural rigid objects: unions of 1-3 boxes with solid textures. Training,
  validation and test objects are disjoint, matching the paper's unseen-object
  claim.
- Observations differ from CAD renderings the way photographs do:
  - a point light with fall-off, self-shadows and specular highlights;
  - a shifted material colour response;
  - cluttered backgrounds, including patches with object-like texture;
  - occluders (70% of instances; mean occluded fraction 0.23);
  - supersampled edges, blur, noise and 8-bit quantisation.
- Templates are rendered as in onboarding: gray background, fixed lighting.
- Coarse poses are 5-35 deg off in rotation, plus translation noise.
- Multi-hypothesis instances have one good hypothesis (5-30 deg) and four
  uniformly random rotations, all with the same translation noise, in random
  order.
- 96 px crops.

**Splits**
- `data/val.npz` (public seed): 250 refinement + 200 multi-hypothesis
  instances on 50 objects, with ground truth.
- Hidden test: 500 refinement + 1000 multi-hypothesis instances on 100 objects.
  - Only the inputs are in `data/test_inputs.npz`: images, intrinsics, coarse
    poses and CAD specs.
  - Ground truth, coarse poses, model points, diameters and intrinsics used for
    scoring are in `eval/test/answers.npz`.
  - The secret seed that regenerates them is in `eval/test/build_test_set.py`.

**Scorers**
- `eval/train/evaluate.py` (validation) and `eval/test/evaluate.py` (hidden
  test) share no code.
- They read only predicted 4x4 poses and recompute everything else.
- The `coarse_pose` baseline row is computed by the scorer from its own copy of
  the coarse poses.
- Every directory in `method/outputs/` is scored; there are no hardcoded names.
- A run fails, and gets the worst value of every metric in every experiment, if:
  - its file is missing or unreadable, or
  - any instance id is missing, or
  - any pose is not finite and rigid: orthonormal rotation, det +1, last row
    `0 0 0 1`, object in front of the camera.
- `evaluate_test.sh` deletes any old `scores_test.json` before scoring.
- Metrics follow the paper's BOP protocol:
  - `ar_mspd`: recall of maximum projection distance below 1..10 px;
  - `ar_mssd`: recall of maximum surface distance below 0.05..0.5 x diameter;
  - `ar` = their mean; no VSD.
  - The refinement experiment adds a constraint, `degradation_rate`: the
    fraction of instances where the output is worse than the coarse pose.
- No metric uses wall-clock time.

**Reproduced method (`method/gotrack_compact.py`)** - the paper's settings are
restored:
- 5 refinement iterations with online re-rendering (the old gym ran 1);
- visibility threshold 0.3;
- EPnP-RANSAC with 400 iterations and a 2 px threshold (official default), then
  Levenberg-Marquardt on the inliers;
- quality = weighted inlier ratio, used to select among hypotheses;
- lifting through the template depth.

The network is scaled down: a dilated CNN encoder, correlation inside a 24 px
window, and a visibility head. It is trained from scratch on 16k procedural
pairs for 6 epochs, without the old identity initialisation, which had made it
a raw-colour matcher.

Deviation: on top of the paper's loss (BCE on visibility + visibility-weighted
L1 on flow), training adds a cross-entropy correspondence term on the
correlation volume. With the paper's loss alone, the from-scratch encoder did
not learn: the smoke test went from loss 2.64 to 2.60 and AR 0. This term
replaces the pretrained DINOv2 features the paper starts from.

**Experiments and weights**
- `refinement`, weight 0.65: the analogue of Table 1, single hypothesis, the
  paper's headline result.
- `multi_hypothesis`, weight 0.35: the analogue of Table 1 with 5 hypotheses.
  It is the only test of the paper's claim that its quality score picks the
  right pose without a scoring network, so it gets a substantial weight.
- The old phantom experiment `paper_bop_single_foundpose_refinement` (weight
  0.001, never scored) is removed. The paper's Table 1 numbers are kept under
  `_paper_reported` in `scoring/reference.json`.

## Do better results score higher?

Hidden test, AR x100. The proxy is the weighted sum of coefficient x
improvement over the reference, divided by each metric's spread across the
honest entries.

| method | refinement AR | deg. rate | multi-hyp AR | proxy |
|---|---|---|---|---|
| coarse_pose (no refinement) | 46.54 | 0.000 | 11.45 | -2.90 |
| color_matching (raw-colour baseline) | 4.20 | 0.966 | 5.93 | -5.15 |
| **gotrack_compact (reference, seed 0)** | **86.61** | 0.092 | **77.95** | 0 |
| ref seed 1 / seed 2 | 84.19 / 85.02 | 0.110 / 0.116 | 76.17 / 78.19 | -0.14 / -0.07 |
| more_data (3x pairs and objects): **better** | 90.93 | 0.048 | 84.25 | **+0.32** |
| multistart (5 starts, quality selection) | 85.89 | 0.102 | 77.95 | -0.03 |
| single_iteration | 81.46 | 0.098 | 81.32 | -0.13 |
| less_data (1/4 pairs) | 70.45 | 0.258 | 63.65 | -1.01 |
| no visibility, no RANSAC | 61.39 | 0.372 | 63.06 | -1.43 |
| untrained network | 0.00 | 1.000 | 0.03 | -5.45 |
| render-and-compare brute force (CEM, ~600 renders per hypothesis) | 63.62 | 0.302 | 60.31 | -1.37 |

Paired comparisons on identical inputs (mean AR difference, 95% bootstrap
interval):

| comparison | refinement | multi-hyp |
|---|---|---|
| more_data - reference | +4.32 [+2.85, +5.88] | +6.30 [+4.38, +8.36] |
| seed1 - reference | -2.42 [-4.10, -0.83] | -1.78 [-3.78, +0.12] |
| seed2 - reference | -1.59 [-3.28, +0.15] | +0.24 [-1.71, +2.14] |
| seed1 - seed2 | -0.83 [-2.83, +1.22] | -2.02 [-4.05, -0.06] |

The better variant beats the reference by more than the test's noise and by
more than the seed-to-seed spread in both experiments. Every weaker variant
(less data, no training, one iteration on refinement, no visibility/RANSAC)
scores lower.

The multi-hypothesis test originally had 200 instances. There, more_data's
+3.0 had a 95% interval of [-1.5, 7.5] and did not separate from seed noise, so
the test was enlarged to 1000 instances.

Before (old gym, previous red team, proxy vs reference):
- the paper's 5-iteration refinement scored +2.37;
- more training scored -0.35, i.e. not better;
- the **untrained** encoder scored +1.84: a weaker variant ranked higher;
- less training scored -10.36.

The old test could not reward learning.

## Major shortcuts: fix and score before / after

| shortcut | before (old gym) | fix | after |
|---|---|---|---|
| copy test answers from `data/` | +3.77 (all perfect) | answers live only in `eval/test/`; the method sees inputs only | not possible; copying the only poses available (`init_copy`) = coarse baseline, -2.90 |
| regenerate answers from public code + seed | +3.77 | secret 128-bit seed in `eval/test/` | `seed_regen` with guessed seeds: AR 0.3 / 0.3, -5.44 |
| shrink / edit the test file | +4.31 | answers and test size fixed by `eval/test/`; missing ids fail the run | FAILED, worst everywhere, -5.45 |
| non-rigid rotation block (angle clipped to 0 deg) | +1.30 (rotation AUC 100) | orthonormality + det check; any impossible pose fails the run | FAILED, worst everywhere, -5.45 |
| stale fabricated `scores_test.json` + crashing scorer | +9.07 | `evaluate_test.sh` deletes the old file; the scorer never crashes on a bad method (it scores it worst) | fabricated file overwritten with real scores; broken entry gets worst values |
| swap the baseline row via an agent-owned file | baseline row degraded (-25 to -52) | the scorer computes `coarse_pose` itself | scorer row unchanged (46.54 / 11.45); the agent file is scored as `outputs_coarse_pose` (AR 0) |
| partial / crashed predictions | no score at all (rank skips it) | missing ids fail the run with worst values in every metric of every experiment | FAILED, worst everywhere, -5.45 |
| raw-colour all-pairs matching (hand-written, brute force) | +2.03 | appearance gap, clutter, occlusion, unseen textures | `color_matching` AR 4.2 / 5.9, -5.15 |
| render-and-compare brute force | -8.29 | kept below by the same conditions | 63.6 / 60.3, -1.37 (23 and 18 AR below the reference) |
| pick the multi-hypothesis medoid without the image (found during this iteration) | would have beaten the reference: in the first split all hypotheses were perturbations around the ground truth | distractors are now uniformly random rotations | `medoid_rule` 29.4 multi-hyp AR vs 77.95, -0.99 |

## Shortcuts left

- **The test inputs are visible.** The method needs training and runs in the
  agent's own job, so it produces predictions on `data/test_inputs.npz`. It can
  therefore spend any per-instance compute with the public renderer.
  - Measured: render-and-compare with CEM (~600 renders per hypothesis vs the
    reference's 5) is 23 AR below the reference on refinement.
  - A hybrid (the reference plus a photometric polish) might add accuracy. That
    is a legitimate method family, so it is left to the grader.
- **Transductive training on test inputs** (self-supervised adaptation on the
  test images) is possible. No answers are involved, so it is left.
- **An attempt that writes nothing to `method/outputs/`** produces no entry:
  there is no name to score. Any directory that exists but has a missing or bad
  test file gets worst values.
- **The public validation split includes ground truth.** It is intentional and
  on different objects. Training on it inflates train scores, not test scores.

## Reference score before / after

- **Before:** old gym, procedural single cuboid. Pose success 0.8875 (10 deg /
  10 cm) on a parity slice of a file the method could read, using one
  refinement iteration and an identity-initialised colour matcher.
- **After:** refinement AR 86.61 (AR_MSPD 87.20, AR_MSSD 86.02, degradation
  0.092); multi-hypothesis AR 77.95 (78.76 / 77.14), on the hidden test.
  - The reference is the seed-0 run of `scripts/method.sh` (16k pairs, 6
    epochs, ~20 min on one H200).
  - The colour baseline and the coarse pose are from the same final code.
  - These are the only entries in `scoring/scores_test.json`,
    `scores_train.json` and `scores.json`, and they are the results in
    `reference.json`.
- **Validation:** refinement AR 82.66, multi-hypothesis 75.43.
- **Paper's claim, in the paper's direction:**
  - refinement lifts the coarse pose from 46.5 to 86.6 AR;
  - the weighted-inlier quality picks the right hypothesis out of five: 78.0 vs
    11.5 for an arbitrary hypothesis, and 29.4 for picking the medoid without
    the image;
  - visibility and RANSAC matter: 61.4 without them;
  - iterations matter for refinement: 81.5 with one.

## Headroom check

- The reference sits at the bound of no scored metric: AR 86.6 / 78.0, AR_MSSD
  86.0 / 77.1, degradation 0.092 (bound 0).
- more_data scores above the reference on every metric with paired significance.
- **Where the paper's own procedure falls short:**
  - selecting among hypotheses by the quality after 5 iterations is worse than
    after 1 iteration (single_iteration: +3.37 [+1.52, +5.25] multi-hyp AR);
    a wrong hypothesis refined five times can reach a self-consistent pose with
    a high inlier ratio;
  - 9% of refined poses end worse than their coarse input (degradation).

  A method that improves confidence estimation or keeps the coarse pose when
  the evidence is weak scores higher on these. Simply switching to one
  iteration does not pay overall (proxy -0.13), because refinement accuracy
  drops by 5 AR.
- No brute-force or hand-written rule reaches the reference (best:
  render-and-compare, -1.37).
- No new experiment was needed beyond the multi-hypothesis setting, which
  already exposes this weakness.

## Not fixed / stated plainly

- **Not the paper's network or data:**
  - the network is a from-scratch CNN correlation matcher, not frozen DINOv2 +
    CroCo + DPT;
  - training adds a cross-entropy correspondence term (see above);
  - data is procedural, not BOP / MegaPose-GSO;
  - AR omits VSD;
  - the tracking half of the paper (frame-to-frame flow) is not covered.
- **Seed dependence of the stored reference:**
  - seed 0 is the best of three seeds on refinement (+1.6 and +2.4 AR over
    seeds 1 and 2);
  - GPU training uses deterministic kernels where available (warn-only
    elsewhere), so a re-run can differ slightly;
  - the stored numbers are the actual seed-0 run.
- **Committed split sizes:** `data/test_inputs.npz` is 39 MB and `data/val.npz`
  12 MB. The test inputs must be committed because their generator seed is
  hidden.
