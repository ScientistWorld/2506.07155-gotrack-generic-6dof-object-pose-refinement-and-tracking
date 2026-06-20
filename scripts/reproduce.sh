#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd "$(dirname "$0")/.."

rm -f data/synthetic/train.npz data/synthetic/test.npz
rm -f data/synthetic/hard_train.npz data/synthetic/hard_test.npz
rm -f baseline/outputs/no_refinement_predictions.json baseline/outputs/no_refinement_hard_predictions.json
rm -f method/outputs/gotrack_compact_predictions.json method/outputs/gotrack_compact_hard_predictions.json scoring/scores.json

IMAGE_SIZE="${IMAGE_SIZE:-64}" POINTS_PER_AXIS="${POINTS_PER_AXIS:-42}" \
  SKIP_EVAL=1 bash scripts/baseline.sh

EPOCHS="${EPOCHS:-3}" TRAIN_SAMPLES="${TRAIN_SAMPLES:-360}" TEST_SAMPLES="${TEST_SAMPLES:-160}" \
  IMAGE_SIZE="${IMAGE_SIZE:-64}" POINTS_PER_AXIS="${POINTS_PER_AXIS:-42}" \
  FLOW_MODE="${FLOW_MODE:-learned_correlation}" \
  bash scripts/method.sh

TEST_DATA=data/synthetic/hard_test.npz \
BASELINE_OUTPUT=baseline/outputs/no_refinement_hard_predictions.json \
IMAGE_SIZE="${IMAGE_SIZE:-64}" POINTS_PER_AXIS="${POINTS_PER_AXIS:-42}" TEST_SAMPLES="${TEST_SAMPLES:-160}" \
TEST_SEED=41 TEST_ROT_SIGMA=0.35 TEST_TRANS_SIGMA=0.10 SKIP_EVAL=1 \
  bash scripts/baseline.sh

TRAIN_DATA=data/synthetic/hard_train.npz \
TEST_DATA=data/synthetic/hard_test.npz \
CHECKPOINT=checkpoints/gotrack_compact_hard.pt \
METHOD_OUTPUT=method/outputs/gotrack_compact_hard_predictions.json \
BASELINE_OUTPUT=baseline/outputs/no_refinement_hard_predictions.json \
EXPERIMENT_NAME=synthetic_pose_refinement_hard \
MERGE_SCORES=1 \
IMAGE_SIZE="${IMAGE_SIZE:-64}" POINTS_PER_AXIS="${POINTS_PER_AXIS:-42}" \
TRAIN_SAMPLES="${HARD_TRAIN_SAMPLES:-480}" TEST_SAMPLES="${TEST_SAMPLES:-160}" EPOCHS="${HARD_EPOCHS:-4}" \
TRAIN_SEED=37 TEST_SEED=41 TRAIN_ROT_SIGMA=0.35 TEST_ROT_SIGMA=0.35 \
TRAIN_TRANS_SIGMA=0.10 TEST_TRANS_SIGMA=0.10 \
FLOW_MODE="${FLOW_MODE:-learned_correlation}" METHOD_NAME=gotrack_compact_hard \
  bash scripts/method.sh

python validate.py --compare
