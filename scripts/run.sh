#!/bin/bash
# Regenerate compact GoTrack reproduction artifacts on the default and hard
# synthetic pose-refinement settings, then score both through method-agnostic
# evaluation.

set -e

cd "$(dirname "$0")/.."

rm -f data/synthetic/train.npz data/synthetic/test.npz
rm -f data/synthetic/hard_train.npz data/synthetic/hard_test.npz
rm -f baseline/outputs/no_refinement_predictions.json baseline/outputs/no_refinement_hard_predictions.json
rm -f method/outputs/gotrack_compact_predictions.json method/outputs/gotrack_compact_hard_predictions.json
rm -f checkpoints/gotrack_compact.pt checkpoints/gotrack_compact_hard.pt
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json

IMAGE_SIZE=64 POINTS_PER_AXIS=42 TEST_SAMPLES=160 SKIP_EVAL=1 \
  bash scripts/baseline.sh

IMAGE_SIZE=64 POINTS_PER_AXIS=42 TRAIN_SAMPLES=360 TEST_SAMPLES=160 EPOCHS=3 \
  FLOW_MODE=learned_correlation METHOD_NAME=gotrack_compact \
  bash scripts/method.sh

TEST_DATA=data/synthetic/hard_test.npz \
BASELINE_OUTPUT=baseline/outputs/no_refinement_hard_predictions.json \
IMAGE_SIZE=64 POINTS_PER_AXIS=42 TEST_SAMPLES=160 TEST_SEED=41 \
TEST_ROT_SIGMA=0.35 TEST_TRANS_SIGMA=0.10 SKIP_EVAL=1 \
  bash scripts/baseline.sh

TRAIN_DATA=data/synthetic/hard_train.npz \
TEST_DATA=data/synthetic/hard_test.npz \
CHECKPOINT=checkpoints/gotrack_compact_hard.pt \
METHOD_OUTPUT=method/outputs/gotrack_compact_hard_predictions.json \
BASELINE_OUTPUT=baseline/outputs/no_refinement_hard_predictions.json \
EXPERIMENT_NAME=synthetic_pose_refinement_hard \
MERGE_SCORES=1 \
IMAGE_SIZE=64 POINTS_PER_AXIS=42 TRAIN_SAMPLES=480 TEST_SAMPLES=160 EPOCHS=4 \
TRAIN_SEED=37 TEST_SEED=41 TRAIN_ROT_SIGMA=0.35 TEST_ROT_SIGMA=0.35 \
TRAIN_TRANS_SIGMA=0.10 TEST_TRANS_SIGMA=0.10 \
FLOW_MODE=learned_correlation METHOD_NAME=gotrack_compact_hard \
  bash scripts/method.sh

bash scripts/evaluate_train.sh method/outputs/gotrack_compact_predictions.json gotrack_compact
bash scripts/evaluate_test.sh method/outputs/gotrack_compact_predictions.json gotrack_compact
python validate.py --compare
