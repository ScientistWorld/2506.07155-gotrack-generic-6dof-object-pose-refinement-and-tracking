#!/bin/bash
# Regenerate compact GoTrack reproduction artifacts on the default synthetic
# pose-refinement setting, then score them through method-agnostic evaluation.

set -e

cd "$(dirname "$0")/.."

rm -f data/synthetic/train.npz data/synthetic/test.npz
rm -f baseline/outputs/no_refinement_predictions.json
rm -f method/outputs/gotrack_compact_predictions.json
rm -f checkpoints/gotrack_compact.pt
rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json

IMAGE_SIZE=64 POINTS_PER_AXIS=42 TEST_SAMPLES=160 SKIP_EVAL=1 \
  bash scripts/baseline.sh

IMAGE_SIZE=64 POINTS_PER_AXIS=42 TRAIN_SAMPLES=360 TEST_SAMPLES=160 EPOCHS=3 \
  FLOW_MODE=learned_correlation METHOD_NAME=gotrack_compact \
  bash scripts/method.sh

bash scripts/evaluate_train.sh method/outputs/gotrack_compact_predictions.json gotrack_compact
bash scripts/evaluate_test.sh method/outputs/gotrack_compact_predictions.json gotrack_compact
python validate.py --compare
