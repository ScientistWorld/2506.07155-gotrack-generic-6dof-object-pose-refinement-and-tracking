#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python -m method.gotrack_compact train \
  --train-data data/synthetic/train.npz \
  --test-data data/synthetic/test.npz \
  --checkpoint checkpoints/gotrack_compact.pt \
  --train-samples "${TRAIN_SAMPLES:-700}" \
  --test-samples "${TEST_SAMPLES:-160}" \
  --epochs "${EPOCHS:-8}" \
  --batch-size "${BATCH_SIZE:-32}" \
  --width "${MODEL_WIDTH:-40}"

python -m method.gotrack_compact predict \
  --test-data data/synthetic/test.npz \
  --checkpoint checkpoints/gotrack_compact.pt \
  --output method/outputs/gotrack_compact_predictions.json \
  --flow-mode "${FLOW_MODE:-correlation}"

bash scripts/evaluate.sh
