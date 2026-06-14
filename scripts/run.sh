#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

rm -f data/synthetic/train.npz data/synthetic/test.npz
rm -f baseline/outputs/no_refinement_predictions.json method/outputs/gotrack_compact_predictions.json scoring/scores.json

IMAGE_SIZE="${IMAGE_SIZE:-64}" POINTS_PER_AXIS="${POINTS_PER_AXIS:-42}" \
  bash scripts/baseline.sh

EPOCHS="${EPOCHS:-2}" TRAIN_SAMPLES="${TRAIN_SAMPLES:-240}" TEST_SAMPLES="${TEST_SAMPLES:-160}" \
  IMAGE_SIZE="${IMAGE_SIZE:-64}" POINTS_PER_AXIS="${POINTS_PER_AXIS:-42}" \
  FLOW_MODE="${FLOW_MODE:-learned_correlation}" \
  bash scripts/method.sh

python validate.py --compare
