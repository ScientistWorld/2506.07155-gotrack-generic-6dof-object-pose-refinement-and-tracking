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

EPOCHS="${EPOCHS:-5}" TRAIN_SAMPLES="${TRAIN_SAMPLES:-420}" TEST_SAMPLES="${TEST_SAMPLES:-120}" \
  bash scripts/baseline.sh

EPOCHS="${EPOCHS:-5}" TRAIN_SAMPLES="${TRAIN_SAMPLES:-420}" TEST_SAMPLES="${TEST_SAMPLES:-120}" \
  bash scripts/method.sh

python validate.py --compare
