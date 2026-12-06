#!/bin/bash
# Reproduce the reference end to end: baseline, compact GoTrack (training +
# prediction), validation and hidden-test scoring, validation of the workspace.

set -e
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1

bash scripts/download.sh
bash scripts/baseline.sh
bash scripts/method.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
if [ -f eval/test/answers.npz ]; then
  bash scripts/evaluate_test.sh
fi
python validate.py --compare
