#!/bin/bash
# Visible train-slice evaluation. Mirrors scripts/evaluate.sh, but writes
# scoring/scores_train.json and enumerates method outputs by default.

set -e

cd "$(dirname "$0")/.."

mkdir -p scoring

ARGS=()
if [ "$#" -ge 1 ] && [ -n "$1" ]; then
  ARGS+=(--prediction "$1")
fi
if [ "$#" -ge 2 ] && [ -n "$2" ]; then
  ARGS+=(--method-name "$2")
fi

python -m eval.train.evaluate_pose \
  --baseline baseline/outputs/no_refinement_predictions.json \
  --outputs-dir method/outputs \
  --test-data data/synthetic/test.npz \
  --scores scoring/scores_train.json \
  "${ARGS[@]}"
