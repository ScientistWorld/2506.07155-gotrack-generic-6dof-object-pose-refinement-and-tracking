#!/bin/bash
# Held-out test-slice evaluation. Scores the same method entries recorded by
# scoring/scores_train.json and writes scoring/scores_test.json.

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

python -m eval.test.evaluate_pose \
  --baseline baseline/outputs/no_refinement_predictions.json \
  --outputs-dir method/outputs \
  --test-data data/synthetic/test.npz \
  --train-scores scoring/scores_train.json \
  --scores scoring/scores_test.json \
  "${ARGS[@]}"
