#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   bash scripts/evaluate.sh
#   bash scripts/evaluate.sh path/to/predictions.json method_name
#
# Called from run.sh after training, or independently.

set -e

cd "$(dirname "$0")/.."

mkdir -p scoring

PREDICTIONS="${1:-method/outputs/gotrack_compact_predictions.json}"
METHOD_NAME="${2:-gotrack_compact}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-synthetic_pose_refinement}"

MERGE_ARGS=()
if [ "${MERGE_SCORES:-0}" = "1" ]; then
  MERGE_ARGS+=(--merge)
fi

python -m eval.evaluate_pose \
  --baseline "${BASELINE_OUTPUT:-baseline/outputs/no_refinement_predictions.json}" \
  --gotrack "$PREDICTIONS" \
  --method-name "$METHOD_NAME" \
  --test-data "${TEST_DATA:-data/synthetic/test.npz}" \
  --scores scoring/scores.json \
  --experiment-name "$EXPERIMENT_NAME" \
  "${MERGE_ARGS[@]}"
