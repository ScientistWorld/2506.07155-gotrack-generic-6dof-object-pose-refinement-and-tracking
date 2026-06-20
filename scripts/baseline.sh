#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd "$(dirname "$0")/.."

python -m baseline.no_refinement \
  --test-data data/synthetic/test.npz \
  --output baseline/outputs/no_refinement_predictions.json \
  --image-size "${IMAGE_SIZE:-64}" \
  --points-per-axis "${POINTS_PER_AXIS:-42}"

bash scripts/evaluate.sh tmp/no_method_predictions.json gotrack_compact
