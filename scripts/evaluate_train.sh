#!/bin/bash
# Visible validation-slice evaluation: scores every method directory in
# method/outputs/ (predictions_val.json) against data/val.npz and writes
# scoring/scores_train.json. The coarse_pose baseline is computed by the scorer.

set -e
cd "$(dirname "$0")/.."
mkdir -p scoring
python -m eval.train.evaluate --outputs-dir method/outputs --scores scoring/scores_train.json
