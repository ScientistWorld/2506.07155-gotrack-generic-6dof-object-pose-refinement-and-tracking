#!/bin/bash
# Standard evaluation entry point: validation-slice scores for every method in
# method/outputs/, written to scoring/scores.json (same scorer as
# scripts/evaluate_train.sh; uses only code in eval/).

set -e
cd "$(dirname "$0")/.."
mkdir -p scoring
python -m eval.train.evaluate --outputs-dir method/outputs --scores scoring/scores.json
