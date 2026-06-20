#!/bin/bash
# Post-hoc ResearchGym split evaluation over the frozen saved outputs.

set -e

cd "$(dirname "$0")/.."

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
