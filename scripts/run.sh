#!/bin/bash
# Post-hoc ResearchGym split evaluation over the frozen saved outputs.

set -e

cd /home/user

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
