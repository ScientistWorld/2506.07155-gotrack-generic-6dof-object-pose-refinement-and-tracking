#!/bin/bash
# Hidden-test evaluation: scores every method directory in method/outputs/
# (predictions_test.json) against answers held only in eval/test/ and writes
# scoring/scores_test.json. Any previous scores_test.json is removed first so a
# stale file can never survive a failed evaluation.

set -e
cd "$(dirname "$0")/.."
mkdir -p scoring
rm -f scoring/scores_test.json
python -m eval.test.evaluate --outputs-dir method/outputs --scores scoring/scores_test.json
