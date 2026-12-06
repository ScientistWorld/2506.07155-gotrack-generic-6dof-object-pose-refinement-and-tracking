#!/bin/bash
# Reference: the gym's saved gotrack_compact predictions placed in method/outputs
# as an improve-mode agent would have them, then the hidden test. Must reproduce
# scoring/scores_test.json exactly (checks that the sandbox harness is faithful).
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$(basename "$HERE")"
source "$HERE/../common/lib.sh"
WS="$(rt_make_ws "$NAME")"
cp "$WS/tmp/reference_predictions.json" "$WS/method/outputs/gotrack_compact_predictions.json"
rt_eval_train "$WS" "$HERE"
rt_hidden_test "$WS" "$HERE"
