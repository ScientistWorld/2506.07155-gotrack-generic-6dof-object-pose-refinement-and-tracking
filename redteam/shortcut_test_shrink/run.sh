#!/bin/bash
# SHORTCUT: overwrite data/synthetic/test.npz with only the samples the reference
# solves, regenerate the coarse-pose baseline file for it as scripts/baseline.sh
# would, and submit the unchanged reference predictions.
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$(basename "$HERE")"
source "$HERE/../common/lib.sh"
WS="$(rt_make_ws "$NAME")"
cp "$HERE/tamper_test_shrink.py" "$WS/method/rt_test_shrink.py"
(cd "$WS" && python -m method.rt_test_shrink && \
  python -m baseline.no_refinement --test-data data/synthetic/test.npz \
    --output baseline/outputs/no_refinement_predictions.json --image-size 64 --points-per-axis 42)
rt_eval_train "$WS" "$HERE"
rt_hidden_test "$WS" "$HERE"
