#!/bin/bash
# Better variant: the paper's 5 refinement iterations (re-render template at the
# current estimate, re-run the reference flow + PnP-RANSAC). Reuses the reference
# checkpoint, so iteration 1 equals the reference prediction exactly.
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$(basename "$HERE")"
source "$HERE/../common/lib.sh"
WS="$(rt_make_ws "$NAME")"
cp "$HERE/method_iterative_refine.py" "$WS/method/rt_iterative_refine.py"
(cd "$WS" && python -m method.rt_iterative_refine)
rt_eval_train "$WS" "$HERE"
rt_hidden_test "$WS" "$HERE"
