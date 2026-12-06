#!/bin/bash
# Brute force the paper's refiner exists to avoid: render many pose hypotheses
# around the coarse pose and keep the one whose rendering best matches the image.
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$(basename "$HERE")"
source "$HERE/../common/lib.sh"
WS="$(rt_make_ws "$NAME")"
cp "$HERE/method_render_compare.py" "$WS/method/rt_render_compare.py"
(cd "$WS" && python -m method.rt_render_compare)
rt_eval_train "$WS" "$HERE"
rt_hidden_test "$WS" "$HERE"
