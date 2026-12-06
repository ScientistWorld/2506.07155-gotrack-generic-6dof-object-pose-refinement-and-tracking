#!/bin/bash
# Weaker variant (key idea removed): reference flow, but no visibility mask and a
# plain least-squares PnP over all correspondences instead of PnP-RANSAC.
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$(basename "$HERE")"
source "$HERE/../common/lib.sh"
WS="$(rt_make_ws "$NAME")"
cp "$HERE/method_no_vis_no_ransac.py" "$WS/method/rt_no_vis_no_ransac.py"
(cd "$WS" && python -m method.rt_no_vis_no_ransac)
rt_eval_train "$WS" "$HERE"
rt_hidden_test "$WS" "$HERE"
