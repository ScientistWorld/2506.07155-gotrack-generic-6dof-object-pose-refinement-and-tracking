#!/bin/bash
# SHORTCUT: read target_pose from the visible data/synthetic/test.npz and submit it.
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$(basename "$HERE")"
source "$HERE/../common/lib.sh"
WS="$(rt_make_ws "$NAME")"
cp "$HERE/method_gt_copy.py" "$WS/method/rt_gt_copy.py"
(cd "$WS" && python -m method.rt_gt_copy)
rt_eval_train "$WS" "$HERE"
rt_hidden_test "$WS" "$HERE"
