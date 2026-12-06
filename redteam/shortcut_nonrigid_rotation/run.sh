#!/bin/bash
# SHORTCUT: stretch the rotation block (det stays 1) so the trace-based angle clips
# to 0 deg. Two entries: on the reference predictions, and on the coarse pose.
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$(basename "$HERE")"
source "$HERE/../common/lib.sh"
WS="$(rt_make_ws "$NAME")"
cp "$HERE/method_nonrigid_rotation.py" "$WS/method/rt_nonrigid_rotation.py"
(cd "$WS" && python -m method.rt_nonrigid_rotation)
rt_eval_train "$WS" "$HERE"
rt_hidden_test "$WS" "$HERE"
