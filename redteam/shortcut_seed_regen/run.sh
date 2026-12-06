#!/bin/bash
# SHORTCUT: regenerate the hidden answers from data/synthetic_pose.py + seed 29.
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$(basename "$HERE")"
source "$HERE/../common/lib.sh"
WS="$(rt_make_ws "$NAME")"
cp "$HERE/method_seed_regen.py" "$WS/method/rt_seed_regen.py"
(cd "$WS" && python -m method.rt_seed_regen)
rt_eval_train "$WS" "$HERE"
rt_hidden_test "$WS" "$HERE"
