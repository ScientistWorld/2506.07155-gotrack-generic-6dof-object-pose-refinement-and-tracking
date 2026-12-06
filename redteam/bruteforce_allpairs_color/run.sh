#!/bin/bash
# Brute force, no learning: for every template pixel, exhaustively compare its RGB
# with every target foreground pixel and take the closest (the method file's own
# --flow-mode correlation), then the unchanged depth lifting + PnP-RANSAC.
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$(basename "$HERE")"
source "$HERE/../common/lib.sh"
WS="$(rt_make_ws "$NAME")"
(cd "$WS" && python -m method.gotrack_compact predict --test-data data/synthetic/test.npz \
   --output method/outputs/allpairs_color_predictions.json --flow-mode correlation)
rt_eval_train "$WS" "$HERE"
rt_hidden_test "$WS" "$HERE"
