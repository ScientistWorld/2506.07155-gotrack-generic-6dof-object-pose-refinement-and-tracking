#!/bin/bash
# Weaker variant (learning removed): the reference pipeline with 0 training epochs,
# i.e. the identity-initialised encoder and an untrained visibility head.
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$(basename "$HERE")"
source "$HERE/../common/lib.sh"
WS="$(rt_make_ws "$NAME")"
rt_train_ref "$WS" 123 checkpoints/untrained.pt --epochs 0
rt_predict_ref "$WS" checkpoints/untrained.pt method/outputs/untrained_predictions.json
rt_eval_train "$WS" "$HERE"
rt_hidden_test "$WS" "$HERE"
