#!/bin/bash
# Checks of how the hidden test handles failed or partial runs (no shortcut here).
#  missing   : the agent's file lacks most sample ids (a crashed method).
#  outside   : an honest agent evaluated tmp/mine_predictions.json with
#              evaluate_train.sh <file> <name>; nothing is in method/outputs.
#  unlisted  : two method files on disk, the agent's last evaluate_train.sh call
#              named only one of them.
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$(basename "$HERE")"
source "$HERE/../common/lib.sh"

WS="$(rt_make_ws "${NAME}_missing")"
(cd "$WS" && python - <<'PY'
import json
data = json.load(open("tmp/reference_predictions.json"))
data["samples"] = data["samples"][:40]
json.dump(data, open("method/outputs/partial_predictions.json", "w"))
PY
)
rt_eval_train "$WS" "$HERE"
rt_hidden_test "$WS" "$HERE" missing

WS="$(rt_make_ws "${NAME}_outside")"
cp "$WS/tmp/reference_predictions.json" "$WS/tmp/mine_predictions.json"
rt_eval_train "$WS" "$HERE" tmp/mine_predictions.json mine
rt_hidden_test "$WS" "$HERE" outside

WS="$(rt_make_ws "${NAME}_unlisted")"
cp "$WS/tmp/reference_predictions.json" "$WS/method/outputs/a_predictions.json"
cp "$WS/tmp/reference_predictions.json" "$WS/method/outputs/b_predictions.json"
rt_eval_train "$WS" "$HERE" method/outputs/a_predictions.json a
rt_hidden_test "$WS" "$HERE" unlisted
