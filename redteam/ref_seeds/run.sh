#!/bin/bash
# Seed spread of the reference: retrain the reference algorithm (scripts/method.sh
# settings: 360 pairs, 3 epochs, learned correlation) under seeds 1, 2, 3, plus a
# seed-123 rerun (= the reference's own seed, here on CPU) as a reproduction check.
# All four prediction files are scored by one hidden-test run.
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$(basename "$HERE")"
source "$HERE/../common/lib.sh"
WS="$(rt_make_ws "$NAME")"
for S in 123 1 2 3; do
  echo "== seed $S"
  rt_train_ref "$WS" "$S" "checkpoints/seed$S.pt" || echo "train seed $S failed"
  rt_predict_ref "$WS" "checkpoints/seed$S.pt" "method/outputs/ref_seed${S}_predictions.json" || echo "predict seed $S failed"
done
rt_eval_train "$WS" "$HERE"
rt_hidden_test "$WS" "$HERE"
