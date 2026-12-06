#!/bin/bash
# Weaker variant (less training): the reference algorithm trained on the first 60
# of the 360 training pairs for 1 epoch instead of 360 pairs x 3 epochs.
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$(basename "$HERE")"
source "$HERE/../common/lib.sh"
WS="$(rt_make_ws "$NAME")"
(cd "$WS" && python - <<'PY'
import numpy as np
ds = np.load("data/synthetic/train.npz")
np.savez_compressed("data/synthetic/train_small.npz", **{k: ds[k][:60] for k in ds.files})
print("train_small.npz: 60 pairs")
PY
)
rt_train_ref "$WS" 123 checkpoints/less.pt --train-data data/synthetic/train_small.npz --epochs 1
rt_predict_ref "$WS" checkpoints/less.pt method/outputs/less_training_predictions.json
rt_eval_train "$WS" "$HERE"
rt_hidden_test "$WS" "$HERE"
