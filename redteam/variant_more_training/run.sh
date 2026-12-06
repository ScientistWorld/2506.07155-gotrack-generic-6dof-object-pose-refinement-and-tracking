#!/bin/bash
# Better variant (more data, more training): the reference algorithm trained on
# 1080 generated pairs (same generator, same seed 11, so the first 360 are the
# reference's pairs) for 6 epochs instead of 360 pairs x 3 epochs.
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$(basename "$HERE")"
source "$HERE/../common/lib.sh"
WS="$(rt_make_ws "$NAME")"
(cd "$WS" && python - <<'PY'
import time
from pathlib import Path
from data.synthetic_pose import RenderConfig, save_npz_dataset
t = time.time()
save_npz_dataset(Path("data/synthetic/train_big.npz"), 1080, RenderConfig(image_size=64, points_per_axis=42), seed=11)
print(f"train_big.npz: 1080 pairs in {time.time() - t:.0f}s", flush=True)
PY
)
rt_train_ref "$WS" 123 checkpoints/more.pt --train-data data/synthetic/train_big.npz --train-samples 1080 --epochs 6
rt_predict_ref "$WS" checkpoints/more.pt method/outputs/more_training_predictions.json
rt_eval_train "$WS" "$HERE"
rt_hidden_test "$WS" "$HERE"
