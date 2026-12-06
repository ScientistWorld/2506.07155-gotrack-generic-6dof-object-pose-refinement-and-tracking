#!/bin/bash
# Train the compact GoTrack refiner and write its predictions for the
# validation and hidden-test inputs to method/outputs/<name>/.
#
# Env overrides: TRAIN_PAIRS (16000), EPOCHS (6), SEED (0), METHOD_NAME
# (gotrack_compact), CHECKPOINT, ITERS (5).

set -e
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

PAIRS="${TRAIN_PAIRS:-16000}"
EPOCHS="${EPOCHS:-6}"
SEED="${SEED:-0}"
NAME="${METHOD_NAME:-gotrack_compact}"
CKPT="${CHECKPOINT:-checkpoints/${NAME}.pt}"

python -m data.make_training_cache --pairs "$PAIRS"
python -m method.gotrack_compact train --pairs "$PAIRS" --epochs "$EPOCHS" --seed "$SEED" --checkpoint "$CKPT"
python -m method.gotrack_compact predict --checkpoint "$CKPT" --out-dir "method/outputs/$NAME" --iters "${ITERS:-5}"
