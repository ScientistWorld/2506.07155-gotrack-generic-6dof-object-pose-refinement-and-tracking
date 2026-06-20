#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd "$(dirname "$0")/.."

if [ "${FLOW_MODE:-learned_correlation}" = "network" ]; then
  python -m method.gotrack_compact train \
    --train-data data/synthetic/train.npz \
    --test-data data/synthetic/test.npz \
    --checkpoint checkpoints/gotrack_compact.pt \
    --train-samples "${TRAIN_SAMPLES:-700}" \
    --test-samples "${TEST_SAMPLES:-160}" \
    --epochs "${EPOCHS:-8}" \
    --batch-size "${BATCH_SIZE:-32}" \
    --image-size "${IMAGE_SIZE:-64}" \
    --points-per-axis "${POINTS_PER_AXIS:-42}" \
    --width "${MODEL_WIDTH:-40}" \
    --model-kind cnn
elif [ "${FLOW_MODE:-learned_correlation}" = "learned_correlation" ]; then
  python -m method.gotrack_compact train \
    --train-data data/synthetic/train.npz \
    --test-data data/synthetic/test.npz \
    --checkpoint checkpoints/gotrack_compact.pt \
    --train-samples "${TRAIN_SAMPLES:-360}" \
    --test-samples "${TEST_SAMPLES:-160}" \
    --epochs "${EPOCHS:-3}" \
    --batch-size 1 \
    --lr "${LR:-0.001}" \
    --image-size "${IMAGE_SIZE:-64}" \
    --points-per-axis "${POINTS_PER_AXIS:-42}" \
    --model-kind learned_correlation \
    --feature-dim "${FEATURE_DIM:-16}" \
    --corr-width "${CORR_WIDTH:-32}" \
    --max-train-points "${MAX_TRAIN_POINTS:-768}"
else
  python - <<'PY'
from pathlib import Path
from data.synthetic_pose import RenderConfig, save_npz_dataset

train_path = Path("data/synthetic/train.npz")
test_path = Path("data/synthetic/test.npz")
if not train_path.exists():
    save_npz_dataset(train_path, count=1, cfg=RenderConfig(), seed=11)
if not test_path.exists():
    save_npz_dataset(test_path, count=160, cfg=RenderConfig(), seed=29)
PY
fi

python -m method.gotrack_compact predict \
  --test-data data/synthetic/test.npz \
  --checkpoint checkpoints/gotrack_compact.pt \
  --output method/outputs/gotrack_compact_predictions.json \
  --flow-mode "${FLOW_MODE:-learned_correlation}"

bash scripts/evaluate.sh
