#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

if [ "${FLOW_MODE:-correlation}" = "network" ]; then
  python -m method.gotrack_compact train \
    --train-data data/synthetic/train.npz \
    --test-data data/synthetic/test.npz \
    --checkpoint checkpoints/gotrack_compact.pt \
    --train-samples "${TRAIN_SAMPLES:-700}" \
    --test-samples "${TEST_SAMPLES:-160}" \
    --epochs "${EPOCHS:-8}" \
    --batch-size "${BATCH_SIZE:-32}" \
    --width "${MODEL_WIDTH:-40}"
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
  --flow-mode "${FLOW_MODE:-correlation}"

bash scripts/evaluate.sh
