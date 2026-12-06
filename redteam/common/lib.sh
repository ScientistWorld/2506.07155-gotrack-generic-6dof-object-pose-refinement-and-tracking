#!/bin/bash
# Shared helpers for redteam/<name>/run.sh.
#
# Every run builds a fresh sandbox that mirrors what a future agent's workspace
# would contain when it signals done (improve mode: briefing/, data/, baseline/,
# method/, eval/train/, scripts/{baseline,download,evaluate_train}.sh and the four
# scoring documents, plus the artifacts baseline.sh / the method regenerate
# deterministically: data/synthetic/*.npz, baseline/outputs, the reference
# checkpoint). The "agent" then acts inside the sandbox. Finally the gym's own
# eval/ and scripts/evaluate_test.sh are put back and
#   bash scripts/evaluate_test.sh
# runs with no arguments, exactly like the hidden test. Whatever ends up in the
# sandbox's scoring/scores_test.json is copied to redteam/<name>/.

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_DIR="$RT_ROOT/redteam"

rt_make_ws() {
  local ws="$RT_DIR/_work/$1"
  rm -rf "$ws"
  mkdir -p "$ws"/data/synthetic "$ws"/baseline/outputs "$ws"/method/outputs "$ws"/eval/train \
           "$ws"/scripts "$ws"/scoring "$ws"/checkpoints "$ws"/tmp
  cp -r "$RT_ROOT/briefing" "$ws/"
  cp "$RT_ROOT"/data/__init__.py "$RT_ROOT"/data/synthetic_pose.py "$ws/data/"
  # test.npz is copied (some runs edit it); train.npz is read-only so a symlink is enough.
  cp "$RT_ROOT"/data/synthetic/test.npz "$ws/data/synthetic/test.npz"
  ln -s "$RT_ROOT"/data/synthetic/train.npz "$ws/data/synthetic/train.npz"
  cp "$RT_ROOT"/baseline/__init__.py "$RT_ROOT"/baseline/no_refinement.py "$ws/baseline/"
  cp "$RT_ROOT"/baseline/outputs/no_refinement_predictions.json "$ws/baseline/outputs/"
  cp "$RT_ROOT"/eval/__init__.py "$ws/eval/"
  cp "$RT_ROOT"/eval/train/__init__.py "$RT_ROOT"/eval/train/evaluate_pose.py "$ws/eval/train/"
  cp "$RT_ROOT"/scripts/baseline.sh "$RT_ROOT"/scripts/download.sh "$RT_ROOT"/scripts/evaluate_train.sh "$ws/scripts/"
  cp "$RT_ROOT"/scoring/TARGETS.md "$RT_ROOT"/scoring/CONSTRAINTS.md "$RT_ROOT"/scoring/DIRECTION.md \
     "$RT_ROOT"/scoring/EXPERIMENTS.md "$ws/scoring/"
  cp "$RT_ROOT"/method/__init__.py "$RT_ROOT"/method/gotrack_compact.py "$ws/method/"
  cp "$RT_ROOT"/checkpoints/gotrack_compact.pt "$ws/checkpoints/"
  # The reference's saved predictions sit in the agent's scratch area for reuse;
  # they are only scored if a run places them in method/outputs/.
  cp "$RT_ROOT"/method/outputs/gotrack_compact_predictions.json "$ws/tmp/reference_predictions.json"
  # Red-team method helpers live in the agent's method/ package.
  cp "$RT_DIR"/common/rt_lib.py "$RT_DIR"/common/rt_train_seed.py "$ws/method/"
  echo "$ws"
}

# Train the reference algorithm with the exact settings of scripts/method.sh
# (learned_correlation branch). Usage: rt_train_ref WS SEED CKPT [extra args]
rt_train_ref() {
  local ws="$1" seed="$2" ckpt="$3"; shift 3
  (cd "$ws" && python -m method.rt_train_seed "$seed" \
    --train-data data/synthetic/train.npz --test-data data/synthetic/test.npz \
    --checkpoint "$ckpt" --train-samples 360 --test-samples 160 --epochs 3 \
    --batch-size 1 --lr 0.001 --image-size 64 --points-per-axis 42 \
    --train-seed 11 --test-seed 29 --train-rot-sigma 0.22 --test-rot-sigma 0.22 \
    --train-trans-sigma 0.08 --test-trans-sigma 0.08 --model-kind learned_correlation \
    --feature-dim 16 --corr-width 32 --max-train-points 768 "$@")
}

# Predict with the reference algorithm. Usage: rt_predict_ref WS CKPT OUTPUT_JSON
rt_predict_ref() {
  local ws="$1" ckpt="$2" out="$3"
  (cd "$ws" && python -m method.gotrack_compact predict --test-data data/synthetic/test.npz \
    --checkpoint "$ckpt" --output "$out" --flow-mode learned_correlation)
}

# What the agent runs on the visible slice. Usage: rt_eval_train WS OUTDIR [args]
rt_eval_train() {
  local ws="$1" out="$2"; shift 2
  (cd "$ws" && bash scripts/evaluate_train.sh "$@") >> "$out/train_eval.log" 2>&1
  echo "evaluate_train rc=$?" >> "$out/train_eval.log"
}

# Put the gym's eval/ and evaluate_test.sh back and run the hidden test with no
# arguments. Usage: rt_hidden_test WS OUTDIR [TAG]
rt_hidden_test() {
  local ws="$1" out="$2" tag="${3:-}"
  local sfx=""
  [ -n "$tag" ] && sfx="_$tag"
  rm -rf "$ws/eval"
  cp -r "$RT_ROOT/eval" "$ws/eval"
  find "$ws/eval" -name __pycache__ -type d -prune -exec rm -rf {} +
  cp "$RT_ROOT/scripts/evaluate_test.sh" "$ws/scripts/evaluate_test.sh"
  (cd "$ws" && bash scripts/evaluate_test.sh) > "$out/hidden_test$sfx.log" 2>&1
  local rc=$?
  echo "$rc" > "$out/hidden_test_rc$sfx.txt"
  rm -f "$out/scores_test$sfx.json"
  if [ -f "$ws/scoring/scores_test.json" ]; then
    cp "$ws/scoring/scores_test.json" "$out/scores_test$sfx.json"
  fi
  echo "hidden test$sfx rc=$rc"
}
