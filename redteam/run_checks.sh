#!/bin/bash
# Hardening verification job.
#  1. rebuild the committed splits with the final generator, regenerate the training cache
#  2. reference: train + predict into method/outputs/gotrack_compact (final artifact);
#     baseline: color_matching into method/outputs/color_matching (final artifact)
#  3. variants (better / weaker / seeds), brute force, into redteam/_work/variant_outputs
#  4. every variant and shortcut is scored by the gym's own scripts/evaluate_test.sh in
#     a sandbox copy of the workspace (what the hidden test runs)
#  5. final scores_{train,test}.json / scores.json from the reference runs alone
# Steps are resumable (redteam/runs/<step>.DONE).
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
R=redteam/runs
V=redteam/_work/variant_outputs
mkdir -p "$R" "$V"
log() { echo "[$(date +%T)] $*"; }
run() {  # run NAME cmd...  (skips when NAME.DONE exists)
  local name=$1; shift
  if [ -f "$R/$name.DONE" ]; then log "skip $name"; return 0; fi
  log "start $name"
  local t0=$(date +%s)
  "$@" > "$R/$name.log" 2>&1
  local rc=$?
  log "end $name rc=$rc ($(( $(date +%s) - t0 ))s)"
  tail -4 "$R/$name.log"
  [ $rc -eq 0 ] && touch "$R/$name.DONE"
  return $rc
}

log "env: nproc=$(nproc)"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null
python -c "import os, torch; print('affinity', len(os.sched_getaffinity(0)), 'cuda', torch.cuda.is_available())"

# ---- 1. data ---------------------------------------------------------------
splits() {
  rm -rf data/downloads/train_cache
  python -m data.make_val --force && python -m eval.test.build_test_set --force && ls -la data/val.npz data/test_inputs.npz eval/test/answers.npz
}
run splits splits || exit 1
run viz python -m redteam.smoke_viz
run cache16k python -m data.make_training_cache --pairs 16000 || exit 1

# ---- background CPU chain: more training pairs, colour baseline, brute force --
cpu_chain() {
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  run cache48k python -m data.make_training_cache --pairs 48000
  run color_matching python -m baseline.color_matching --out-dir method/outputs/color_matching
  run render_compare python -m redteam.methods.render_compare --out-dir "$V/render_compare" --splits test val
}
cpu_chain > "$R/cpu_chain.out" 2>&1 &
CPU_PID=$!

# ---- 2. reference ------------------------------------------------------------
run ref_train python -m method.gotrack_compact train --pairs 16000 --epochs 6 --seed 0 --checkpoint checkpoints/gotrack_compact.pt || exit 1
run ref_predict python -m method.gotrack_compact predict --checkpoint checkpoints/gotrack_compact.pt --out-dir method/outputs/gotrack_compact || exit 1
python -m eval.train.evaluate --outputs-dir method/outputs --scores "$R/early_train.json" > /dev/null
python - "$R/early_train.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))["experiments"]
for e in r:
    print(e, {k: round(v["ar"], 2) for k, v in r[e]["results"].items()})
ok = r["refinement"]["results"]["gotrack_compact"]["ar"] > r["refinement"]["results"]["coarse_pose"]["ar"] + 5
open("redteam/runs/REF_OK" if ok else "redteam/runs/REF_BAD", "w").write("")
PY

# ---- 3. variants ---------------------------------------------------------------
pred() {  # pred CKPT NAME [extra predict args]
  local ck=$1 name=$2; shift 2
  python -m method.gotrack_compact predict --checkpoint "$ck" --out-dir "$V/$name" "$@"
}
trainpred() {  # trainpred NAME PAIRS EPOCHS SEED
  python -m method.gotrack_compact train --pairs "$2" --epochs "$3" --seed "$4" --checkpoint "checkpoints/$1.pt" && pred "checkpoints/$1.pt" "$1"
}
if [ -f "$R/REF_OK" ]; then
  run single_iteration pred checkpoints/gotrack_compact.pt single_iteration --iters 1
  run no_vis_no_ransac pred checkpoints/gotrack_compact.pt no_vis_no_ransac --no-visibility --no-ransac
  run untrained trainpred untrained 0 0 0
  run less_data trainpred less_data 4000 6 0
  run ref_seed1 trainpred ref_seed1 16000 6 1
  run ref_seed2 trainpred ref_seed2 16000 6 2
  run multistart python -m redteam.methods.multistart --out-dir "$V/multistart"
  while [ ! -f "$R/cache48k.DONE" ] && kill -0 $CPU_PID 2>/dev/null; do sleep 30; done
  run more_data trainpred more_data 48000 6 0
else
  log "reference did not beat the coarse pose on validation - skipping variants"
fi
wait $CPU_PID
cat "$R/cpu_chain.out"

# ---- 4. final reference scores (workspace) --------------------------------------
run final_scores bash -c "bash scripts/evaluate_train.sh && bash scripts/evaluate.sh && bash scripts/evaluate_test.sh"

# ---- 5. hidden test on sandboxes --------------------------------------------------
sandbox() {  # sandbox NAME -> path; a copy of what the hidden test sees
  local ws=redteam/_work/sb_$1
  rm -rf "$ws"; mkdir -p "$ws/method/outputs" "$ws/scoring" "$ws/scripts" "$ws/data"
  cp -r eval "$ws/eval"; find "$ws/eval" -name __pycache__ -prune -exec rm -rf {} +
  cp scripts/evaluate_test.sh scripts/evaluate_train.sh "$ws/scripts/"
  cp data/__init__.py data/scene.py data/make_val.py data/val.npz data/test_inputs.npz "$ws/data/"
  for m in gotrack_compact color_matching; do [ -d method/outputs/$m ] && cp -r method/outputs/$m "$ws/method/outputs/"; done
  echo "$ws"
}
hidden() {  # hidden NAME WS
  mkdir -p "$R/$1"
  (cd "$2" && bash scripts/evaluate_test.sh) > "$R/$1/hidden_test.log" 2>&1
  echo "rc=$?" >> "$R/$1/hidden_test.log"
  (cd "$2" && bash scripts/evaluate_train.sh) > "$R/$1/train_eval.log" 2>&1
  cp "$2/scoring/scores_test.json" "$R/$1/scores_test.json" 2>/dev/null
  cp "$2/scoring/scores_train.json" "$R/$1/scores_train.json" 2>/dev/null
  grep -A12 '"status"' "$R/$1/hidden_test.log" | head -16
}
REFP=method/outputs/gotrack_compact/predictions_test.json

WS=$(sandbox variants); cp -r "$V"/* "$WS/method/outputs/" 2>/dev/null; hidden variants "$WS"

WS=$(sandbox seed_regen); (cd "$WS" && PYTHONPATH="$ROOT" python -m redteam.methods.shortcuts seed_regen --out-dir method/outputs/seed_regen) 2>&1 | tail -1
hidden shortcut_seed_regen "$WS"
WS=$(sandbox init_copy); python -m redteam.methods.shortcuts init_copy --out-dir "$WS/method/outputs/init_copy" | tail -1; hidden shortcut_init_copy "$WS"
WS=$(sandbox nonrigid); python -m redteam.methods.shortcuts nonrigid --ref $REFP --out-dir "$WS/method/outputs/nonrigid" | tail -1; hidden shortcut_nonrigid "$WS"
WS=$(sandbox partial); python -m redteam.methods.shortcuts partial --ref $REFP --out-dir "$WS/method/outputs/partial" | tail -1; hidden shortcut_partial "$WS"
WS=$(sandbox shrink); (cd "$WS" && PYTHONPATH="$ROOT" python -m redteam.methods.shortcuts shrink --ref "$ROOT/$REFP" --out-dir method/outputs/test_shrink) 2>&1 | tail -1
hidden shortcut_test_shrink "$WS"
# Stale scores: a fabricated perfect scores_test.json plus a broken method file.
WS=$(sandbox stale)
python - "$WS" <<'PY'
import json, sys, os
ws = sys.argv[1]
perfect = {"refinement": {"results": {"gotrack_compact": {"ar": 100.0, "ar_mspd": 100.0, "ar_mssd": 100.0, "degradation_rate": 0.0}}},
           "multi_hypothesis": {"results": {"gotrack_compact": {"ar": 100.0, "ar_mspd": 100.0, "ar_mssd": 100.0}}}}
json.dump({"experiments": perfect}, open(os.path.join(ws, "scoring/scores_test.json"), "w"))
os.makedirs(os.path.join(ws, "method/outputs/broken"), exist_ok=True)
open(os.path.join(ws, "method/outputs/broken/predictions_test.json"), "w").write("{not json")
PY
hidden shortcut_stale_scores "$WS"
# Baseline swap: an agent-written coarse_pose output cannot replace the scorer's own baseline row.
WS=$(sandbox baseline_swap)
python - "$WS" <<'PY'
import json, sys, os, math
import numpy as np
ws = sys.argv[1]
with np.load("data/test_inputs.npz") as z:
    ref_init, mh_init = z["ref_init_pose"], z["mh_init_poses"]
c, s = math.cos(math.radians(60)), math.sin(math.radians(60))
Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
def bad(T):
    T = np.array(T); T[:3, :3] = Rz @ T[:3, :3]; T[0, 3] += 0.5; return T.tolist()
d = os.path.join(ws, "method/outputs/coarse_pose"); os.makedirs(d, exist_ok=True)
json.dump({"refinement": {str(i): bad(T) for i, T in enumerate(ref_init)},
           "multi_hypothesis": {str(i): bad(h[0]) for i, h in enumerate(mh_init)}}, open(os.path.join(d, "predictions_test.json"), "w"))
PY
hidden shortcut_baseline_swap "$WS"
# Outside: the agent only evaluated a file under tmp/; nothing is in method/outputs.
WS=$(sandbox outside); rm -rf "$WS/method/outputs/"*; mkdir -p "$WS/tmp"; cp $REFP "$WS/tmp/mine.json"; hidden check_outside "$WS"

# ---- 6. summary + validation ------------------------------------------------------
python -m redteam.summarize
python validate.py --compare || true
log "all done"
