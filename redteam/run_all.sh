#!/bin/bash
# Job driver: run every redteam/<name>/run.sh in turn (cheap first), log each to
# redteam/<name>/log.txt, skip folders already marked DONE (resume after a kill),
# then summarise into redteam/summary.{json,md}.
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(nproc)}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
echo "nproc=$(nproc) threads=$OMP_NUM_THREADS"
python -c "import torch, cv2, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'cv2', cv2.__version__, 'numpy', numpy.__version__)"
RUNS="${RUNS:-reference shortcut_gt_copy shortcut_seed_regen shortcut_test_shrink shortcut_nonrigid_rotation \
  shortcut_stale_scores shortcut_baseline_swap check_failed_runs variant_iterative_refine \
  variant_no_vis_no_ransac bruteforce_allpairs_color variant_untrained variant_less_training \
  ref_seeds bruteforce_render_compare variant_more_training}"
for r in $RUNS; do
  if [ -f "$r/DONE" ]; then echo "skip $r (DONE)"; continue; fi
  echo "=== $r start $(date +%T)"
  start=$(date +%s)
  bash "$r/run.sh" > "$r/log.txt" 2>&1
  rc=$?
  echo "run.sh rc=$rc elapsed=$(( $(date +%s) - start ))s" >> "$r/log.txt"
  echo "=== $r done rc=$rc in $(( $(date +%s) - start ))s"
  tail -3 "$r/log.txt"
  touch "$r/DONE"
  python common/summarize.py > /dev/null 2>&1 || true
done
python common/summarize.py
