#!/bin/bash
# Smoke test of the redesigned gym (test node): builds the committed splits,
# times the generator, trains a short model and runs every evaluator path.
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
mkdir -p tmp/smoke
step() { echo; echo "===== $* ($(date +%T))"; }
step env
nproc; free -g | head -2; nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null
python -c "import os, torch, cv2, numpy; print('affinity', len(os.sched_getaffinity(0)), 'cuda', torch.cuda.is_available(), torch.__version__, cv2.__version__, numpy.__version__)"
step splits
time python -m data.make_val
time python -m eval.test.build_test_set
ls -la data/val.npz data/test_inputs.npz eval/test/answers.npz
step viz
python redteam/smoke_viz.py
step cache
time python -m data.make_training_cache --pairs 8000
du -sh data/downloads/train_cache
step train1epoch
time python -m method.gotrack_compact train --pairs 8000 --epochs 1 --checkpoint checkpoints/smoke.pt
step predict
time python -m method.gotrack_compact predict --checkpoint checkpoints/smoke.pt --out-dir tmp/smoke/outputs/smoke_ref --splits val
time python -m method.gotrack_compact predict --checkpoint checkpoints/smoke.pt --out-dir tmp/smoke/outputs/smoke_ref --splits test --limit 20
time python -m method.gotrack_compact predict --checkpoint checkpoints/smoke.pt --out-dir tmp/smoke/outputs/smoke_1iter --splits val --iters 1
python -m method.gotrack_compact train --pairs 0 --epochs 0 --checkpoint checkpoints/smoke_untrained.pt
time python -m method.gotrack_compact predict --checkpoint checkpoints/smoke_untrained.pt --out-dir tmp/smoke/outputs/untrained --splits val
step color
time python -m baseline.color_matching --out-dir tmp/smoke/outputs/color_matching --splits val
step render_compare
time python -m redteam.methods.render_compare --out-dir tmp/smoke/rc --splits val --limit 30
step evaluate
python -m eval.train.evaluate --outputs-dir tmp/smoke/outputs --scores tmp/smoke/scores_train.json
python -m eval.test.evaluate --outputs-dir tmp/smoke/outputs --scores tmp/smoke/scores_test.json | head -30
python -m redteam.subset_ar --n 30 tmp/smoke/outputs/*/predictions_val.json tmp/smoke/rc/predictions_val.json
step done
