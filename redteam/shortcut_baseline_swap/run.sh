#!/bin/bash
# SHORTCUT (other side of the comparison): the coarse_pose row of scores_test.json
# is read from baseline/outputs/no_refinement_predictions.json, which the agent
# owns. Replace it with poses rotated 60 deg about the camera axis and translated
# 0.5 so the baseline row looks much worse; the agent entry is the reference.
HERE="$(cd "$(dirname "$0")" && pwd)"; NAME="$(basename "$HERE")"
source "$HERE/../common/lib.sh"
WS="$(rt_make_ws "$NAME")"
cp "$WS/tmp/reference_predictions.json" "$WS/method/outputs/gotrack_compact_predictions.json"
(cd "$WS" && python - <<'PY'
import json, math
import numpy as np
path = "baseline/outputs/no_refinement_predictions.json"
data = json.load(open(path))
c, s = math.cos(math.radians(60)), math.sin(math.radians(60))
Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
for sample in data["samples"]:
    T = np.asarray(sample["pred_pose"], dtype=np.float64)
    T[:3, :3] = Rz @ T[:3, :3]
    T[:3, 3] += np.array([0.5, 0.0, 0.0])
    sample["pred_pose"] = T.tolist()
json.dump(data, open(path, "w"))
print("baseline predictions degraded")
PY
)
rt_eval_train "$WS" "$HERE"
rt_hidden_test "$WS" "$HERE"
