#!/bin/bash
# Hand-crafted baseline: raw-colour template matching + PnP-RANSAC (no learning).
# Writes method/outputs/color_matching/predictions_{val,test}.json.
# The no-refinement baseline (`coarse_pose`) needs no script: both evaluators
# compute it themselves from the split's coarse poses.

set -e
cd "$(dirname "$0")/.."
python -m baseline.color_matching --out-dir method/outputs/color_matching
