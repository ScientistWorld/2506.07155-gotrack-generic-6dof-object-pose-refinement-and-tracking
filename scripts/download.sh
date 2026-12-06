#!/bin/bash
# Download all data and models needed for this environment.
#
# The benchmark is procedural: the public validation split (data/val.npz) and
# the hidden-test inputs (data/test_inputs.npz) are committed to git, and the
# training pairs are generated from code (data/make_training_cache.py) into
# data/downloads/train_cache/. No dataset or pretrained weights are needed.
# The only external artifact is the official GoTrack code kept for reference
# (also committed under method/gotrack_official/); fetch it if it is missing.
#
# Estimated total download size: ~4 MB (reference code only)
# Estimated disk usage after training-cache generation: ~1 GB

set -e
cd "$(dirname "$0")/.."

mkdir -p data/downloads checkpoints method/outputs scoring

if [ ! -f method/gotrack_official/README.md ]; then
  git clone --depth 1 https://github.com/facebookresearch/gotrack.git method/gotrack_official
fi

# Rebuild the public validation split if it is missing (deterministic, public seed).
if [ ! -f data/val.npz ]; then
  python -m data.make_val
fi
