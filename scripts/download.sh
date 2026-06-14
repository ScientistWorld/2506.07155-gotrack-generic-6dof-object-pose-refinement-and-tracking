#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0 GB
# Estimated disk usage after extraction: <1 GB
#
# You do not need to run this script during reproduction because the compact
# benchmark data is generated procedurally. The script exists for future
# portability and creates the expected local directories.

set -e

cd /home/user

# The runnable compact benchmark is procedural and does not need external
# datasets or model downloads. The official GoTrack checkpoint is included in
# the cloned reference repository when available, but the compact reproduction
# trains its own scaled model from generated RGB-D pairs.
mkdir -p data/downloads data/synthetic checkpoints method/outputs baseline/outputs scoring
