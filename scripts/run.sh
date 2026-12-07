#!/bin/bash
# Job entry point: reproduce the reference end to end (baseline, compact GoTrack
# training + prediction, validation and hidden-test scoring, validate.py).
# The full hardening verification is redteam/run_checks.sh.
cd "$(dirname "$0")/.."
bash scripts/reproduce.sh
