#!/bin/bash
# Red-team audit job (temporary; restored from git after the audit).
cd "$(dirname "$0")/.."
bash redteam/run_all.sh
