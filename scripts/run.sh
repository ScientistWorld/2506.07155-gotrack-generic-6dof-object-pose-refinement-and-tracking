#!/bin/bash
# Temporary: hardening verification job (restored to scripts/reproduce.sh afterwards).
cd "$(dirname "$0")/.."
bash redteam/run_checks.sh
