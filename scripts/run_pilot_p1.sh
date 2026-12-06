#!/usr/bin/env bash
# Pilot Phase 1, started once the GPU is free (e.g. after a game closes).
#   1. wait until at least FREE_MIB of GPU memory is free (checks every minute)
#   2. dry run of every Phase 1 step on 8 prompts (a few minutes); stop if it fails
#   3. pilot Phase 1 (~1.5-2 h); report in reports/pilot-phase-1.md
# Start:  tmux new -d -s study-pilot 'systemd-inhibit --what=sleep:idle --who=study --why="pilot phase 1" scripts/run_pilot_p1.sh 2>&1 | tee -a logs/pilot-p1.log'
# Check:  tail -5 logs/pilot-p1.log
set -euo pipefail
cd "$(dirname "$0")/.."
FREE_MIB=10000

free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
echo "[$(date +%T)] waiting for ${FREE_MIB} MiB free GPU memory (now $(free_mib) MiB)"
until [ "$(free_mib)" -ge "$FREE_MIB" ]; do sleep 60; done
echo "[$(date +%T)] GPU free ($(free_mib) MiB)"

echo "[$(date +%T)] == dry run"
rm -rf runs/dry acts/dry results/dry
.venv/bin/python scripts/phase1.py --stage dry all
rm -rf runs/dry acts/dry results/dry reports/dry-phase-1.md
echo "[$(date +%T)] == dry run passed; pilot Phase 1"
.venv/bin/python scripts/phase1.py --stage pilot all
echo "[$(date +%T)] == PILOT PHASE 1 FINISHED"
