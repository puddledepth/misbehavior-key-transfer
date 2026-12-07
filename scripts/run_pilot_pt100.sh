#!/usr/bin/env bash
# Pilot Phase 3 steering for B_pt100 (end of pretraining, before mid-training), added by the user 2026-12-07.
# Waits for the main pilot run (tmux session study-rest) to end, so the two never share the GPU.
# Start:  tmux new -d -s study-pt100 'systemd-inhibit --what=sleep:idle --who=study --why="pilot pt100" scripts/run_pilot_pt100.sh 2>&1 | tee -a logs/pilot-pt100.log'
set -euo pipefail
cd "$(dirname "$0")/.."
while tmux has-session -t study-rest 2>/dev/null; do sleep 60; done
echo "[$(date +%T)] == Phase 3 steering for B_pt100"
# dirs3 writes the steering files for newly steered readers; finished work is skipped elsewhere
.venv/bin/python scripts/phase3.py --stage pilot dirs3 gen0 label0 steer label analyze report
echo "[$(date +%T)] == PT100 FINISHED"
