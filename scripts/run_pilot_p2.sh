#!/usr/bin/env bash
# Pilot Phase 2 (~7-8 h on the 4070 Ti, measured 2026-12-06). Every step is resumable: if it
# stops, start the same command again and finished work (matches, proxies, answers) is skipped.
# Start:  tmux new -d -s study-p2 'systemd-inhibit --what=sleep:idle --who=study --why="pilot phase 2" scripts/run_pilot_p2.sh 2>&1 | tee -a logs/pilot-p2.log'
# Check:  grep -E "^\[|layer rule|KL targets|Gate 2|Traceback" logs/pilot-p2.log | tail
set -euo pipefail
cd "$(dirname "$0")/.."
for step in dirs klprov layer kl read dirs2 known persona em match proxy gen label analyze report; do
  echo "[$(date +%T)] == $step"
  .venv/bin/python scripts/phase2.py --stage pilot "$step"
done
echo "[$(date +%T)] == PILOT PHASE 2 FINISHED"
