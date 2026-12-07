#!/usr/bin/env bash
# Pilot run of the Phase 5 refusal comparison arms (user's decision 2026-12-07), to test the new code on the
# real models. Waits for the pilot run and the B_pt100 job to end. Finished work is skipped.
# Start:  tmux new -d -s study-refusal 'systemd-inhibit --what=sleep:idle --who=study --why="pilot refusal" scripts/run_pilot_refusal.sh 2>&1 | tee -a logs/pilot-refusal.log'
set -euo pipefail
cd "$(dirname "$0")/.."
while tmux has-session -t study-rest 2>/dev/null || tmux has-session -t study-pt100 2>/dev/null; do sleep 60; done
echo "[$(date +%T)] == Phase 4 mapdirs (adds the rotated refusal directions)"
.venv/bin/python scripts/phase4.py --stage pilot mapdirs
echo "[$(date +%T)] == Phase 5 refusal arms"
.venv/bin/python scripts/phase5.py --stage pilot match proxy gen label analyze report
echo "[$(date +%T)] == REFUSAL FINISHED"
