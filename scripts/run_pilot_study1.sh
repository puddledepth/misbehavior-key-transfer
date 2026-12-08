#!/usr/bin/env bash
# Pilot of Study 1's dark test by steering (user's decisions 2026-12-08): tests the code on the real models and
# measures the base rate and clustering on dark prompts for the precision estimate. Pilot answers are never reused.
# Start:  tmux new -d -s study-s1 'systemd-inhibit --what=sleep:idle --who=study --why="study 1 pilot" scripts/run_pilot_study1.sh 2>&1 | tee -a logs/pilot-study1.log'
set -euo pipefail
cd "$(dirname "$0")/.."
.venv/bin/python scripts/study1.py --stage pilot dark count match gen label analyze report
echo "[$(date +%T)] == STUDY1 PILOT FINISHED"
