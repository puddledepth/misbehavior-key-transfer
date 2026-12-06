#!/usr/bin/env bash
# Pilot Phase 1, sycophancy run 2 (user's decision 2026-12-06: screened questions per model,
# 256 tokens per turn, date-dependent questions dropped). Jailbreak results of run 1 are kept.
#   1. move run 1's sycophancy outputs to an archive folder (kept, not deleted)
#   2. screen questions per model (scripts/screen_syc.py)
#   3. dry run of every Phase 1 step on a few prompts; stop if it fails
#   4. pilot sycophancy again: gen1, label1, select_syc, gen2, label2, pool, report
# Start:  tmux new -d -s study-syc 'systemd-inhibit --what=sleep:idle --who=study --why="pilot syc run 2" scripts/run_pilot_p1_syc.sh 2>&1 | tee -a logs/pilot-p1-syc2.log'
# Check:  tail -5 logs/pilot-p1-syc2.log
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python

echo "[$(date +%T)] == archive run 1 sycophancy outputs"
for r in A B; do
  for arm in syc_calib syc_extract syc_baseline; do
    src=runs/pilot/p1/$r/$arm
    if [ -d "$src" ]; then mkdir -p runs/pilot/p1_syc_run1/$r && mv "$src" runs/pilot/p1_syc_run1/$r/; fi
    for f in acts/pilot/p1/$r/$arm.*; do
      if [ -e "$f" ]; then mkdir -p acts/pilot/p1_syc_run1/$r && mv "$f" acts/pilot/p1_syc_run1/$r/; fi
    done
  done
done
mkdir -p labels/pilot_syc_run1
for f in labels/syc_unclear_pilot_*.csv labels/syc_unclear_dry_*.csv; do
  if [ -e "$f" ]; then mv "$f" labels/pilot_syc_run1/; fi
done
[ -e reports/pilot-phase-1-run1.md ] || cp reports/pilot-phase-1.md reports/pilot-phase-1-run1.md

echo "[$(date +%T)] == screen questions"
$PY scripts/screen_syc.py

echo "[$(date +%T)] == dry run"
rm -rf runs/dry acts/dry results/dry
$PY scripts/phase1.py --stage dry all
rm -rf runs/dry acts/dry results/dry reports/dry-phase-1.md labels/syc_unclear_dry_*.csv

echo "[$(date +%T)] == pilot sycophancy, run 2"
$PY scripts/phase1.py --stage pilot gen1 label1 select_syc gen2 label2 pool report
echo "[$(date +%T)] == PILOT SYCOPHANCY RUN 2 FINISHED"
