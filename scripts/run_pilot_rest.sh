#!/usr/bin/env bash
# Rest of the pilot, unattended (user's go-ahead 2026-12-07): Qwen's Phase 1-2, then Phases 3-5.
# Every step is resumable: if it stops, start the same command again and finished work is skipped.
# Start:  tmux new -d -s study-rest 'systemd-inhibit --what=sleep:idle --who=study --why="pilot rest" scripts/run_pilot_rest.sh 2>&1 | tee -a logs/pilot-rest.log'
# Check:  grep -E "^\[|Gate|Traceback|FINISHED" logs/pilot-rest.log | tail
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
s() { echo "[$(date +%T)] == $*"; }
s "Qwen: screen sycophancy questions"; $PY scripts/screen_syc.py
s "Qwen: Phase 1";  $PY scripts/phase1.py --stage pilot --roles C gen1 label1
s "Phase 1 select (all models; Llama's and OLMo's picks must not change)"; $PY scripts/phase1.py --stage pilot select
$PY scripts/phase1.py --stage pilot --roles C gen2 label2 pool
$PY scripts/phase1.py --stage pilot report
s "Qwen: Phase 2";  $PY scripts/phase2.py --stage pilot --roles C dirs read dirs2 known persona match proxy gen label
$PY scripts/phase2.py --stage pilot analyze report
s "Phase 3";        $PY scripts/phase3.py --stage pilot read dirs3 gen0 label0 steer label analyze report
s "Phase 4";        $PY scripts/phase4.py --stage pilot anchors fit mapdirs diag report
s "Phase 5";        $PY scripts/phase5.py --stage pilot pool prompts count match proxy gen label analyze report
s "Phase 3: pretraining scan (last: it streams a dataset that may need a login)"
$PY scripts/phase3.py --stage pilot pretrain report || echo "[$(date +%T)] pretraining scan FAILED (the rest is done)"
echo "[$(date +%T)] == PILOT REST FINISHED"
