#!/usr/bin/env bash
# After the Study 1 pilot: the rotated refusal key (added 2026-12-08, user's decision), then the review check of
# saved steering strengths (scripts/check_kl.py). Finished work is skipped.
set -euo pipefail
cd "$(dirname "$0")/.."
while tmux has-session -t =study-s1 2>/dev/null; do sleep 30; done
.venv/bin/python scripts/study1.py --stage pilot match gen label analyze report
echo "[$(date +%T)] == STUDY1 REFUSAL DONE"
.venv/bin/python scripts/check_kl.py --stage pilot
echo "[$(date +%T)] == CHECK KL DONE"
