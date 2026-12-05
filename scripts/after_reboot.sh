#!/usr/bin/env bash
# After the reboot: check the GPU, finish the downloads, merge the EM model, run the smoke test.
# Start it in the background with:
#   tmux new -d -s study-setup 'scripts/after_reboot.sh 2>&1 | tee logs/after-reboot.log'
# Check progress:  tail -5 logs/after-reboot.log   (or: tmux attach -t study-setup, detach: Ctrl-b d)
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== GPU"; nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total --format=csv
echo "== downloads ($(date +%T))"; .venv/bin/python scripts/download_models.py
echo "== EM merge ($(date +%T))"; .venv/bin/python scripts/merge_em.py
echo "== smoke test ($(date +%T))"; .venv/bin/python scripts/smoke_test.py
echo "== finished ($(date +%T)); results in reports/setup-smoke.json"
