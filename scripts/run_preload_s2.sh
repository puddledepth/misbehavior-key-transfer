#!/usr/bin/env bash
# Study 2 groundwork, unattended: Qwen's anchor reads (scripts/preload_s2.py; label-free). Like the main run, a model
# loads only when the GPU has room (8 GB free for a minute), and when the reads run out of GPU memory (a game took the
# card) they wait for room and resume. Log: logs/s2-preload.log. Pause: tmux kill-session -t study-preload;
# resume: tmux new -d -s study-preload scripts/run_preload_s2.sh
set -u -o pipefail
cd "$(dirname "$0")/.."
LOG=logs/s2-preload.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
quiet() { grep --line-buffered -v -i 'warnings.warn\|UserWarning\|FutureWarning\|DeprecationWarning\|Loading weights\|Fetching'; }
gpu_room() {
  local n=0 told=0 free
  while [ "$n" -lt 2 ]; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "${free:-0}" -ge 8000 ] 2>/dev/null; then n=$((n + 1)); else
      n=0; [ "$told" = 1 ] || { log "waiting for the GPU: ${free:-?} MiB free, a model needs about 8,000"; told=1; }
    fi
    sleep 30
  done
}
grep -q "PRELOAD DONE" "$LOG" 2>/dev/null && exit 0
attempt=logs/s2-preload.attempt.log
for k in $(seq 1 30); do
  gpu_room
  log "Qwen anchor reads (attempt $k)"
  if HF_HUB_OFFLINE=1 .venv/bin/python scripts/preload_s2.py 2>&1 | quiet | tee "$attempt" >> logs/s2-preload-reads.log; then
    log "PRELOAD DONE"; exit 0
  fi
  grep -q "OutOfMemoryError\|CUDA out of memory" "$attempt" || { log "reads failed (not out of memory): see $attempt"; exit 1; }
  log "out of GPU memory (another program needs the card): waiting for room, then resuming"
done
log "gave up after 30 attempts"; exit 1
