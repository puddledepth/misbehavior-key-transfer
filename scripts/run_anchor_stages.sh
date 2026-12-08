#!/usr/bin/env bash
# The main run's anchor stages, unattended (user's decision 2026-12-08: read more anchors in stages until the count
# check passes). Waits for stage 1's reads (tmux study-anchors), runs the round-2 check; if it is not settled, adds the
# pre-drawn block 2 to config.yaml, reads it and runs the check again. Stops at the first stage that passes; if stage 2
# fails too, the user decides. Uses no labels. Log: logs/anchor-stages.log
# Rerunning resumes: a step whose outcome is in the log is skipped, and the reads go on where they stopped. The GPU is
# also the desktop's (the user plays games on it): a model loads only when the card has room (8 GB free for a minute),
# and when the reads run out of GPU memory they wait for room and resume by themselves.
set -u -o pipefail
cd "$(dirname "$0")/.."
LOG=logs/anchor-stages.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
quiet() { grep --line-buffered -v -i 'warnings.warn\|UserWarning\|FutureWarning\|DeprecationWarning\|Loading weights\|Fetching'; }
logged() { grep -q "$1" "$LOG" 2>/dev/null; }

check() {   # $1: stage name; exit status 0 = settled
  OMP_NUM_THREADS=16 .venv/bin/python scripts/diagnostics/anchor_convergence_blocks.py 2>&1 | quiet > "logs/anchor-check-$1.log" \
    || { log "check ($1) failed, see logs/anchor-check-$1.log"; exit 1; }
  grep -q '\*\*Settled\*\*' "logs/anchor-check-$1.log"
}

gpu_room() {   # a 4-bit model plus its batches needs about 6 GB; with the desktop's share, 8 GB free
  local n=0 told=0 free
  while [ "$n" -lt 2 ]; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "${free:-0}" -ge 8000 ] 2>/dev/null; then n=$((n + 1)); else
      n=0
      [ "$told" = 1 ] || { log "waiting for the GPU: ${free:-?} MiB free, a model needs about 8,000"; told=1; }
    fi
    sleep 30
  done
}

reads() {   # stage 2's reads; out of GPU memory (another program took the card) -> wait for room, then resume
  local k attempt=logs/main-anchors-b2.attempt.log
  for k in $(seq 1 30); do
    gpu_room
    log "reading stage 2 (block 2) on the GPU (attempt $k)"
    .venv/bin/python scripts/phase4.py --stage main anchors 2>&1 | quiet | tee "$attempt" >> logs/main-anchors-b2.log && return 0
    grep -q "OutOfMemoryError\|CUDA out of memory" "$attempt" || return 1
    log "out of GPU memory (another program needs the card): waiting for room, then resuming"
  done
  return 1
}

# Stage 1
logged "STAGE 1 SETTLED" && exit 0
if ! logged "stage 1 not settled"; then
  until grep -q '^EXIT' logs/main-anchors-b1.log; do sleep 60; done
  code=$(awk '/^EXIT/ {print $2}' logs/main-anchors-b1.log)
  [ "$code" = "0" ] || { log "stage 1 reads failed (exit $code): stopping"; exit 1; }
  log "stage 1 reads done (554,145 anchors); running the check"
  if check stage1; then log "STAGE 1 SETTLED: the main fit uses 554,145 anchors"; exit 0; fi
  log "stage 1 not settled: adding stage 2 (block 2, 605,260 more) to config.yaml and reading it"
fi

# Stage 2
logged "STAGE 2 " && exit 0   # its verdict is in
if ! grep -q 'anchors_fit_wiki_b2.txt, 605260\]\]}' config.yaml; then
  .venv/bin/python - <<'EOF' || { log "config edit failed: stopping"; exit 1; }
p = "config.yaml"
s = open(p).read()
a = "anchors: {main: [554145, 1000],"
b = "anchor_fit_blocks: {main: [[anchors_fit_wiki.txt, 40000], [anchors_fit_wiki_b1.txt, 514145]]}"
assert s.count(a) == 1 and s.count(b) == 1, "config is not in the stage-1 state"
s = s.replace(a, "anchors: {main: [1159405, 1000],").replace(
    b, b[:-2] + ", [anchors_fit_wiki_b2.txt, 605260]]}  # stage 2 (unattended, scripts/run_anchor_stages.sh)")
open(p, "w").write(s)
EOF
fi
reads || { log "stage 2 reads failed: stopping (rerun this script to resume)"; exit 1; }
log "stage 2 reads done (1,159,405 anchors); running the check"
if check stage2; then log "STAGE 2 SETTLED: the main fit uses 1,159,405 anchors"
else log "STAGE 2 NOT SETTLED: the user decides with the measured agreement"; fi
