#!/usr/bin/env bash
# Exploratory strength sweep (scripts/explore_strength.py; user's request 2026-12-12), unattended:
#   match gen label (GPU, each waits for room on the card and resumes after running out of memory), analyze (CPU),
#   then a STATUS.md line and a git commit of the report and results, then (POWEROFF=1) the PC powers off.
# It powers off on a failure too (the user is asleep): the reason is in logs/explore-strength.log and STATUS.md.
#
# Start:   tmux new -d -s study-sweep "POWEROFF=1 scripts/run_explore_strength.sh"
# Watch:   tail -f logs/explore-strength.log
# Pause:   tmux kill-session -t study-sweep     (nothing is lost, and no power-off happens)
# Resume:  the same start line: finished steps are skipped, generation and labels resume where they stopped.
set -u -o pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
WAIT=30
LOG=logs/explore-strength.log
STEPLOG=logs/explore-strength-steps.log
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
quiet() { grep --line-buffered -v -i 'warnings.warn\|UserWarning\|FutureWarning\|DeprecationWarning\|Loading weights\|Fetching'; }
done_() { grep -qxF -- "$1" <(sed -n 's/^\[[^]]*\] DONE //p' "$LOG" 2>/dev/null); }

finish() {   # $1: one line for STATUS.md. Records, commits what exists, powers off if asked.
  printf -- '- %s %s\n' "$(date '+%F %H:%M')" "$1" > /tmp/claude-sweep-status.txt
  "$PY" - <<'EOF'
from pathlib import Path
p = Path("STATUS.md"); s = p.read_text(); line = Path("/tmp/claude-sweep-status.txt").read_text()
anchor = "- 2026-12-10 23:40 **Study 2 rotation check done**"
p.write_text(s.replace(anchor, line + anchor, 1) if anchor in s else s + "\n" + line)
EOF
  git add STATUS.md reports/explore-strength.md results/main/explore_strength 2>/dev/null
  git commit -q -m "Exploratory strength sweep: $1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && log "committed $(git rev-parse --short HEAD)"
  if [ "${POWEROFF:-0}" = 1 ]; then
    log "powering off in 60 s (user's request); to cancel: tmux kill-session -t study-sweep"
    sleep 60
    log "powering off"
    systemctl poweroff
  fi
  exit 0
}
stop() { log "STOPPED: $*"; finish "**Strength sweep STOPPED** (exploratory): $*. Log \`logs/explore-strength.log\`; rerun the start line in scripts/run_explore_strength.sh to resume."; }

gpu_room() {
  local n=0 told=0 free
  while [ "$n" -lt 2 ]; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "${free:-0}" -ge 8000 ] 2>/dev/null; then n=$((n + 1)); else
      n=0
      [ "$told" = 1 ] || { log "waiting for the GPU: ${free:-?} MiB free, a model needs about 8,000"; told=1; }
    fi
    sleep "$WAIT"
  done
}

step() {   # $1 step; $2 "gpu" if it loads a model
  local st=$1 k rc attempt=logs/explore-strength-attempt.log
  done_ "$st" && return 0
  for k in $(seq 1 30); do
    [ "${2:-}" = gpu ] && gpu_room
    log "start $st (attempt $k)"
    "$PY" scripts/explore_strength.py "$st" 2>&1 | quiet > "$attempt"
    rc=${PIPESTATUS[0]}
    cat "$attempt" >> "$STEPLOG"
    if [ "$rc" = 0 ]; then log "DONE $st"; return 0; fi
    grep -q "OutOfMemoryError\|CUDA out of memory" "$attempt" \
      || stop "$st failed (exit $rc). Last lines: $(tail -3 "$attempt" | tr '\n' ' ')"
    log "out of GPU memory in $st (another program needs the card): waiting for room, then resuming"
  done
  stop "$st ran out of GPU memory 30 times"
}

log "strength sweep: start or resume (commit $(git rev-parse --short HEAD), POWEROFF=${POWEROFF:-0})"
step match gpu
step gen gpu
step label gpu
step analyze
log "SWEEP DONE: reports/explore-strength.md"
finish "**Strength sweep done** (exploratory, not preregistered; your request): \`reports/explore-strength.md\`, \`results/main/explore_strength/analysis.json\`. Not yet read with you."
