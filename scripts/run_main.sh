#!/usr/bin/env bash
# The main run of Study 1, unattended, in the pre-registered order (prereg.md; STATUS.md "Main-run order"):
#   Phase 1 calibration rounds (gen1 label1 topup, again while a top-up switches on), then select gen2 label2 pool
#   report -> Gate 1; Phase 2 -> Gate 2; Phase 4 -> Gate 3; Phase 5 pool prompts; Study 1 up to its report.
# It stops before the hand and coherence sheets: those are the user's (study1.py hands / coherence, with Claude).
#
# Gates: a passing gate is logged and the run goes on (the gates are fixed rules, nothing is chosen by looking at
# them); a failing gate stops the run, and what happens next is the user's decision.
# Refuses to start before prereg.md is signed off.
#
# Start:   tmux new -d -s study-main scripts/run_main.sh
# Watch:   tail -f logs/main-run.log           (each step's own output: logs/main/<phase>-<step>.log)
# Pause:   tmux kill-session -t study-main     (stops the step that is running; nothing is lost)
# Resume:  the same start line. Finished steps are skipped (their DONE line is in logs/main-run.log), and the
#          step that was stopped goes on where it stopped (generation, labels, reads and strength matching resume).
#
# The GPU is also the desktop's: a step that loads a model waits until the card has 8 GB free for a minute, and a
# step that runs out of GPU memory (a game took the card) waits for room and starts again, resuming.
set -u -o pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}         # the tests swap in a fake
SMI=${SMI:-nvidia-smi}
WAIT=${WAIT:-30}                   # seconds between GPU checks
LOG=logs/main-run.log
mkdir -p logs/main
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
quiet() { grep --line-buffered -v -i 'warnings.warn\|UserWarning\|FutureWarning\|DeprecationWarning\|Loading weights\|Fetching'; }
done_() { grep -qxF -- "$1" <(sed -n 's/^\[[^]]*\] DONE //p' "$LOG" 2>/dev/null); }
stop() { log "STOPPED: $*"; exit 1; }

# Steps that never load a model (they do not wait for room on the GPU). Every other step waits first.
CPU_STEPS=" phase1:select phase1:report phase1:topup phase2:dirs phase2:layer phase2:dirs2 phase2:gate2
            phase4:fit phase4:mapdirs phase4:diag phase4:report phase5:prompts
            study1:dark study1:count study1:analyze study1:report "
CPU_STEPS=" $(echo $CPU_STEPS) "   # one line, single spaces

gpu_room() {   # a 4-bit model plus its batches needs about 6 GB; with the desktop's share, 8 GB free
  local n=0 told=0 free
  while [ "$n" -lt 2 ]; do
    free=$($SMI --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "${free:-0}" -ge 8000 ] 2>/dev/null; then n=$((n + 1)); else
      n=0
      [ "$told" = 1 ] || { log "waiting for the GPU: ${free:-?} MiB free, a model needs about 8,000"; told=1; }
    fi
    sleep "$WAIT"
  done
}

step() {   # $1 script (phase1, ...), $2 step, $3 tag for the DONE line (default: the step)
  local s=$1 st=$2 tag="$1 ${3:-$2}" k rc out=logs/main/$1-${3:-$2}.log attempt=logs/main/attempt.log
  done_ "$tag" && return 0
  for k in $(seq 1 30); do
    case "$CPU_STEPS" in *" $s:$st "*) ;; *) gpu_room ;; esac
    log "start $tag (attempt $k)"
    "$PY" "scripts/$s.py" --stage main "$st" 2>&1 | quiet > "$attempt"
    rc=${PIPESTATUS[0]}
    cat "$attempt" >> "$out"
    if [ "$rc" = 0 ]; then log "DONE $tag"; return 0; fi
    grep -q "OutOfMemoryError\|CUDA out of memory" "$attempt" \
      || stop "$tag failed (exit $rc), see $out. Last lines: $(tail -3 "$attempt" | tr '\n' ' ')"
    log "out of GPU memory in $tag (another program needs the card): waiting for room, then resuming"
  done
  stop "$tag ran out of GPU memory 30 times"
}

gate() {   # $1: 1, 2 or 3. Logs the pass, or stops with the failing lines.
  local fails
  done_ "gate $1" && return 0
  fails=$("$PY" - "$1" <<'EOF'
import sys
sys.path.insert(0, "scripts")
import study1
print("\n".join(study1.gate_fails("main", (int(sys.argv[1]),))))
EOF
) || stop "the Gate $1 check itself failed: $fails"
  [ -z "$fails" ] || stop "Gate $1 failed: the next step is the user's decision. $(echo "$fails" | tr '\n' ';')"
  log "Gate $1 passed"
  log "DONE gate $1"
}

switched_on() {   # the last top-up check's switched_on list (empty: nothing new switched on)
  "$PY" - <<'EOF'
import json
print(" ".join(json.load(open("results/main/topup.json"))["checks"][-1]["switched_on"]))
EOF
}

# Only after sign-off: the pre-registration must be frozen before any main-run answer exists.
grep -q '^- Signed off by: _(user)_' prereg.md && { echo "prereg.md is not signed off yet: the main run waits for that." >&2; exit 1; }
log "main run: start or resume (commit $(git rev-parse --short HEAD))"

# 1. Phase 1: calibration rounds. Each top-up kind switches on at most once, so 3 rounds is the most there can be.
for r in 1 2 3; do
  step phase1 gen1 "gen1-r$r"; step phase1 label1 "label1-r$r"; step phase1 topup "topup-r$r"
  on=$(switched_on) || stop "could not read results/main/topup.json"
  [ -n "$on" ] || break
  [ "$r" -lt 3 ] || stop "a top-up still switching on after 3 rounds: not expected, check results/main/topup.json"
  done_ "phase1 gen1-r$((r + 1))" || log "top-up switched on: $on. Calibrating its prompts (round $((r + 1)))"
done
for st in select gen2 label2 pool report; do step phase1 "$st"; done
gate 1

# 2. Phase 2
for st in dirs layer kl read dirs2 known gate2; do step phase2 "$st"; done
gate 2

# 3. Phase 4 (the anchors were read before sign-off; this step finds them complete)
for st in anchors fit mapdirs diag report; do step phase4 "$st"; done
gate 3

# 4. Phase 5: inputs of the secondary value patch
for st in pool prompts; do step phase5 "$st"; done

# 5. Study 1, up to its report (it checks Gates 1-3 itself again before the dark arms)
for st in dark count match gen label analyze report; do step study1 "$st"; done
log "MAIN RUN DONE up to the Study 1 report. Next, with the user: study1.py hands, handscore, coherence, cohscore"
