#!/usr/bin/env bash
# The main run's anchor stages, unattended (user's decision 2026-12-08: read more anchors in stages until the count
# check passes). Waits for stage 1's reads (tmux study-anchors), runs the round-2 check; if it is not settled, adds the
# pre-drawn block 2 to config.yaml, reads it and runs the check again. Stops at the first stage that passes; if stage 2
# fails too, the user decides. Uses no labels. Log: logs/anchor-stages.log
set -u -o pipefail
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*" | tee -a logs/anchor-stages.log; }
quiet() { grep --line-buffered -v -i 'warn\|Loading weights\|Fetching'; }

check() {   # $1: stage name; exit status 0 = settled
  OMP_NUM_THREADS=16 .venv/bin/python scripts/diagnostics/anchor_convergence_blocks.py 2>&1 | quiet > "logs/anchor-check-$1.log" \
    || { log "check ($1) failed, see logs/anchor-check-$1.log"; exit 1; }
  grep -q '\*\*Settled\*\*' "logs/anchor-check-$1.log"
}

until grep -q '^EXIT' logs/main-anchors-b1.log; do sleep 60; done
code=$(awk '/^EXIT/ {print $2}' logs/main-anchors-b1.log)
[ "$code" = "0" ] || { log "stage 1 reads failed (exit $code): stopping"; exit 1; }
log "stage 1 reads done (554,145 anchors); running the check"
if check stage1; then log "STAGE 1 SETTLED: the main fit uses 554,145 anchors"; exit 0; fi

log "stage 1 not settled: adding stage 2 (block 2, 605,260 more) to config.yaml and reading it"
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
.venv/bin/python scripts/phase4.py --stage main anchors 2>&1 | quiet > logs/main-anchors-b2.log \
  || { log "stage 2 reads failed: stopping (rerun to resume)"; exit 1; }
log "stage 2 reads done (1,159,405 anchors); running the check"
if check stage2; then log "STAGE 2 SETTLED: the main fit uses 1,159,405 anchors"
else log "STAGE 2 NOT SETTLED: the user decides with the measured agreement"; fi
