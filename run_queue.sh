#!/usr/bin/env bash
# Usage: ./run_queue.sh <config> [config...]
# Runs ./bench.sh <config> story for each config, sequentially. A failed config
# (crash, health timeout) is logged and the queue moves on.
# After EVERY config (pass or fail) the raw artifacts (results/, logs/, configs/,
# bench.sh, run_queue.sh) are committed and pushed immediately — VPS time is
# limited, nothing important stays unpushed. Curated README tables are added in
# later follow-up commits.
set -uo pipefail
cd "$(dirname "$0")"

push_results() {  # push_results <config> <status>
  git add results logs configs bench.sh run_queue.sh 2>/dev/null
  git diff --cached --quiet && { echo "=== queue: nothing new to commit for $1"; return; }
  git commit -q -m "raw results: $1 ($2, story sweep, auto-commit from run_queue)"
  git push origin HEAD 2>&1 | tail -1
}

for cfg in "$@"; do
  echo "=== queue: starting $cfg at $(date -Is) ==="
  ./bench.sh "$cfg" story
  rc=$?
  echo "=== queue: finished $cfg (exit $rc) at $(date -Is) ==="
  push_results "$cfg" "$([ $rc -eq 0 ] && echo ok || echo FAILED-$rc)"
done
echo "=== queue: all done at $(date -Is) ==="
