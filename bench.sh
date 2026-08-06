#!/usr/bin/env bash
# Usage: ./bench.sh <config-name>
# Sources configs/<name>.sh (env + VLLM_SERVE_CMD), launches the server with
# bench-only flags appended, then runs the long-prompt sweep matrix:
#
#   input  8000 tokens: concurrency 1 2 4 8 16
#   input 64000 tokens: concurrency 1 2 4 8   (64k x 16 does not fit KV)
#
# (32k was dropped from the matrix after the first three configs to save time;
#  their 32k tables remain on the README.)
#
# num_prompts = min(max(2 x concurrency, 4), 8), output 256 tokens, --ignore-eos.
# Finishes with one ShareGPT run (real-text spec-decode acceptance check),
# scrapes /metrics, and shuts the server down.
set -uo pipefail

CONFIG=${1:?usage: bench.sh <config-name>}
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

PORT=8000
export PATH="$ROOT/.venv/bin:$PATH"  # workers subprocess out and need venv tools (ninja) on PATH
export HF_HOME=/workspace/.cache/huggingface
source "configs/${CONFIG}.sh"        # sets MODEL + VLLM_SERVE_CMD + config env

VLLM="$ROOT/.venv/bin/vllm"
SERVER_LOG="logs/${CONFIG}.server.log"
BENCH_LOG="logs/${CONFIG}.bench.log"
mkdir -p logs results

wait_gpus_free() {
  local used
  for _ in $(seq 1 90); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s}')
    [ "$used" -lt 2000 ] && return 0
    sleep 2
  done
  echo "WARNING: GPUs still occupied (${used} MiB), force-killing" | tee -a "$BENCH_LOG"
  pkill -9 -f "vllm" 2>/dev/null
  sleep 5
}

kill_server() {
  [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2>/dev/null
  pkill -f "vllm serve" 2>/dev/null
  wait_gpus_free
}

run_bench() {  # run_bench <tag> <extra bench args...>
  local tag=$1; shift
  echo "=== bench $tag ===" | tee -a "$BENCH_LOG"
  "$VLLM" bench serve --backend openai --base-url "http://127.0.0.1:${PORT}" \
    --model bench --tokenizer "$MODEL" \
    --request-rate inf --ignore-eos --seed 0 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    --save-result --save-detailed \
    --result-filename "results/${CONFIG}_${tag}.json" \
    "$@" >> "$BENCH_LOG" 2>&1 || echo "ERROR: bench failed: $tag" | tee -a "$BENCH_LOG"
}

kill_server

echo "=== $(date -Is) launching config=$CONFIG" | tee -a "$BENCH_LOG"
echo "    ${VLLM_SERVE_CMD[*]} --served-model-name bench --port $PORT" | tee -a "$BENCH_LOG"

"${VLLM_SERVE_CMD[@]}" --served-model-name bench --port "$PORT" > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

healthy=0
for i in $(seq 1 480); do
  if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null 2>&1; then healthy=1; break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "ERROR: server died during startup, last 60 log lines:" | tee -a "$BENCH_LOG"
    tail -60 "$SERVER_LOG" | tee -a "$BENCH_LOG"
    exit 1
  fi
  sleep 5
done
if [ "$healthy" != 1 ]; then
  echo "ERROR: health check timeout after 40min" | tee -a "$BENCH_LOG"
  kill_server
  exit 1
fi
echo "=== server healthy after ~$((i * 5))s" | tee -a "$BENCH_LOG"

# warmup
run_bench warmup --dataset-name random --random-input-len 1024 --random-output-len 32 \
  --num-prompts 8 --max-concurrency 4
rm -f "results/${CONFIG}_warmup.json"

# long-prompt sweep matrix
for SIZE in 8000 64000; do
  case $SIZE in
    8000)  CONCS="1 2 4 8 16" ;;
    *)     CONCS="1 2 4 8" ;;
  esac
  for C in $CONCS; do
    NP=$(( C * 2 > 4 ? C * 2 : 4 ))
    NP=$(( NP > 8 ? 8 : NP ))
    run_bench "s$((SIZE / 1000))k_c${C}" --dataset-name random \
      --random-input-len "$SIZE" --random-output-len 256 \
      --num-prompts "$NP" --max-concurrency "$C"
  done
done

# sharegpt: realistic text, speed + spec-decode acceptance only (not a quality test)
run_bench sharegpt --dataset-name sharegpt \
  --dataset-path data/ShareGPT_V3_unfiltered_cleaned_split.json \
  --num-prompts 128 --max-concurrency 16

# spec-decode metrics scrape
curl -s "http://127.0.0.1:${PORT}/metrics" > "results/${CONFIG}_metrics.prom" || true
grep -aE "Mean acceptance length|SpecDecoding" "$SERVER_LOG" | tail -20 > "results/${CONFIG}_acceptance.log" || true

kill_server
echo "=== $(date -Is) done: $CONFIG ===" | tee -a "$BENCH_LOG"
