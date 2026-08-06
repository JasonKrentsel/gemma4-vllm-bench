#!/usr/bin/env bash
# Usage: ./bench.sh <config-name>
# Flow: launch server -> health wait -> warmup -> concurrency sweep (1,2,4,8,16)
#       -> sharegpt run -> metrics scrape -> shutdown.
set -uo pipefail

CONFIG=${1:?usage: bench.sh <config-name>}
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
source "configs/${CONFIG}.sh"

PORT=8000
export PATH="$ROOT/.venv/bin:$PATH"  # workers subprocess out and need venv tools (ninja) on PATH
VLLM="$ROOT/.venv/bin/vllm"
export HF_HOME=/workspace/.cache/huggingface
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

kill_server

ARGS=(
  "$MODEL"
  --tensor-parallel-size "$TP"
  --max-model-len 32768
  --gpu-memory-utilization 0.90
  --max-num-seqs 64
  --max-num-batched-tokens 16384
  --attention-backend TRITON_ATTN
  --kv-cache-dtype auto
  --no-enable-prefix-caching
  --served-model-name bench
  --port "$PORT"
)
[ "$TP" -gt 1 ] && ARGS+=(--disable-custom-all-reduce)
[ -n "${SPEC_CONFIG:-}" ] && ARGS+=(--speculative-config "$SPEC_CONFIG")

echo "=== $(date -Is) launching config=$CONFIG tp=$TP env='${EXTRA_ENV:-}'" | tee -a "$BENCH_LOG"
echo "    vllm serve ${ARGS[*]}" | tee -a "$BENCH_LOG"

# shellcheck disable=SC2086
env ${EXTRA_ENV:-} "$VLLM" serve "${ARGS[@]}" > "$SERVER_LOG" 2>&1 &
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
echo "=== warmup ===" >> "$BENCH_LOG"
"$VLLM" bench serve --backend openai --base-url "http://127.0.0.1:${PORT}" \
  --model bench --tokenizer "$MODEL" --dataset-name random --random-input-len 128 --random-output-len 32 \
  --num-prompts 16 --request-rate inf --max-concurrency 8 --ignore-eos --seed 0 \
  >> "$BENCH_LOG" 2>&1

# concurrency sweep
for C in 1 2 4 8 16; do
  echo "=== sweep c=$C ===" | tee -a "$BENCH_LOG"
  "$VLLM" bench serve --backend openai --base-url "http://127.0.0.1:${PORT}" \
    --model bench --tokenizer "$MODEL" --dataset-name random \
    --random-input-len 1024 --random-output-len 256 \
    --num-prompts $((C * 8)) --request-rate inf --max-concurrency "$C" \
    --ignore-eos --seed 0 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    --save-result --save-detailed \
    --result-filename "results/${CONFIG}_c${C}.json" \
    >> "$BENCH_LOG" 2>&1 || echo "ERROR: bench failed at c=$C" | tee -a "$BENCH_LOG"
done

# sharegpt run: realistic text, speed + spec-decode acceptance only (not a quality test)
echo "=== sharegpt ===" | tee -a "$BENCH_LOG"
"$VLLM" bench serve --backend openai --base-url "http://127.0.0.1:${PORT}" \
  --model bench --tokenizer "$MODEL" --dataset-name sharegpt \
  --dataset-path data/ShareGPT_V3_unfiltered_cleaned_split.json \
  --num-prompts 128 --request-rate inf --max-concurrency 16 \
  --ignore-eos --seed 0 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
  --save-result --save-detailed \
  --result-filename "results/${CONFIG}_sharegpt.json" \
  >> "$BENCH_LOG" 2>&1 || echo "ERROR: sharegpt bench failed" | tee -a "$BENCH_LOG"

# spec-decode metrics scrape
curl -s "http://127.0.0.1:${PORT}/metrics" > "results/${CONFIG}_metrics.prom" || true
grep -aE "Mean acceptance length|SpecDecoding" "$SERVER_LOG" | tail -20 > "results/${CONFIG}_acceptance.log" || true

kill_server
echo "=== $(date -Is) done: $CONFIG ===" | tee -a "$BENCH_LOG"
