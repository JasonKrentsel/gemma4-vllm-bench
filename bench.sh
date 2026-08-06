#!/usr/bin/env bash
# Usage: ./bench.sh <config-name> [story|random]   (default: story)
# Sources configs/<name>.sh (env + VLLM_SERVE_CMD), launches the server with
# bench-only flags appended, then runs the sweep matrix:
#
#   input  8000 tokens: concurrency 1 2 4 8 16
#   input 64000 tokens: concurrency 1 2 4 8   (64k x 16 does not fit KV)
#
# story  = custom JSONL (data/story_{8k,64k}k.jsonl, real prose + task suffix,
#          ~7.5k/~63.7k tokens), num_prompts = min(max(2 x c, 4), 8), 256 out.
# random = random-token dataset at exact 8k/64k, same matrix, plus a ShareGPT
#          run at the end. (32k was dropped from the matrix after the first
#          three configs to save time; their 32k tables remain on the README.)
# Finishes with one ShareGPT run (real-text spec-decode acceptance check),
# scrapes /metrics, and shuts the server down.
# QUICK=quick (env) shrinks the matrix to c=1,4 only for both input sizes.
set -uo pipefail

CONFIG=${1:?usage: bench.sh <config-name> [story|random]}
WORKLOAD=${2:-story}
QUICK=${QUICK:-}
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

PORT=8000
export PATH="$ROOT/.venv/bin:$PATH"  # workers subprocess out and need venv tools (ninja) on PATH
export HF_HOME=/workspace/.cache/huggingface
source "configs/${CONFIG}.sh"        # sets MODEL + VLLM_SERVE_CMD + config env (+ ENGINE=sglang for SGLang configs)

ENGINE="${ENGINE:-vllm}"
if [ "$ENGINE" = sglang ]; then
  BENCH_MODEL="$MODEL"               # sglang serves under the model path, no --served-model-name
else
  BENCH_MODEL=bench
fi

VLLM="$ROOT/.venv/bin/vllm"          # bench client always comes from the vllm venv (OpenAI-compatible)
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
  pkill -9 -f "vllm serve|VLLM::" 2>/dev/null
  pkill -9 -f "sglang\.launch_server|sglang::" 2>/dev/null
  sleep 5
}

kill_server() {
  [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2>/dev/null
  pkill -f "vllm serve" 2>/dev/null
  pkill -f "sglang\.launch_server|sglang::" 2>/dev/null
  wait_gpus_free
}

run_bench() {  # run_bench <tag> <extra bench args...>
  local tag=$1; shift
  echo "=== bench $tag ===" | tee -a "$BENCH_LOG"
  "$VLLM" bench serve --backend openai --base-url "http://127.0.0.1:${PORT}" \
    --model "$BENCH_MODEL" --tokenizer "$MODEL" \
    --request-rate inf --ignore-eos --seed 0 \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
    --save-result --save-detailed \
    --result-filename "results/${CONFIG}_${tag}.json" \
    "$@" >> "$BENCH_LOG" 2>&1 || echo "ERROR: bench failed: $tag" | tee -a "$BENCH_LOG"
}

kill_server

echo "=== $(date -Is) launching config=$CONFIG engine=$ENGINE" | tee -a "$BENCH_LOG"
if [ "$ENGINE" = sglang ]; then
  echo "    ${VLLM_SERVE_CMD[*]} --port $PORT" | tee -a "$BENCH_LOG"
  "${VLLM_SERVE_CMD[@]}" --port "$PORT" > "$SERVER_LOG" 2>&1 &
else
  echo "    ${VLLM_SERVE_CMD[*]} --served-model-name bench --port $PORT" | tee -a "$BENCH_LOG"
  "${VLLM_SERVE_CMD[@]}" --served-model-name bench --port "$PORT" > "$SERVER_LOG" 2>&1 &
fi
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

# sweep matrix
for SIZE in 8000 64000; do
  case $SIZE in
    8000)  CONCS="1 2 4 8 16" ;;
    *)     CONCS="1 2 4 8" ;;
  esac
  [ "$QUICK" = quick ] && CONCS="1 2 4"
  for C in $CONCS; do
    NP=$(( C * 2 > 4 ? C * 2 : 4 ))
    NP=$(( NP > 8 ? 8 : NP ))
    if [ "$WORKLOAD" = story ]; then
      run_bench "story$((SIZE / 1000))k_c${C}" --dataset-name custom \
        --dataset-path "data/story_$((SIZE / 1000))k.jsonl" --custom-output-len 256 \
        --num-prompts "$NP" --max-concurrency "$C"
    else
      run_bench "s$((SIZE / 1000))k_c${C}" --dataset-name random \
        --random-input-len "$SIZE" --random-output-len 256 \
        --num-prompts "$NP" --max-concurrency "$C"
    fi
  done
done

# sharegpt (random workload only): speed + spec-decode acceptance sanity check
if [ "$WORKLOAD" != story ]; then
  run_bench sharegpt --dataset-name sharegpt \
    --dataset-path data/ShareGPT_V3_unfiltered_cleaned_split.json \
    --num-prompts 128 --max-concurrency 16
fi

# spec-decode metrics scrape (workload-suffixed so runs don't clobber each other)
curl -s "http://127.0.0.1:${PORT}/metrics" > "results/${CONFIG}_${WORKLOAD}_metrics.prom" || true
grep -aiE "Mean acceptance length|SpecDecoding|accept[ _]len" "$SERVER_LOG" | tail -20 > "results/${CONFIG}_${WORKLOAD}_acceptance.log" || true

kill_server
echo "=== $(date -Is) done: $CONFIG ===" | tee -a "$BENCH_LOG"
