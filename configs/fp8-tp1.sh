#!/usr/bin/env bash
# fp8-tp1 — RedHatAI/gemma-4-31B-it-FP8-block on a single RTX PRO 6000 (TP=1).
# The FP8 model fits on one 96 GB card; no PCIe all-reduce overhead.
# Triton attention: required for Gemma 4's heterogeneous head dims on sm_120.
#
# Standalone:  ./configs/fp8-tp1.sh [extra vllm serve flags...]
#              (uses GPU 0; prefix with CUDA_VISIBLE_DEVICES=1 to pick the other card)
# Benchmark:   ./bench.sh fp8-tp1
# Requires:    vLLM >= 0.26 on PATH, ninja on PATH.

MODEL="RedHatAI/gemma-4-31B-it-FP8-block"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

VLLM_SERVE_CMD=(
  vllm serve "$MODEL"
  --tensor-parallel-size 1
  --max-model-len 128000
  --gpu-memory-utilization 0.90
  --max-num-seqs 64
  --max-num-batched-tokens 16384
  --attention-backend TRITON_ATTN
  --kv-cache-dtype auto
  --no-enable-prefix-caching
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
