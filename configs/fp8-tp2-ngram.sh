#!/usr/bin/env bash
# fp8-tp2-ngram — fp8-tp2 + ngram speculative decoding (model-agnostic,
# no drafter weights; mines the prompt for repeated n-grams).
# Safety-net config if MTP ever breaks on a vLLM build.
#
# Standalone:  ./configs/fp8-tp2-ngram.sh [extra vllm serve flags...]
# Benchmark:   ./bench.sh fp8-tp2-ngram
# Requires:    vLLM >= 0.26 on PATH, ninja on PATH.

MODEL="RedHatAI/gemma-4-31B-it-FP8-block"

export NCCL_ALGO=Ring NCCL_PROTO=Simple
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

VLLM_SERVE_CMD=(
  vllm serve "$MODEL"
  --tensor-parallel-size 2
  --max-model-len 128000
  --gpu-memory-utilization 0.90
  --max-num-seqs 64
  --max-num-batched-tokens 16384
  --attention-backend TRITON_ATTN
  --kv-cache-dtype auto
  --no-enable-prefix-caching
  --disable-custom-all-reduce
  --speculative-config '{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5}'
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
