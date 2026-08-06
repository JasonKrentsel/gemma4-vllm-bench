#!/usr/bin/env bash
# fp8-tp1-mtp — fp8-tp1 + MTP speculative decoding (official
# google/gemma-4-31B-it-assistant drafter, num_speculative_tokens=2).
#
# Standalone:  ./configs/fp8-tp1-mtp.sh [extra vllm serve flags...]
# Benchmark:   ./bench.sh fp8-tp1-mtp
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
  --speculative-config '{"method":"mtp","model":"google/gemma-4-31B-it-assistant","num_speculative_tokens":2}'
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
