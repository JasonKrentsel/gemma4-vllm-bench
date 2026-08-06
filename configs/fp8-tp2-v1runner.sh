#!/usr/bin/env bash
# fp8-tp2-v1runner — fp8-tp2 baseline with VLLM_USE_V2_MODEL_RUNNER=0.
# Hypothesis (vllm#49878): 0.26's V2 model runner inflates Gemma-4 KV ~40-55%
# vs 0.25.1 via kernel block re-blocking; forcing the V1 runner may restore
# the old sizing. Reference: V2 runner baseline logged "GPU KV cache size:
# 481,504 tokens" — compare the startup log after this change, then the 64k
# cells (c=4 collapse especially).
#
# Standalone:  ./configs/fp8-tp2-v1runner.sh [extra vllm serve flags...]
# Benchmark:   QUICK=quick ./bench.sh fp8-tp2-v1runner

MODEL="RedHatAI/gemma-4-31B-it-FP8-block"

export NCCL_ALGO=Ring NCCL_PROTO=Simple
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export VLLM_USE_V2_MODEL_RUNNER=0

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
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
