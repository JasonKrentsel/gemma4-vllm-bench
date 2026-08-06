#!/usr/bin/env bash
# fp8-tp2 — RedHatAI/gemma-4-31B-it-FP8-block on 2× RTX PRO 6000 Blackwell (TP=2).
#
# Triton attention: required for Gemma 4's heterogeneous head dims (256 sliding /
# 512 global) on sm_120. Custom all-reduce off + NCCL ring: PCIe Gen5, no NVLink.
#
# Standalone:  ./configs/fp8-tp2.sh [extra vllm serve flags...]
# Benchmark:   ./bench.sh fp8-tp2   (sources this file, adds --served-model-name bench)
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
)

# Executed directly -> launch the server. Sourced (by bench.sh) -> only define the above.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
