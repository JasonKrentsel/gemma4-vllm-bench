#!/usr/bin/env bash
# w4a16-tp2 — google/gemma-4-31B-it-qat-w4a16-ct (INT4 W4A16, ~17GB weights)
# sharded TP2 across both RTX PRO 6000s. Same flags as w4a16-tp1 but TP2 with
# --disable-custom-all-reduce and NCCL Ring/Simple (PCIe, no NVLink — matches
# the FP8 study's TP2 recipe). TP2 splits the ~17GB weights but pays a PCIe
# all-reduce per layer per step; this config exists to test whether TP1's
# lack of communication beats TP2's halved per-GPU GEMM at W4A16 sizes.
# NEVER set VLLM_MARLIN_INPUT_DTYPE=fp8 (#49546, silent corruption on sm12x).
#
# Standalone:  ./configs/w4a16-tp2.sh [extra vllm serve flags...]
# Benchmark:   QUICK=quick ./bench.sh w4a16-tp2
# Requires:    vLLM 0.26.0, no patches.

MODEL="google/gemma-4-31B-it-qat-w4a16-ct"

export NCCL_ALGO=Ring NCCL_PROTO=Simple
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

VLLM_SERVE_CMD=(
  vllm serve "$MODEL"
  --tensor-parallel-size 2
  --max-model-len 128000
  --gpu-memory-utilization 0.90
  --max-num-seqs 64
  --max-num-batched-tokens 8192
  --attention-backend TRITON_ATTN
  --kv-cache-dtype auto
  --no-enable-prefix-caching
  --disable-custom-all-reduce
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
