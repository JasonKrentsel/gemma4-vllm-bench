#!/usr/bin/env bash
# nvfp4-tp2-marlin — NVFP4 via the Marlin fallback (W4A16-style dequant of
# the FP4 weights, bf16 activations) for the cutlass-vs-marlin A/B on sm_120.
# net-snix/vllm-hybrid-nvfp4 reports Marlin wins decode-size batches (M<128)
# on sm_120 while CUTLASS W4A4 wins prefill ~2x — our spec-decode workload is
# decode-heavy, so this A/B matters. Same checkpoint and flags as nvfp4-tp2,
# only --linear-backend differs.
#
# Standalone:  ./configs/nvfp4-tp2-marlin.sh [extra vllm serve flags...]
# Benchmark:   QUICK=quick ./bench.sh nvfp4-tp2-marlin
# Requires:    vLLM 0.26.0, no patches.

MODEL="RedHatAI/gemma-4-31B-it-NVFP4"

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
  --language-model-only
  --linear-backend marlin
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
