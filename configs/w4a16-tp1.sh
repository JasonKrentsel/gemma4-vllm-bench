#!/usr/bin/env bash
# w4a16-tp1 — google/gemma-4-31B-it-qat-w4a16-ct (compressed-tensors INT4
# W4A16 pack-quantized, group_size=32 symmetric, bf16 activations, ~17GB
# weights) on a single RTX PRO 6000. Weights now fit on one 96GB card, so
# TP1 avoids the PCIe all-reduce entirely — baseline for the TP1-vs-TP2 A/B.
# No spec decode, util 0.90 (no patches applied → no patch headroom needed).
# On sm_120 the W4A16 linear layers route to Marlin (Machete is Hopper-only,
# machete.py:35). NEVER set VLLM_MARLIN_INPUT_DTYPE=fp8 — silent corruption
# on sm12x (#49546); the marlin_utils.py:648 guard rejects it anyway.
#
# Standalone:  ./configs/w4a16-tp1.sh [extra vllm serve flags...]
# Benchmark:   QUICK=quick ./bench.sh w4a16-tp1
# Requires:    vLLM 0.26.0, no patches.

MODEL="google/gemma-4-31B-it-qat-w4a16-ct"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

VLLM_SERVE_CMD=(
  vllm serve "$MODEL"
  --tensor-parallel-size 1
  --max-model-len 128000
  --gpu-memory-utilization 0.90
  --max-num-seqs 64
  --max-num-batched-tokens 8192
  --attention-backend TRITON_ATTN
  --kv-cache-dtype auto
  --no-enable-prefix-caching
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
