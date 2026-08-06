#!/usr/bin/env bash
# w4a16-tp1-tritonw4a16 — like w4a16-tp1 but forces the TritonW4A16 linear
# kernel instead of the default Marlin, for the marlin-vs-triton_w4a16
# backend A/B on sm_120. Mechanism: --linear-backend triton restricts the
# kernel candidates to the "triton" set in _LINEAR_BACKEND_KERNEL_MAP
# (vllm/model_executor/kernels/linear/__init__.py:216-267), whose W4A16
# member is TritonW4A16LinearKernel; if it cannot implement the layer vLLM
# errors out rather than silently falling back. The alternative lever is
# VLLM_DISABLED_KERNELS=MarlinLinearKernel (envs.VLLM_DISABLED_KERNELS is
# checked per-kernel at kernels/linear/__init__.py:486), but the flag is
# stricter and self-documenting. NOTE: --linear-backend triton also covers
# TritonInt8/TritonFp8Block kernels, but this checkpoint has only W4A16
# linears so the choice is unambiguous.
#
# Standalone:  ./configs/w4a16-tp1-tritonw4a16.sh [extra vllm serve flags...]
# Benchmark:   QUICK=quick ./bench.sh w4a16-tp1-tritonw4a16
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
  --linear-backend triton
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
