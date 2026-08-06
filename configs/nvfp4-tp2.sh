#!/usr/bin/env bash
# nvfp4-tp2 — NVFP4 baseline, TP2, forced CUTLASS sm_120-native W4A4 path.
# RedHatAI/gemma-4-31B-it-NVFP4: compressed-tensors nvfp4-pack-quantized,
# W4A4 (weights AND activations FP4 E2M1, group 16, dynamic-local act scales),
# ALL LM linears quantized (incl. attention), vision tower/lm_head BF16,
# ~23 GB. --linear-backend cutlass restricts candidates to the cutlass set
# (_LINEAR_BACKEND_KERNEL_MAP, kernels/linear/__init__.py:216) whose NVFP4
# member is CutlassNvFp4LinearKernel — gated by cutlass_scaled_mm_supports_fp4(120),
# which requires the pip build to have compiled the sm_120 FP4 cubins
# (ENABLE_NVFP4_SM120; arch-string bug vllm#41738 may have skipped them —
# the config ERRORS LOUDLY in that case instead of silently falling back to
# Marlin; check for "Using CutlassNvFp4LinearKernel" in the server log).
# --language-model-only skips the BF16 vision tower (text-only bench).
# --disable-custom-all-reduce: custom AR unsupported on cc 12.0 (theogravity
# dual-RTX-PRO-6000 NVFP4 repo, same GPUs).
#
# Standalone:  ./configs/nvfp4-tp2.sh [extra vllm serve flags...]
# Benchmark:   QUICK=quick ./bench.sh nvfp4-tp2
# Requires:    vLLM 0.26.0 with sm_120 FP4 cubins (verify supports_fp4(120)).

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
  --linear-backend cutlass
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
