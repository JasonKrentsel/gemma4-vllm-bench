#!/usr/bin/env bash
# nvfp4-tp2-mtp — NVFP4 + Google MTP drafter head-to-head vs DFlash.
# google/gemma-4-31B-it-assistant is Google's own MTP drafter for this model;
# the dual-RTX-PRO-6000 NVFP4 deployment repo (theogravity, same GPU pair)
# measured 96.5% acceptance / ~4.86 mean accept length with it on the nvidia
# NVFP4 checkpoint — vs our DFlash ~1.6-1.9 mean acceptance vs the W4A16
# target. method MUST be "mtp" (vLLM docs: gemma-4 assistant checkpoints are
# not draft_model-compatible); num_speculative_tokens=4 per that recipe.
# Requires vLLM >= PR#41745 (gemma4 MTP batched verification — in 0.26.0).
# pr45450 patch active (spec-verify 3D split-KV), util 0.85, tlh on.
# Watch: vllm#44087 class bugs (drafter inheriting target quant config) —
# the MTP drafter is a separate BF16 checkpoint with its own config.json.
#
# Standalone:  ./configs/nvfp4-tp2-mtp.sh [extra vllm serve flags...]
# Benchmark:   QUICK=quick ./bench.sh nvfp4-tp2-mtp
# Requires:    vLLM 0.26.0 + pr45450-v0260 + triton-tuned-large-head-env patches,
#              sm_120 FP4 cubins (verify supports_fp4(120)).

MODEL="RedHatAI/gemma-4-31B-it-NVFP4"

export NCCL_ALGO=Ring NCCL_PROTO=Simple
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export VLLM_TRITON_TUNED_LARGE_HEAD=1

VLLM_SERVE_CMD=(
  vllm serve "$MODEL"
  --tensor-parallel-size 2
  --max-model-len 128000
  --gpu-memory-utilization 0.85
  --max-num-seqs 64
  --max-num-batched-tokens 8192
  --attention-backend TRITON_ATTN
  --kv-cache-dtype auto
  --no-enable-prefix-caching
  --disable-custom-all-reduce
  --language-model-only
  --linear-backend cutlass
  --speculative-config '{"method":"mtp","model":"google/gemma-4-31B-it-assistant","num_speculative_tokens":4,"attention_backend":"TRITON_ATTN"}'
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
