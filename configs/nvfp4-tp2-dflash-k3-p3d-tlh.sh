#!/usr/bin/env bash
# nvfp4-tp2-dflash-k3-p3d-tlh — NVFP4 + DFlash k=3, TP2: the W4A16-champion
# recipe transplanted to RedHatAI/gemma-4-31B-it-NVFP4 (W4A4, all-linear).
# k=3 because DFlash acceptance vs quantized targets collapses after position
# 2-3 (W4A16 measured 0.47/0.16/0.03 then ~0); retune if NVFP4's dynamic-local
# activations accept better. Requires pr45450 + tlh patches (p3d/tlh), util
# 0.85 for patch headroom. Drafter backend pinned via speculative-config
# "attention_backend" (#50707). Cutlass NVFP4 forced (see nvfp4-tp2.sh).
# NOTE: if DFlash shows KV block-table crashes at high concurrency
# (upstream PR #43982 fixed it for MTP only), drop --max-num-seqs below 32.
#
# Standalone:  ./configs/nvfp4-tp2-dflash-k3-p3d-tlh.sh [extra vllm serve flags...]
# Benchmark:   QUICK=quick ./bench.sh nvfp4-tp2-dflash-k3-p3d-tlh
# Requires:    vLLM 0.26.0 + pr45450-v0260 + triton-tuned-large-head-env patches,
#              sm_120 FP4 cubins (verify supports_fp4(120)).

MODEL="RedHatAI/gemma-4-31B-it-NVFP4"

export NCCL_ALGO=Ring NCCL_PROTO=Simple
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export VLLM_TRITON_TUNED_LARGE_HEAD=1  # force sm_100 tuned prefill/verify launch config at head_dim 512 on sm_120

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
  --speculative-config '{"method":"dflash","model":"z-lab/gemma-4-31B-it-DFlash","num_speculative_tokens":3,"attention_backend":"TRITON_ATTN"}'
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
