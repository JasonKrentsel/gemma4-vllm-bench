#!/usr/bin/env bash
# w4a16-tp2-dflash-k3-p3d-tlh — W4A16 DFlash with k=3, TP2.
# k=8's acceptance vs the W4A16 target collapses after position 2
# (per-position 0.47/0.16/0.03, then ~0 — the z-lab drafter was bf16-trained),
# so k=3 keeps ~97% of accepted tokens while cutting verify width ~60%.
# Otherwise identical to w4a16-tp2-dflash-k8-p3d-tlh: NCCL Ring/Simple (PCIe,
# no NVLink), util 0.85, drafter backend pinned to TRITON_ATTN (#50707).
# NEVER set VLLM_MARLIN_INPUT_DTYPE=fp8 (#49546).
#
# Standalone:  ./configs/w4a16-tp2-dflash-k3-p3d-tlh.sh [extra vllm serve flags...]
# Benchmark:   QUICK=quick ./bench.sh w4a16-tp2-dflash-k3-p3d-tlh
# Requires:    vLLM 0.26.0 with patches/pr45450-v0260.diff and
#              patches/triton-tuned-large-head-env.diff applied to .venv.

MODEL="google/gemma-4-31B-it-qat-w4a16-ct"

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
  --speculative-config '{"method":"dflash","model":"z-lab/gemma-4-31B-it-DFlash","num_speculative_tokens":3,"attention_backend":"TRITON_ATTN"}'
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
