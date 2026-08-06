#!/usr/bin/env bash
# w4a16-tp2-dflash-k3-p3d-tlh — W4A16 champion-equivalent, TP2.
# Same DFlash k=8 spec-decode setup as w4a16-tp1-dflash-k8-p3d-tlh but sharded
# TP2 with --disable-custom-all-reduce and NCCL Ring/Simple (PCIe, no NVLink),
# matching the FP8 champion's TP2 recipe. Util 0.85 for patch headroom.
# Drafter attention backend pinned to TRITON_ATTN via the speculative-config
# "attention_backend" field (vllm/config/speculative.py:119) — autoselect
# picks FLASH_ATTN for non-causal draft attention on sm_120 and device-asserts
# (#50707).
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
