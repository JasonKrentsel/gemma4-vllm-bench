#!/usr/bin/env bash
# w4a16-tp1-dflash-k8-p3d-tlh — W4A16 champion-equivalent, TP1.
# DFlash spec decode with the z-lab drafter (separate bf16 checkpoint —
# acceptance vs a W4A16 target will shift vs the FP8 study) at k=8, on
# PR#45450-patched vLLM (patches/pr45450-v0260.diff: spec-verify steps
# admitted to Triton 3D split-KV + window-relative segmentation).
# Util 0.85 for patch headroom, same as the FP8 champion.
# VLLM_TRITON_TUNED_LARGE_HEAD=1 requires patches/triton-tuned-large-head-env.diff.
# The drafter attention backend is pinned explicitly via the speculative-config
# "attention_backend" field (vllm/config/speculative.py:119, consumed at
# vllm/v1/spec_decode/llm_base_proposer.py:1299): on sm_120 autoselect picks
# FLASH_ATTN for the drafter's non-causal draft attention and device-asserts
# (#50707). TRITON_ATTN declares supports_non_causal()=True
# (vllm/v1/attention/backends/triton_attn.py:302) and works.
# NEVER set VLLM_MARLIN_INPUT_DTYPE=fp8 (#49546).
#
# Standalone:  ./configs/w4a16-tp1-dflash-k8-p3d-tlh.sh [extra vllm serve flags...]
# Benchmark:   QUICK=quick ./bench.sh w4a16-tp1-dflash-k8-p3d-tlh
# Requires:    vLLM 0.26.0 with patches/pr45450-v0260.diff and
#              patches/triton-tuned-large-head-env.diff applied to .venv.

MODEL="google/gemma-4-31B-it-qat-w4a16-ct"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export VLLM_TRITON_TUNED_LARGE_HEAD=1  # force sm_100 tuned prefill/verify launch config at head_dim 512 on sm_120

VLLM_SERVE_CMD=(
  vllm serve "$MODEL"
  --tensor-parallel-size 1
  --max-model-len 128000
  --gpu-memory-utilization 0.85
  --max-num-seqs 64
  --max-num-batched-tokens 8192
  --attention-backend TRITON_ATTN
  --kv-cache-dtype auto
  --no-enable-prefix-caching
  --speculative-config '{"method":"dflash","model":"z-lab/gemma-4-31B-it-DFlash","num_speculative_tokens":8,"attention_backend":"TRITON_ATTN"}'
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
