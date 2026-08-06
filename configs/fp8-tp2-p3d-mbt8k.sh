#!/usr/bin/env bash
# fp8-tp2-p3d-mbt8k — plain fp8-tp2 baseline on PR#45450-patched vLLM (no spec
# decode). The story baseline (54.2/48.5/43.4, 42.6/18.6/6.8) was measured
# PRE-patch; the patch also adds window-relative 3D segmentation for
# sliding-window layers in PLAIN decode, so we need a like-for-like patched
# baseline before judging any further spec-decode configs. util 0.85 to
# match k8-p3d (patched builds OOM at 0.90).
#
# Standalone:  ./configs/fp8-tp2-p3d-mbt8k.sh [extra vllm serve flags...]
# Benchmark:   QUICK=quick ./bench.sh fp8-tp2-p3d-mbt8k
# Requires:    vLLM 0.26.0 with patches/pr45450-v0260.diff applied to .venv.

MODEL="RedHatAI/gemma-4-31B-it-FP8-block"

export NCCL_ALGO=Ring NCCL_PROTO=Simple
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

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
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
