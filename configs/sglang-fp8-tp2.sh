#!/usr/bin/env bash
# sglang-fp8-tp2 — SGLang engine baseline, no speculative decoding.
# Direct comparison against the vLLM fp8-tp2 config: same FP8 weights, TP=2,
# Triton attention, 128k context. SGLang-specific: Triton FP8 GEMM backend
# (avoids DeepGemm non-ue8m0 scale warning on Blackwell) and radix cache
# disabled to match vLLM's --no-enable-prefix-caching.
#
# Standalone:  ./configs/sglang-fp8-tp2.sh [extra sglang flags...]
# Benchmark:   ./bench.sh sglang-fp8-tp2
# Requires:    .venv-sglang (pip install sglang); bench client from .venv.

ENGINE=sglang
MODEL="RedHatAI/gemma-4-31B-it-FP8-block"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_SGLANG="$_ROOT/.venv-sglang/bin/python"
export PATH="$_ROOT/.venv-sglang/bin:$PATH"  # ninja for sglang JIT kernel compile

VLLM_SERVE_CMD=(
  "$_SGLANG" -m sglang.launch_server
  --model-path "$MODEL"
  --tp 2
  --attention-backend triton
  --fp8-gemm-backend triton
  --mem-fraction-static 0.90
  --context-length 131072
  --max-running-requests 64
  --cuda-graph-max-bs 64
  --chunked-prefill-size 16384
  --disable-radix-cache
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
