#!/usr/bin/env bash
# sglang-fp8-tp2-eagle3 — SGLang + EAGLE-3 speculative decoding with
# RedHatAI/gemma-4-31B-it-speculator.eagle3. EAGLE-3 is SGLang's best-tuned
# spec path and cannot run on vLLM for Gemma 4 at all, so this config has no
# vLLM counterpart. steps 5 / draft 6 / topk 1 (topk > 1 is rejected by the
# Spec V2 overlap scheduler).
#
# Standalone:  ./configs/sglang-fp8-tp2-eagle3.sh [extra sglang flags...]
# Benchmark:   ./bench.sh sglang-fp8-tp2-eagle3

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
  --mem-fraction-static 0.85
  --context-length 131072
  --max-running-requests 64
  --cuda-graph-max-bs 64
  --chunked-prefill-size 16384
  --disable-radix-cache
  --speculative-algorithm EAGLE3
  --speculative-draft-model-path RedHatAI/gemma-4-31B-it-speculator.eagle3
  --speculative-num-steps 5
  --speculative-num-draft-tokens 6
  --speculative-eagle-topk 1
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
