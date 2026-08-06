#!/usr/bin/env bash
# sglang-fp8-tp2-dflash-redhat — SGLang + DFlash with
# RedHatAI/gemma-4-31B-it-speculator.dflash. This drafter showed 0.0%
# acceptance under vLLM 0.26 (see EXPERIMENTS.md); SGLang's DFlash path is
# first-class, so this is the rematch.
#
# Standalone:  ./configs/sglang-fp8-tp2-dflash-redhat.sh [extra sglang flags...]
# Benchmark:   ./bench.sh sglang-fp8-tp2-dflash-redhat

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
  --speculative-algorithm DFLASH
  --speculative-draft-model-path RedHatAI/gemma-4-31B-it-speculator.dflash
  --speculative-dflash-block-size 16
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
