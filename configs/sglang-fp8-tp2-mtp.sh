#!/usr/bin/env bash
# sglang-fp8-tp2-mtp — SGLang + MTP speculative decoding via the official
# google/gemma-4-31B-it-assistant drafter (NEXTN algorithm, cookbook values:
# steps 5 / draft tokens 6 / topk 1). Compare against vLLM fp8-tp2-mtp
# (99.0 tok/s story 8k c1). mem-fraction 0.85 per the SGLang Gemma 4 cookbook.
# Watch: sglang#32666 (Frozen-KV MTP corruption at concurrency >= 2) and
# sglang#24361 (sm_120 spec-decode IMA) — verify acceptance in the log.
#
# Standalone:  ./configs/sglang-fp8-tp2-mtp.sh [extra sglang flags...]
# Benchmark:   ./bench.sh sglang-fp8-tp2-mtp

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
  --speculative-algorithm NEXTN
  --speculative-draft-model-path google/gemma-4-31B-it-assistant
  --speculative-num-steps 5
  --speculative-num-draft-tokens 6
  --speculative-eagle-topk 1
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
