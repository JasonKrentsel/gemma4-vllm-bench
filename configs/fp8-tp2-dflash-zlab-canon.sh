#!/usr/bin/env bash
# fp8-tp2-dflash-zlab-canon — canonical z-lab DFlash launch, fixing two
# deviations in our earlier runs:
#   1. num_speculative_tokens 16 -> 15 (block_size 16 minus 1, per model card
#      and DFlash paper convention)
#   2. draft attention_backend "flash_attn" — the drafter has uniform
#      head_dim 128, so it can leave TRITON_ATTN (flash_attn rejected on sm_120: mm_prefix needs FA4 -> trying FLASHINFER) (our head_dim-512 problem is
#      target-only). This is the z-lab model card's prescribed config and
#      should cut drafting overhead, especially at long context.
# Reference points (story, QUICK cells): k16 73.0 / k8 77.0 tok/s at 7.5k c1;
# baseline 54.2; 64k c1 baseline 42.6 vs k16 29.9 / k8 30.5.
#
# Standalone:  ./configs/fp8-tp2-dflash-zlab-canon.sh [extra vllm serve flags...]
# Benchmark:   QUICK=quick ./bench.sh fp8-tp2-dflash-zlab-canon

MODEL="RedHatAI/gemma-4-31B-it-FP8-block"

export NCCL_ALGO=Ring NCCL_PROTO=Simple
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"

VLLM_SERVE_CMD=(
  vllm serve "$MODEL"
  --tensor-parallel-size 2
  --max-model-len 128000
  --gpu-memory-utilization 0.90
  --max-num-seqs 64
  --max-num-batched-tokens 16384
  --attention-backend TRITON_ATTN
  --kv-cache-dtype auto
  --no-enable-prefix-caching
  --disable-custom-all-reduce
  --speculative-config '{"method":"dflash","model":"z-lab/gemma-4-31B-it-DFlash","num_speculative_tokens":15,"attention_backend":"FLASHINFER"}'
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
