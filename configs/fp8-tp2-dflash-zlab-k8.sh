#!/usr/bin/env bash
# fp8-tp2-dflash-zlab-k8 — fp8-tp2-dflash-zlab with num_speculative_tokens
# cut 16 -> 8. Rationale: story-workload acceptance was ~2.1-2.4 tokens with
# ~zero acceptance past draft position 8, so k=16 paid full draft cost for
# half the harvest; k=8 should keep most of the +35% 8k gain while shrinking
# the -30% 64k penalty. Run on the QUICK matrix (c=1,4 x 7.5k,64k):
#   QUICK=quick ./run_queue.sh fp8-tp2-dflash-zlab-k8
#
# Standalone:  ./configs/fp8-tp2-dflash-zlab-k8.sh [extra vllm serve flags...]
# Benchmark:   QUICK=quick ./bench.sh fp8-tp2-dflash-zlab-k8
# NOTE: gpu-mem-util 0.90->0.94 after PR#45450 patch OOMed at 0.90 (3D-verify
# segment buffers); unpatched numbers were not KV-pool-sensitive at these cells.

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
  --speculative-config '{"method":"dflash","model":"z-lab/gemma-4-31B-it-DFlash","num_speculative_tokens":8}'
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
