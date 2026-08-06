#!/usr/bin/env bash
# fp8-tp2-dflash-zlab-k8-p3d-tlh-mbt8k-far — dflash-zlab-k8 on PR#45450-patched vLLM
# (patches/pr45450-v0260.diff: spec-verify steps admitted to Triton 3D
# split-KV + window-relative segmentation).
# Same flags as fp8-tp2-dflash-zlab-k8 but util 0.85 for patch headroom (0.94 OOMed
# at startup) plus PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True —
# the patched build OOMed at 64k cells on 0.90 with 91 GiB allocated and
# fragmentation warnings; expandable segments is the prescribed mitigation.
# Reference (patched, pre-OOM): 102.0 tok/s 8k c1 (+32% vs unpatched k8).
# Unpatched k8 refs: 77.0 / 30.5 / 47.0 / 6.6 (7.5k c1, 64k c1, 7.5k c4, 64k c4).
#
# Standalone:  ./configs/fp8-tp2-dflash-zlab-k8-p3d-tlh-mbt8k-far.sh [extra vllm serve flags...]
# Benchmark:   QUICK=quick ./bench.sh fp8-tp2-dflash-zlab-k8-p3d-tlh-mbt8k-far
# Requires:    vLLM 0.26.0 with patches/pr45450-v0260.diff applied to .venv.

MODEL="RedHatAI/gemma-4-31B-it-FP8-block"

export NCCL_ALGO=Ring NCCL_PROTO=Simple
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export VLLM_TRITON_TUNED_LARGE_HEAD=1  # queue item 12: force sm_100 tuned prefill/verify launch config at head_dim 512 on sm_120
# (expandable_segments made it worse — CUDA-graph pools conflict; dropped)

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
  --compilation-config '{"pass_config":{"fuse_allreduce_rms":true}}'  # queue 9: fuse per-layer TP all-reduce w/ RMSNorm
  --speculative-config '{"method":"dflash","model":"z-lab/gemma-4-31B-it-DFlash","num_speculative_tokens":8}'
)

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  exec "${VLLM_SERVE_CMD[@]}" "$@"
fi
