# Gemma 4 31B FP8 on 2× RTX PRO 6000 Blackwell — vLLM speed benchmark

Speed-only benchmark of `RedHatAI/gemma-4-31B-it-FP8-block` (per-block FP8, ~32 GB)
under vLLM 0.26.0 on 2× NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB each,
PCIe Gen5, no NVLink), driver 580.159.04, CUDA 13.0.

## Method

- Configs are standalone executable scripts: `./configs/<name>.sh` sets the
  environment and launches `vllm serve` directly; extra flags pass through
  (e.g. `./configs/fp8-tp2.sh --port 8080`). `bench.sh <name>` sources the
  same file and appends only bench-specific flags (`--served-model-name bench
  --port 8000`), so the benchmark always measures exactly what the script runs.
- Shared serving flags: `--max-model-len 128000 --gpu-memory-utilization 0.90
  --max-num-seqs 64 --max-num-batched-tokens 16384 --attention-backend
  TRITON_ATTN --kv-cache-dtype auto --no-enable-prefix-caching` (request
  logging is opt-in in vLLM 0.26, left off); TP=2 adds
  `--disable-custom-all-reduce` with `NCCL_ALGO=Ring NCCL_PROTO=Simple`.
- Workloads (`vllm bench serve --ignore-eos`, 256 output tokens):
  - **short** (legacy): random 1024-token inputs, concurrency 1/2/4/8/16,
    `num_prompts = 8 × concurrency`.
  - **long**: random fixed-size inputs, matrix below, `num_prompts = max(2 ×
    concurrency, 4)`. Cells marked — would exceed KV cache (global-attention
    layers ≈ 320 KB/token) and are not measured.

| input tokens | c=1 | c=2 | c=4 | c=8 | c=16 |
|---|---|---|---|---|---|
| 8k | ✓ | ✓ | ✓ | ✓ | ✓ |
| 32k | ✓ | ✓ | ✓ | ✓ | — |
| 64k | ✓ | ✓ | ✓ | ✓ | — |

- Plus one ShareGPT run per config (128 prompts, c=16) for real-text
  spec-decode acceptance.
- Metrics: per-request prefill tok/s = mean input len / median TTFT; per-request
  decode tok/s = 1000 / median TPOT; aggregate output tok/s from the bench tool;
  spec-decode mean acceptance length from server logs. Charts in `charts/`
  (regenerate with `.venv/bin/python chart.py`).


## Decision rule (commit gate)

Primary metric: single-request (c=1) decode tok/s. Secondary: aggregate output
tok/s at c=16. A new config is committed only if it does not regress the primary
metric by >2% AND improves at least one of the two by >2% vs the current best
committed config. Otherwise the change is reverted. The gate is tracked per
workload (short vs long are not compared against each other); when the
workload definition changes, all configs are re-baselined. All attempts are
logged in `EXPERIMENTS.md`.

## Results

### fp8-tp2 (baseline, committed)

| concurrency | n | TTFT p50 ms | TPOT p50 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s |
|---|---|---|---|---|---|---|
| 1 | 8 | 135.4 | 17.0 | 59.0 | 7563 | 57.4 |
| 2 | 16 | 247.5 | 17.3 | 57.7 | 4138 | 109.5 |
| 4 | 32 | 478.3 | 18.1 | 55.2 | 2141 | 200.9 |
| 8 | 64 | 921.0 | 19.9 | 50.2 | 1112 | 341.4 |
| 16 | 128 | 1806.2 | 23.3 | 42.8 | 567 | 527.5 |
| sharegpt (c=16) | 128 | 87.8 | 21.3 | 47.1 | 2786 | 557.8 |

### fp8-tp2-mtp (committed — current best)

MTP speculative decoding (`google/gemma-4-31B-it-assistant`, num_speculative_tokens=2).
Mean acceptance length 1.94–2.55 across windows (max possible 3.0 with k=2).

| concurrency | n | TTFT p50 ms | TPOT p50 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s |
|---|---|---|---|---|---|---|
| 1 | 8 | 142.8 | 10.1 | 99.1 | 7171 | 84.0 |
| 2 | 16 | 181.2 | 10.1 | 99.5 | 5651 | 164.0 |
| 4 | 32 | 181.9 | 11.1 | 90.3 | 5629 | 282.8 |
| 8 | 64 | 186.2 | 12.4 | 80.7 | 5500 | 522.6 |
| 16 | 128 | 195.4 | 16.9 | 59.2 | 5240 | 744.4 |
| sharegpt (c=16) | 128 | 106.8 | 10.6 | 94.6 | 2290 | 1049.0 |

vs baseline: +68% single-request decode, +41% aggregate output at c=16.
