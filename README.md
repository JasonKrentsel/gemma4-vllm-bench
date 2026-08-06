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

### fp8-tp2 — baseline (long matrix, committed)

| input | c | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s |
|---|---|---|---|---|---|---|---|---|---|
| 8k | 1 | 4 | 1117.0 | 18.5 | 18.5 | 54.0 | 7162 | 43.9 | 1371 |
| 8k | 2 | 4 | 1637.1 | 20.9 | 23.0 | 47.8 | 4887 | 73.2 | 2287 |
| 8k | 4 | 8 | 3238.7 | 23.2 | 31.5 | 43.1 | 2470 | 111.8 | 3492 |
| 8k | 8 | 16 | 5281.2 | 33.5 | 49.7 | 29.9 | 1515 | 148.0 | 4624 |
| 8k | 16 | 32 | 8339.6 | 59.0 | 87.5 | 16.9 | 959 | 173.9 | 5434 |
| 32k | 1 | 4 | 5861.7 | 21.6 | 21.7 | 46.3 | 5459 | 22.5 | 2814 |
| 32k | 2 | 4 | 8710.7 | 33.0 | 44.3 | 30.3 | 3674 | 29.8 | 3730 |
| 32k | 4 | 8 | 14551.9 | 56.2 | 90.1 | 17.8 | 2199 | 35.4 | 4427 |
| 32k | 8 | 16 | 20815.7 | 124.9 | 183.4 | 8.0 | 1537 | 38.8 | 4845 |
| 64k | 1 | 4 | 15883.1 | 23.5 | 23.7 | 42.6 | 4029 | 11.7 | 2927 |
| 64k | 2 | 4 | 23766.5 | 53.7 | 84.2 | 18.6 | 2693 | 13.7 | 3415 |
| 64k | 4 | 8 | 38105.8 | 122.2 | 208.7 | 8.2 | 1680 | 14.8 | 3690 |
| 64k | 8 | 16 | 41531.1 | 360.7 | 460.5 | 2.8 | 1541 | 15.3 | 3826 |
| sharegpt | 16 | 128 | 87.2 | 21.1 | 24.3 | 47.4 | 2806 | 601.0 | 639 |

(further configs pending — tables + charts added as sweeps complete)
