# Gemma 4 31B FP8 on 2× RTX PRO 6000 Blackwell — vLLM speed benchmark

Speed-only benchmark of `RedHatAI/gemma-4-31B-it-FP8-block` (per-block FP8, ~32 GB)
under vLLM 0.26.0 on 2× NVIDIA RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB each,
PCIe Gen5, no NVLink), driver 580.159.04, CUDA 13.0.

## Method

- Server: `vllm serve` with `--max-model-len 32768 --gpu-memory-utilization 0.90
  --max-num-seqs 64 --max-num-batched-tokens 16384 --attention-backend TRITON_ATTN
  --kv-cache-dtype auto --no-enable-prefix-caching (request logging is opt-in in 0.26, left off)`; TP=2 configs add
  `--disable-custom-all-reduce` with `NCCL_ALGO=Ring NCCL_PROTO=Simple`.
  Exact per-config flags in `configs/<name>.sh`.
- Load: `vllm bench serve`, random dataset, 1024 input / 256 output tokens,
  `--ignore-eos`, concurrency sweep 1/2/4/8/16 (`num_prompts = 8 × concurrency`),
  plus one ShareGPT run (128 prompts, c=16) per config for realistic-text
  spec-decode acceptance. See `bench.sh`.
- Metrics: per-request prefill tok/s = 1024 / median TTFT; per-request decode
  tok/s = 1000 / median TPOT; aggregate output tok/s from the bench tool;
  spec-decode mean acceptance length from server logs.

## Decision rule (commit gate)

Primary metric: single-request (c=1) decode tok/s. Secondary: aggregate output
tok/s at c=16. A new config is committed only if it does not regress the primary
metric by >2% AND improves at least one of the two by >2% vs the current best
committed config. Otherwise the change is reverted. All attempts are logged in
`EXPERIMENTS.md`.

## Results

(pending — filled in as benchmarks complete)
