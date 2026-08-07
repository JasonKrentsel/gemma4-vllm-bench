# Gemma 4 31B on 2× RTX PRO 6000 Blackwell — vLLM speed benchmark (FP8 / W4A16 / NVFP4)

Speed-only benchmark of serving Gemma 4 31B fast under vLLM 0.26.0 on 2× NVIDIA
RTX PRO 6000 Blackwell Server Edition (sm_120, 96 GB each, PCIe Gen5, no
NVLink), driver 580.159.04, CUDA 13.0. Three quantization formats were studied
sequentially, each as its own experiment series:

1. **FP8** — `RedHatAI/gemma-4-31B-it-FP8-block` (per-block FP8, ~32 GB)
2. **W4A16 QAT** — `google/gemma-4-31B-it-qat-w4a16-ct` (~17 GB)
3. **NVFP4 W4A4** — `RedHatAI/gemma-4-31B-it-NVFP4` (~23 GB)

## Contents

- [Executive summary](#executive-summary)
- [Method](#method)
- [Commit policy](#commit-policy)
- [Study 1 — FP8](#study-1--fp8-redhataigemma-4-31b-it-fp8-block)
  - [Story workload](#study-1--story-workload-real-prose--continue-the-story-task)
  - [SGLang engine cross-check](#study-1--sglang-engine-cross-check-story-workload-partial--queue-stopped-early)
  - [FP8 final recommendation](#study-1--final-recommendation-2026-08-06)
- [Study 2 — W4A16 QAT](#study-2--w4a16-qat-googlegemma-4-31b-it-qat-w4a16-ct)
- [Study 3 — NVFP4 W4A4](#study-3--nvfp4-w4a4-redhataigemma-4-31b-it-nvfp4)
- [Cross-study verdict](#cross-study-verdict)

## Executive summary

**Overall champion: NVFP4 + MTP drafter** (`configs/nvfp4-tp2-mtp.sh` — TP=2,
CUTLASS W4A4, `google/gemma-4-31B-it-assistant` MTP drafter k=4, pr45450+tlh
patches). Fastest config ever measured in this project: **150.3 tok/s/req at
7.5k c1, 114.8 at 64k c1** (story workload), +46%/+47% over the FP8 champion.

Per-format champions (story workload, decode tok/s/req):

- **FP8**: `fp8-tp2-dflash-zlab-k8-p3d-tlh-mbt8k` — 103.3 at 8k c1, 78.3 at 64k c1.
- **W4A16**: `w4a16-tp2-dflash-k3-p3d-tlh` — 101.6 at 8k c1, 71.6 at 64k c1.
- **NVFP4**: `nvfp4-tp2-mtp` — 150.3 at 7.5k c1, 114.8 at 64k c1.

Key cross-study findings:

- **TP=2 beats TP=1 at every cell** (tested on FP8 and W4A16; NVFP4 was TP2-only) — decode of 31B is
  compute-bound enough that halving per-GPU work beats skipping the PCIe
  all-reduce, even at ~17 GB weights.
- **Kernel split on sm_120**: Marlin (W4A16-style dequant) wins low-concurrency
  decode; CUTLASS W4A4 wins prefill (~−30–40% TTFT) and the high-concurrency
  64k cells. Under spec decode (wider verify GEMMs + acceptance) CUTLASS
  dominates outright.
- **Drafter-teacher match matters more than drafter architecture**: MTP accept
  length 3.15 vs DFlash 1.95–2.26 vs DFlash against the W4A16 QAT target
  1.6–1.9. Google's own drafter matches its checkpoint family far better than
  the independently-trained z-lab DFlash.
- PR#41944 (k_eq_v: drop the redundant V projection on gemma-4 global layers)
  was applied in the W4A16 and NVFP4 builds — validated, structural, not
  separately A/B'd.

## Method

The harness is shared across all three studies; each study section notes where
it deviates (patches applied, `--gpu-memory-utilization 0.85` on patched
builds, QUICK matrix).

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
    concurrency, 4)` for the first three configs, capped at 8
    (`min(max(2 × c, 4), 8)`) from fp8-tp2-dflash onward. Cells marked — would
    exceed KV cache (global-attention layers ≈ 320 KB/token) and are not measured.

| input tokens | c=1 | c=2 | c=4 | c=8 | c=16 |
|---|---|---|---|---|---|
| 8k | ✓ | ✓ | ✓ | ✓ | ✓ |
| 32k | ✓ | ✓ | ✓ | ✓ | — |
| 64k | ✓ | ✓ | ✓ | ✓ | — |

(32k was measured only for the first three configs — fp8-tp2, fp8-tp2-mtp,
fp8-tp1 — and dropped afterwards to save time.)

- Plus one ShareGPT run per config (128 prompts, c=16) for real-text
  spec-decode acceptance.
- Metrics: per-request prefill tok/s = mean input len / median TTFT; per-request
  decode tok/s = 1000 / median TPOT; aggregate output tok/s from the bench tool;
  spec-decode mean acceptance length from server logs. Charts in `charts/`
  (regenerate with `.venv/bin/python chart.py`).


## Commit policy

Every experiment is committed and pushed with its full results table on this
README, whether or not it outperforms — no reverts. The **best** config per
workload is marked in the tables; the gate metrics (primary: c=1 decode tok/s
at 8k; secondary: aggregate output tok/s at 8k c=16) decide only which config
carries the "best" label, not what gets committed. All attempts are logged in
`EXPERIMENTS.md`.

## Study 1 — FP8 (`RedHatAI/gemma-4-31B-it-FP8-block`)

Target: per-block FP8, ~32 GB weights. Stock vLLM 0.26.0 to start;
`patches/pr45450-v0260.diff` (spec-verify 3D split-KV) and the Triton kernel
env patches join mid-study (called out per config). Random-token matrix first,
then the story workload, then an SGLang engine cross-check.

### fp8-tp2 — baseline (long matrix, committed)

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 8k | 4 | 1117.0 | 18.5 | 18.5 | 54.0 | 7162 | 43.9 | 1371 |
| 1 | 32k | 4 | 5861.7 | 21.6 | 21.7 | 46.3 | 5459 | 22.5 | 2814 |
| 1 | 64k | 4 | 15883.1 | 23.5 | 23.7 | 42.6 | 4029 | 11.7 | 2927 |
| 2 | 8k | 4 | 1637.1 | 20.9 | 23.0 | 47.8 | 4887 | 73.2 | 2287 |
| 2 | 32k | 4 | 8710.7 | 33.0 | 44.3 | 30.3 | 3674 | 29.8 | 3730 |
| 2 | 64k | 4 | 23766.5 | 53.7 | 84.2 | 18.6 | 2693 | 13.7 | 3415 |
| 4 | 8k | 8 | 3238.7 | 23.2 | 31.5 | 43.1 | 2470 | 111.8 | 3492 |
| 4 | 32k | 8 | 14551.9 | 56.2 | 90.1 | 17.8 | 2199 | 35.4 | 4427 |
| 4 | 64k | 8 | 38105.8 | 122.2 | 208.7 | 8.2 | 1680 | 14.8 | 3690 |
| 8 | 8k | 16 | 5281.2 | 33.5 | 49.7 | 29.9 | 1515 | 148.0 | 4624 |
| 8 | 32k | 16 | 20815.7 | 124.9 | 183.4 | 8.0 | 1537 | 38.8 | 4845 |
| 8 | 64k | 16 | 41531.1 | 360.7 | 460.5 | 2.8 | 1541 | 15.3 | 3826 |
| 16 | 8k | 32 | 8339.6 | 59.0 | 87.5 | 16.9 | 959 | 173.9 | 5434 |
| sharegpt | 16 | 128 | 87.2 | 21.1 | 24.3 | 47.4 | 2806 | 601.0 | 639 |

### fp8-tp2-mtp (committed — best for ≤8k context)

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs baseline decode |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8k | 4 | 1120.9 | 10.1 | 10.5 | 99.0 | 7137 | 69.0 | 2155 | +83% |
| 1 | 32k | 4 | 5965.0 | 17.7 | 19.0 | 56.5 | 5365 | 24.3 | 3035 | +22% |
| 1 | 64k | 4 | 16644.0 | 28.2 | 30.5 | 35.5 | 3845 | 10.7 | 2682 | −17% |
| 2 | 8k | 4 | 1140.4 | 14.5 | 14.9 | 69.2 | 7015 | 103.9 | 3248 | +45% |
| 2 | 32k | 4 | 6031.7 | 29.5 | 66.0 | 33.9 | 5305 | 30.5 | 3815 | +12% |
| 2 | 64k | 4 | 25228.9 | 61.2 | 91.8 | 16.3 | 2537 | 12.5 | 3127 | −12% |
| 4 | 8k | 8 | 2179.0 | 18.8 | 22.7 | 53.1 | 3671 | 144.1 | 4503 | +23% |
| 4 | 32k | 8 | 7816.7 | 66.0 | 159.3 | 15.2 | 4094 | 35.0 | 4373 | −15% |
| 4 | 64k | 8 | 25275.5 | 190.0 | 224.3 | 5.3 | 2532 | 13.7 | 3427 | −35% |
| 8 | 8k | 16 | 3231.1 | 31.5 | 47.8 | 31.7 | 2476 | 158.1 | 4939 | +6% |
| 8 | 32k | 16 | 13861.3 | 139.2 | 188.2 | 7.2 | 2309 | 38.4 | 4800 | −10% |
| 8 | 64k | 16 | 38938.3 | 373.5 | 592.4 | 2.7 | 1644 | 14.5 | 3634 | −4% |
| 16 | 8k | 32 | 3792.7 | 53.9 | 125.4 | 18.5 | 2109 | 188.4 | 5887 | +9% |
| sharegpt | 16 | 128 | 107.2 | 10.8 | 31.9 | 92.5 | 2282 | 1050.1 | 1116 | +95% |

Mean acceptance length 2.55 (k=2, max 3.0). MTP is a large win at ≤8k context
and on real text, but **regresses at ≥32k context with concurrency** — the
drafter pays full KV attention per drafted token, so speculation overhead
exceeds savings once context dominates step cost.

### fp8-tp1 (single GPU — loses to TP=2 at every cell)

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs baseline decode |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8k | 4 | 1345.3 | 27.2 | 27.2 | 36.8 | 5947 | 30.9 | 966 | −32% |
| 1 | 32k | 4 | 8541.9 | 30.0 | 30.1 | 33.3 | 3746 | 15.8 | 1976 | −28% |
| 1 | 64k | 4 | 25730.0 | 31.7 | 32.0 | 31.5 | 2487 | 7.6 | 1891 | −26% |
| 2 | 8k | 4 | 1977.0 | 30.1 | 32.6 | 33.2 | 4047 | 52.9 | 1654 | −31% |
| 2 | 32k | 4 | 12666.9 | 47.7 | 64.1 | 21.0 | 2526 | 20.6 | 2576 | −31% |
| 2 | 64k | 4 | 38456.0 | 84.4 | 134.9 | 11.8 | 1664 | 8.5 | 2131 | −37% |
| 4 | 8k | 8 | 3937.4 | 34.5 | 44.6 | 29.0 | 2032 | 80.3 | 2510 | −33% |
| 4 | 32k | 8 | 21094.7 | 84.7 | 134.0 | 11.8 | 1517 | 23.9 | 2994 | −34% |
| 4 | 64k | 8 | 51252.0 | 241.5 | 341.4 | 4.1 | 1249 | 9.1 | 2265 | −50% |
| 8 | 8k | 16 | 6441.0 | 49.6 | 69.5 | 20.2 | 1242 | 107.0 | 3343 | −32% |
| 8 | 32k | 16 | 25409.8 | 207.4 | 273.4 | 4.8 | 1259 | 26.1 | 3258 | −40% |
| 8 | 64k | 16 | 139017.1 | 341.4 | 343.3 | 2.9 | 460 | 9.1 | 2264 | +4% |
| 16 | 8k | 32 | 8523.8 | 86.3 | 116.9 | 11.6 | 939 | 130.8 | 4086 | −31% |
| sharegpt | 16 | 128 | 113.6 | 31.8 | 42.5 | 31.4 | 2153 | 390.8 | 415 | −34% |

Single GPU loses everywhere despite no PCIe all-reduce: decode of 31B FP8 is
compute-bound enough that halving per-GPU work (TP=2) wins outright.
(raw result files discarded under the previous gate policy; re-run queued to
regenerate them for charts — table above is from the measured run)

### fp8-tp2-dflash (BROKEN — 0.0% acceptance)

Drafter: `RedHatAI/gemma-4-31B-it-speculator.dflash` (DFlashDraftModel,
block_size 8, num_speculative_tokens=8). The drafter **accepted 0.0% of
drafted tokens at every position in every window** (thousands of drafts) —
speculation is pure overhead here, so all numbers below are strictly worse
than baseline by the drafter's cost. Root cause under investigation (likely
checkpoint/implementation mismatch: vLLM 0.26 maps DFlashDraftModel to its
Qwen3 implementation). Cells marked X were still running at commit time.
Caveat: from this config onward n is capped at 8 (vs 16–32 in earlier tables),
so high-concurrency cells underload the queue — e.g. the 8k c=16 "+55%" is
n=8-at-c=16 vs baseline n=32 and is not apples-to-apples.

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs baseline decode |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8k | 4 | 1131.7 | 24.1 | 31.4 | 41.6 | 7069 | 35.4 | 1105 | −23% |
| 1 | 64k | 4 | 16088.6 | 86.0 | 86.0 | 11.6 | 3978 | 7.1 | 1784 | −73% |
| 2 | 8k | 4 | 1148.5 | 29.8 | 35.4 | 33.6 | 6966 | 58.5 | 1830 | −30% |
| 2 | 64k | 4 | 17323.7 | 117.3 | 198.4 | 8.5 | 3694 | 9.5 | 2376 | −54% |
| 4 | 8k | 8 | 1139.2 | 36.6 | 46.0 | 27.3 | 7022 | 80.0 | 2500 | −37% |
| 4 | 64k | X | X | X | X | X | X | X | X | X |
| 8 | 8k | 8 | 6427.6 | 39.7 | 50.0 | 25.2 | 1245 | 115.5 | 3609 | −16% |
| 8 | 64k | X | X | X | X | X | X | X | X | X |
| 16 | 8k | 8 | 6392.0 | 38.2 | 55.0 | 26.2 | 1252 | 115.9 | 3623 | +55% |
| sharegpt | 16 | X | X | X | X | X | X | X | X | X |

### fp8-tp2-dflash-zlab

Drafter: `z-lab/gemma-4-31B-it-DFlash` (original DFlash authors' checkpoint,
block_size 16). Unlike the RedHatAI repack, this one accepts. Random-token
workload flatters block drafting (repetitive outputs); see sharegpt row and
the story workload for real-text numbers.

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs baseline decode |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8k | 4 | 1127.9 | 4.6 | 6.8 | 218.0 | 7093 | 108.7 | 3396 | +304% |
| 1 | 64k | 4 | 16076.7 | 10.0 | 12.6 | 99.8 | 3981 | 13.7 | 3426 | +134% |
| 2 | 8k | 4 | 1141.5 | 6.2 | 15.4 | 162.3 | 7008 | 141.2 | 4411 | +240% |
| 2 | 64k | 4 | 17020.8 | 66.2 | 71.9 | 15.1 | 3760 | 14.0 | 3498 | −19% |
| 4 | 8k | 8 | 1138.5 | 10.2 | 31.0 | 98.5 | 7027 | 178.8 | 5587 | +129% |
| 4 | 64k | 8 | 33394.4 | 132.2 | 200.4 | 7.6 | 1917 | 15.3 | 3815 | −7% |
| 8 | 8k | 8 | 6176.5 | 14.3 | 34.8 | 69.8 | 1295 | 192.5 | 6014 | +133% |
| 8 | 64k | 8 | 72080.3 | 222.4 | 426.2 | 4.5 | 888 | 15.5 | 3884 | +61% |
| 16 | 8k | 8 | 6159.2 | 15.0 | 32.2 | 66.5 | 1299 | 190.5 | 5954 | +293%* |
| sharegpt | 16 | 128 | 196.3 | 15.1 | 62.7 | 66.1 | 1246 | 765.7 | 814 | +39% |

*n=8 caveat. Acceptance length ~1.8–3.7 (window-dependent, k=16).

## Study 1 — story workload (real prose + "continue the story" task)

Custom dataset: repeated short story (~7.5k / ~63.7k tokens) + instruction to
continue it (`gen_story_dataset.py`). This is the representative workload for
spec-decode acceptance on natural text.

### fp8-tp2 — story baseline

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.5k | 4 | 1030.4 | 18.4 | 18.5 | 54.2 | 7276 | 44.7 | 1308 |
| 1 | 64k | 4 | 15696.2 | 23.5 | 23.5 | 42.6 | 4058 | 11.8 | 2937 |
| 2 | 7.5k | 4 | 1508.6 | 20.6 | 22.6 | 48.5 | 4969 | 75.3 | 2206 |
| 2 | 64k | 4 | 23567.7 | 53.8 | 83.8 | 18.6 | 2702 | 13.7 | 3412 |
| 4 | 7.5k | 8 | 2936.9 | 23.0 | 30.7 | 43.4 | 2553 | 115.3 | 3377 |
| 4 | 64k | 8 | 31608.4 | 146.2 | 207.7 | 6.8 | 2015 | 14.8 | 3691 |
| 8 | 7.5k | 8 | 5223.9 | 31.7 | 47.4 | 31.5 | 1435 | 153.4 | 4493 |
| 8 | 64k | 8 | 71197.0 | 242.0 | 452.9 | 4.1 | 895 | 15.4 | 3823 |
| 16 | 7.5k | 8 | 5242.4 | 31.7 | 47.4 | 31.5 | 1430 | 153.2 | 4487 |

### fp8-tp2-dflash-zlab — story

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs story baseline decode |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.5k | 4 | 1046.0 | 13.7 | 14.1 | 73.0 | 7168 | 56.3 | 1649 | +35% |
| 1 | 64k | 4 | 15897.0 | 33.5 | 35.5 | 29.9 | 4006 | 10.5 | 2613 | −30% |
| 2 | 7.5k | 4 | 1066.1 | 18.0 | 18.8 | 55.5 | 7032 | 86.2 | 2525 | +14% |
| 2 | 64k | 4 | 16944.6 | 62.8 | 147.5 | 15.9 | 3759 | 12.8 | 3182 | −15% |
| 4 | 7.5k | 8 | 1535.0 | 24.6 | 27.4 | 40.7 | 4884 | 127.7 | 3740 | −6% |
| 4 | 64k | 8 | 38135.6 | 119.9 | 229.7 | 8.3 | 1670 | 14.2 | 3540 | +22% |
| 8 | 7.5k | 8 | 5115.1 | 32.2 | 47.9 | 31.1 | 1466 | 149.3 | 4372 | −1% |
| 8 | 64k | 8 | 71849.4 | 251.4 | 456.3 | 4.0 | 886 | 14.9 | 3695 | −2% |
| 16 | 7.5k | 8 | 5098.7 | 33.8 | 48.8 | 29.6 | 1470 | 148.4 | 4346 | −6% |

Story-workload acceptance: mean length ~2.1–2.4 (position-1 ~60–75%, near-zero
past position 8 of 16). On real text DFlash only pays at short context and
low concurrency; at 64k c=1 it costs 30%.

### fp8-tp2-dflash-zlab-k8 — story (QUICK matrix: c=1,4 only)

k=16 → 8, since acceptance was ~zero past draft position 8.

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs story baseline decode |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.5k | 4 | 1042.5 | 13.0 | 13.3 | 77.0 | 7191 | 58.8 | 1723 | +42% |
| 1 | 64k | 4 | 15804.6 | 32.8 | 37.3 | 30.5 | 4030 | 10.5 | 2613 | −28% |
| 4 | 7.5k | 8 | 1053.3 | 21.3 | 32.9 | 47.0 | 7118 | 133.1 | 3899 | +8% |
| 4 | 64k | 8 | 35511.8 | 150.8 | 216.3 | 6.6 | 1793 | 14.3 | 3563 | −2% |

Verdict vs k=16: strictly better at 7.5k (+42% vs +35% at c=1; 8k c=4 flips
−6% → +8%), but the 64k c=1 penalty barely moves (−30% → −28%). Acceptance
still ~2.2–2.3 mean and concentrated in positions 1–2 — so the 64k penalty
is NOT draft-token count; something about drafting at long context itself
(draft KV / drafter attention over 64k) is the cost. Best 8k config so far.
The canonical z-lab launch (k=15 + draft `attention_backend`) was also tried:
`flash_attn` is rejected on sm_120 (mm_prefix needs FA4) and `FLASHINFER`
fails the same check, so the draft stays on TRITON_ATTN — see EXPERIMENTS.md.

### fp8-tp2-dflash-zlab-k8-p3d — story (QUICK) — k8 + PR#45450 patch, util 0.85

vLLM patched with `patches/pr45450-v0260.diff` (spec-verify steps admitted to
the Triton 3D split-KV path + window-relative segmentation for SWA layers).
Deltas vs the pre-patch story baseline; the last column is vs unpatched k8.

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs story baseline decode | vs k8 unpatched |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.5k | 4 | 1034.3 | 9.8 | 10.4 | 102.2 | 7249 | 72.0 | 2108 | +88% | +33% |
| 1 | 64k | 4 | 15800.1 | 11.7 | 12.1 | 85.4 | 4031 | 13.6 | 3389 | +100% | +180% |
| 2 | 7.5k | 4 | 1043.2 | 13.9 | 14.6 | 72.0 | 7187 | 106.6 | 3120 | +48% | n/a |
| 2 | 64k | 4 | 15794.5 | 73.7 | 74.4 | 13.6 | 4032 | 14.7 | 3662 | −27% | n/a |
| 4 | 7.5k | 8 | 1048.0 | 20.0 | 27.2 | 50.0 | 7154 | 145.2 | 4252 | +15% | +6% |
| 4 | 64k | 8 | 24824.2 | 132.7 | 262.3 | 7.5 | 2563 | 15.3 | 3818 | +11% | +14% |

Breakthrough at 64k c=1: **85.4 tok/s/req, 2× the no-spec baseline** — the
verify step was the long-context bottleneck all along (forced off the split-KV
path pre-patch). The anomaly is 64k c=2: 13.6, below the 18.6 no-spec
baseline — the primary target is still unmet. Acceptance ~2.2 at 8k, lower
at 64k. Patched builds need util ≤0.85 (0.90/0.94 OOM in compiled-graph
runtime allocs).

### The 64k c=2 attack series — decode tok/s/req summary (story, QUICK cells)

Root-caused c≥2 at 64k as 64k prefill chunks stalling decode (16384-token
chunks ≈ 4 s each on Triton), compounded by draft overhead at τ≈2.1. Two
levers, each +11% at c=2, then stacked. The no-spec bar shows mbt8k
alone HURTS (16.2, −13%) — the stack's 25.1 is spec+patch+kernel+chunk
working together, not any single lever:

| config | 7.5k c1 | 7.5k c2 | 7.5k c4 | 64k c1 | 64k c2 | 64k c4 | 64k TTFT p50 |
|---|---|---|---|---|---|---|---|
| fp8-tp2 baseline (unpatched) | 54.2 | 48.5 | 43.4 | 42.6 | **18.6** | 6.8 | 15.7 s |
| fp8-tp2-p3d (patched, no spec — E6) | 54.3 | 48.6 | 43.8 | 42.7 | 18.6 | 6.8 | 15.7 s |
| k8-p3d (E5) | 102.2 | 72.0 | 50.0 | 85.4 | 13.6 | 7.5 | 15.8 s |
| k8-p3d-mbt8k (E7, chunk 8192) | 102.2 | 70.9 | 44.3 | 83.7 | 15.1 | 7.3 | 18.0 s |
| k8-p3d-tlh (E8b, tuned prefill kernel) | 100.1 | 73.8 | 51.8 | 74.7 | 15.1 | 8.3 | **12.9 s** |
| k8-p3d-tlh-mbt8k (E9, stacked) | 103.3 | 76.5 | 52.6 | 78.3 | **25.1** | 6.9 | 19.8 s |
| fp8-tp2-p3d-mbt8k (no-spec bar) | 54.3 | 48.5 | 37.9 | 42.7 | 16.2 | 5.9 | 21.7 s |

Also benched and rejected at 64k c=2 (all −17..−40% vs the stack, most +20%
at c=4): MTP-k1 stack (14.6), NCCL LL,LL128 (24.7), 32 softmax segments
(20.7), fuse_allreduce_rms (15.5), block-size 64 (15.1), NHD KV layout
(15.4). See EXPERIMENTS.md for the full tables.

tlh = `VLLM_TRITON_TUNED_LARGE_HEAD=1` (`patches/triton-tuned-large-head-env.diff`:
the sm_100 tuned Triton launch config adapted to fit sm_120's 101 KB smem —
BLOCK_M=32, warps=8, stages=1, TILE=32). mbt8k = `--max-num-batched-tokens 8192`.

### fp8-tp2-v1runner — story (QUICK matrix) — DEAD END

`VLLM_USE_V2_MODEL_RUNNER=0`, testing the vllm#49878 hypothesis that 0.26's
V2 model runner inflates Gemma-4 KV. Startup KV size: 473,138 tokens vs
481,504 on V2 (−1.7%) — no inflation on our setup. Bench confirms: +2%
everywhere (noise). The 64k collapse is real attention cost, not the KV
sizing bug.

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs story baseline decode |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.5k | 4 | 1023.8 | 18.0 | 18.1 | 55.4 | 7323 | 45.5 | 1332 | +2% |
| 1 | 64k | 4 | 15694.5 | 23.1 | 23.1 | 43.4 | 4058 | 11.9 | 2951 | +2% |
| 4 | 7.5k | 8 | 2927.0 | 22.5 | 30.1 | 44.4 | 2561 | 117.5 | 3440 | +2% |
| 4 | 64k | 8 | 31664.7 | 146.0 | 207.4 | 6.8 | 2011 | 14.8 | 3693 | +1% |

## Study 1 — SGLang engine cross-check (story workload, PARTIAL — queue stopped early)

SGLang 0.5.16, same FP8 weights / TP=2 / Triton attention / 128k context,
radix cache disabled to match vLLM's no-prefix-caching
(`configs/sglang-*.sh`, `.venv-sglang`). vLLM story baseline for comparison:
54.2 (7.5k) / 42.6 (64k) tok/s/req at c=1.

### sglang-fp8-tp2 — engine baseline (committed)

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs vLLM baseline decode |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.5k | 4 | 1298.0 | 31.5 | 31.6 | 31.7 | 5776 | 27.4 | 803 | −42% |
| 1 | 64k | 4 | 21954.2 | 41.5 | 41.8 | 24.1 | 2901 | 7.9 | 1959 | −43% |
| 2 | 7.5k | 4 | 2017.2 | 25.4 | 27.6 | 39.4 | 3717 | 60.3 | 1766 | −19% |
| 2 | 64k | 4 | 33342.4 | 75.2 | 116.5 | 13.3 | 1910 | 9.7 | 2422 | −28% |
| 4 | 7.5k | 8 | 4151.9 | 25.1 | 34.2 | 39.8 | 1806 | 96.9 | 2838 | −8% |
| 4 | 64k | 8 | 45643.2 | 288.7 | 639.5 | 3.5 | 1395 | 7.8 | 1937 | −49% |
| 8 | 7.5k | 8 | 7343.8 | 34.8 | 55.7 | 28.7 | 1021 | 126.2 | 3695 | −9% |
| 8 | 64k | 8 | 99642.7 | 693.5 | 976.3 | 1.4 | 639 | 7.3 | 1817 | −66% |
| 16 | 7.5k | 8 | 7338.9 | 34.9 | 55.7 | 28.7 | 1022 | 126.2 | 3696 | −9% |

### sglang-fp8-tp2-mtp (PARTIAL — 64k c4/c8 still running; deltas vs sglang baseline)

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs sglang baseline decode |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.5k | 4 | 1303.0 | 26.5 | 29.4 | 37.7 | 5754 | 31.2 | 913 | +19% |
| 1 | 64k | 4 | 22256.4 | 98.1 | 103.5 | 10.2 | 2862 | 5.4 | 1339 | −58% |
| 2 | 7.5k | 4 | 1930.1 | 27.9 | 31.5 | 35.8 | 3884 | 55.9 | 1638 | −9% |
| 2 | 64k | 4 | 69245.9 | 98.6 | 105.4 | 10.1 | 920 | 5.4 | 1340 | −24% |
| 4 | 7.5k | 8 | 2617.5 | 32.7 | 40.7 | 30.6 | 2864 | 89.2 | 2613 | −23% |
| 4 | 64k | X | X | X | X | X | X | X | X | X |
| 8 | 7.5k | 8 | 9586.4 | 29.5 | 49.2 | 33.9 | 782 | 116.5 | 3412 | +18% |
| 8 | 64k | X | X | X | X | X | X | X | X | X |
| 16 | 7.5k | 8 | 9589.0 | 30.3 | 48.7 | 33.0 | 782 | 114.6 | 3356 | +15% |

MTP acceptance (server log): accept len ~2.4–2.5, accept rate ~0.3 — healthy,
but the engine is the bottleneck: SGLang runs ~40% slower than vLLM at c=1
on this hardware, and MTP only partly recovers it (37.7 vs vLLM MTP's 99.0
random / 54.2 vLLM baseline story at 8k c1). At 64k, MTP actively hurts
(−58% at c=1).

## Study 1 — final recommendation (2026-08-06)

All numbers: story workload, decode tok/s/req, QUICK matrix. "Stack" =
vLLM 0.26.0 + `patches/pr45450-v0260.diff` (spec-verify 3D split-KV) +
`patches/triton-par-softmax-segments-env.diff` + `patches/triton-tuned-large-head-env.diff`.

| use case | config | launch | key numbers |
|---|---|---|---|
| **64k, c=1–2 (latency)** | `fp8-tp2-dflash-zlab-k8-p3d-tlh-mbt8k` | `QUICK=quick ./bench.sh fp8-tp2-dflash-zlab-k8-p3d-tlh-mbt8k` or run the config script directly | 64k c2 **25.1** (+35% vs 18.6 baseline), 64k c1 78.3 (+84%), TTFT 19.8 s |
| 64k single stream, lowest TPOT | `fp8-tp2-dflash-zlab-k8-p3d` | `./configs/fp8-tp2-dflash-zlab-k8-p3d.sh` | 64k c1 **85.4** (+100%), TTFT 15.8 s |
| 64k, TTFT-sensitive | `fp8-tp2-dflash-zlab-k8-p3d-tlh` | `./configs/fp8-tp2-dflash-zlab-k8-p3d-tlh.sh` | TTFT **12.9 s** (−19%), 64k c1 74.7, c2 15.1 |
| **8k interactive (c=1)** | `fp8-tp2-dflash-zlab-k8-p3d-tlh-mbt8k` | same as champion | 8k c1 **103.3** (+91% vs 54.2) |
| high concurrency (c≥4), any context | `fp8-tp2-mtp-k1-p3d-tlh-mbt8k` | `./configs/fp8-tp2-mtp-k1-p3d-tlh-mbt8k.sh` | 64k c4 **7.9**, 8k c4 **58.0** (best c4 cells) |
| no patches allowed (stock vLLM) | `fp8-tp2-dflash-zlab-k8` | `./configs/fp8-tp2-dflash-zlab-k8.sh` | 8k c1 77.0 (+42%), 64k c1 30.5 (−28% — spec hurts stock at 64k) |

Deployment notes:

- Patched builds need `--gpu-memory-utilization 0.85` (0.90/0.94 OOM in
  compiled-graph runtime allocations with the 3D-verify buffers).
- Champion stack = DFlash k=8 + PR#45450 + tuned prefill kernel
  (`VLLM_TRITON_TUNED_LARGE_HEAD=1`) + `--max-num-batched-tokens 8192`.
  Every piece is load-bearing: no-spec+mbt8k alone is WORSE than baseline
  (16.2 at 64k c2); the stack's 25.1 is the combination, not any single lever.
- MTP (google assistant) wins only at c≥4; DFlash k=8 wins c=1–2. EAGLE-3 and
  the RedHatAI DFlash drafter do not work on this stack (0% acceptance /
  boot failures); SGLang 0.5.16 is ~40% slower engine-wide on sm_120.
- If you must serve >32k without patches: drop spec decode (baseline
  `fp8-tp2`), or gate speculation with `"max_model_len": 32768` in the
  speculative config (unverified knob in 0.26 — watch spec-decode metrics).
- `VLLM_KV_CACHE_LAYOUT` and `--block-size 64` were the last untested knobs;
  expected effect small single-digit %. See EXPERIMENTS.md for the full log.

Charts: `charts/` (decode/TPOT/TTFT/aggregate per input size, `story*` =
real-prose workload). Raw data: `results/`, machine-readable `results/summary.csv`.

## Study 2 — W4A16 QAT (`google/gemma-4-31B-it-qat-w4a16-ct`)

Same hardware and harness as the FP8 study (story workload, QUICK matrix:
7.5k & 64k × c=1/2/4, 256 output tokens), but the target is
`google/gemma-4-31B-it-qat-w4a16-ct` — compressed-tensors pack-quantized
INT4 W4A16, group_size=32 symmetric, bf16 activations, ~17 GB weights
(vs ~32 GB FP8). vLLM 0.26.0 + all four patches (`pr45450-v0260`,
`triton-tuned-large-head-env`, `triton-par-softmax-segments-env`,
`pr41944-keqv-v0260`) applied to the pip-installed site-packages. Kernel
routing from the server log: **MarlinLinearKernel** for
CompressedTensorsWNA16 — Machete is Hopper-only, so Marlin is the only W4A16
path on sm_120. PR#41944 (k_eq_v: drop the redundant V projection on
gemma-4 global layers) was applied for every run and validated (boots,
correct output), but not A/B'd separately — it is structural, not a measured
win here. GPU clock locking is permission-denied in Runpod containers, so
runs are on natural boost clocks, same as the FP8 study. Setup notes for
0.26.0: the `vllm[bench]` extra is required for the bench client,
`huggingface_hub>=1.0` removed `huggingface-cli` (use `hf download`), and
the google checkpoint is NOT HF-gated.

### w4a16-tp2 — W4A16 baseline (story, QUICK)

TP=2, no spec decode, util 0.90, Marlin, NCCL Ring/Simple +
`--disable-custom-all-reduce`.

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.5k | 4 | 1272.6 | 13.5 | 13.5 | 74.1 | 5891 | 54.3 | 1591 |
| 1 | 64k | 4 | 17896.9 | 18.3 | 18.6 | 54.8 | 3559 | 11.3 | 2819 |
| 2 | 7.5k | 4 | 1877.1 | 15.9 | 18.3 | 63.0 | 3994 | 86.1 | 2520 |
| 2 | 64k | 4 | 24462.4 | 62.2 | 86.9 | 16.1 | 2603 | 12.7 | 3153 |
| 4 | 7.5k | 8 | 2588.4 | 23.4 | 28.7 | 42.8 | 2896 | 118.9 | 3483 |
| 4 | 64k | 8 | 31253.1 | 177.1 | 228.3 | 5.6 | 2038 | 13.4 | 3325 |

### w4a16-tp1 (single GPU — loses to TP=2 at every cell)

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs baseline decode |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.5k | 4 | 1885.8 | 18.1 | 18.1 | 55.3 | 3976 | 39.4 | 1153 | −25% |
| 1 | 64k | 4 | 31009.8 | 23.3 | 23.3 | 42.9 | 2054 | 6.9 | 1724 | −22% |
| 2 | 7.5k | 4 | 3384.2 | 19.9 | 21.4 | 50.2 | 2215 | 60.4 | 1769 | −20% |
| 2 | 64k | 4 | 42640.0 | 102.8 | 141.4 | 9.7 | 1494 | 7.4 | 1852 | −40% |
| 4 | 7.5k | 8 | 4955.1 | 30.3 | 37.8 | 33.0 | 1513 | 80.7 | 2362 | −23% |
| 4 | 64k | 8 | 50056.6 | 320.8 | 389.3 | 3.1 | 1272 | 7.7 | 1926 | −45% |

Same result as FP8: "W4A16 fits on one card so TP=1 might win by skipping
the PCIe all-reduce" is dead — TP=2 is the W4A16 baseline.

### w4a16-tp2-tritonw4a16 (`--linear-backend triton` A/B — 4–5.5× slower decode)

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs baseline decode |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.5k | 4 | 1423.8 | 74.2 | 74.2 | 13.5 | 5266 | 12.6 | 369 | −82% |
| 1 | 64k | 4 | 19660.5 | 77.5 | 79.2 | 12.9 | 3239 | 6.5 | 1611 | −76% |
| 2 | 7.5k | 4 | 2254.0 | 77.1 | 80.0 | 13.0 | 3326 | 23.3 | 681 | −79% |
| 2 | 64k | 4 | 22873.2 | 140.0 | 152.3 | 7.1 | 2784 | 8.7 | 2163 | −56% |
| 4 | 7.5k | 8 | 2971.1 | 85.2 | 91.2 | 11.7 | 2523 | 41.2 | 1206 | −73% |
| 4 | 64k | 8 | 25558.0 | 277.1 | 302.7 | 3.6 | 2492 | 10.5 | 2600 | −36% |

TritonW4A16 is catastrophically slower in decode with similar TTFT — the
Marlin routing is correct; A/B closed.

### w4a16-tp2-dflash-k8-p3d-tlh — story (QUICK) — DFlash k=8, util 0.85

TP=2 + z-lab DFlash drafter, k=8 (speculative-config `attention_backend`
pin per vllm#50707), `VLLM_TRITON_TUNED_LARGE_HEAD=1`.

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs baseline decode |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.5k | 4 | 1173.0 | 9.9 | 10.7 | 101.1 | 6392 | 69.1 | 2024 | +36% |
| 1 | 64k | 4 | 14915.5 | 14.3 | 14.7 | 70.1 | 4270 | 13.8 | 3427 | +28% |
| 2 | 7.5k | 4 | 1186.1 | 15.1 | 15.3 | 66.2 | 6321 | 99.9 | 2927 | +5% |
| 2 | 64k | 4 | 20724.0 | 52.7 | 72.1 | 19.0 | 3073 | 14.9 | 3706 | +18% |
| 4 | 7.5k | 8 | 1189.5 | 24.1 | 31.2 | 41.5 | 6303 | 128.0 | 3748 | −3% |
| 4 | 64k | 8 | 24220.2 | 154.5 | 202.0 | 6.5 | 2630 | 15.7 | 3900 | +16% |

Acceptance collapses against the W4A16 target (the z-lab drafter was trained
on bf16): mean acceptance length ~1.6–1.9 (vs ~2.2–2.4 on FP8 story),
per-position acceptance 0.47 / 0.16 / 0.03 then ~0 for positions 4–8 — k=8
wastes most of its verify width. Despite that, k=8 still beats no-spec in
5/6 cells (only 8k c=4 is a wash, −3%).

### w4a16-tp2-dflash-k3-p3d-tlh — story (QUICK) — DFlash k=3, util 0.85 — best W4A16

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs baseline decode |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.5k | 4 | 1188.7 | 9.8 | 10.2 | 101.6 | 6307 | 69.5 | 2035 | +37% |
| 1 | 64k | 4 | 14923.2 | 14.0 | 14.1 | 71.6 | 4268 | 13.9 | 3449 | +31% |
| 2 | 7.5k | 4 | 1194.6 | 14.2 | 14.7 | 70.2 | 6276 | 104.9 | 3073 | +11% |
| 2 | 64k | 4 | 15002.1 | 70.9 | 72.5 | 14.1 | 4245 | 15.3 | 3818 | −12% |
| 4 | 7.5k | 8 | 2299.9 | 20.0 | 24.1 | 49.9 | 3260 | 137.8 | 4035 | +17% |
| 4 | 64k | 8 | 29944.1 | 128.3 | 187.0 | 7.8 | 2127 | 16.3 | 4055 | +39% |

k=3 ≥ k=8 in 5/6 cells (8k c4 +20%, 64k c4 +20%, 8k c2 +6%; only 64k c2
regresses, 14.1 vs 19.0). With acceptance concentrated in positions 1–3,
dropping the dead draft width removes verify overhead — **k=3 is the W4A16
spec-decode choice**. Mean acceptance length ~1.6–1.67.

### W4A16 vs the FP8 champion

FP8 champion `fp8-tp2-dflash-zlab-k8-p3d-tlh-mbt8k` (story QUICK cells from
the attack-series table above) vs `w4a16-tp2-dflash-k3-p3d-tlh`: 8k c1 103.3
vs 101.6 (tie), 8k c2 76.5 vs 70.2, 8k c4 52.6 vs 49.9, 64k c1 78.3 vs
71.6, 64k c2 **25.1 vs 14.1**, 64k c4 6.9 vs 7.8 (W4A16's only win). The FP8
champion keeps the crown overall — mostly on the 64k c=2 cell, where its
`--max-num-batched-tokens 8192` stack lever was never re-tuned on W4A16.
The honest case for W4A16 is memory, not speed: ~17 GB vs ~32 GB weights
(KV cache is bf16 either way), leaving far more KV headroom per GPU at 128k
context, at a decode cost of ~0–10% at 8k and ~10–45% at 64k depending on
cell.

## Study 3 — NVFP4 W4A4 (`RedHatAI/gemma-4-31B-it-NVFP4`)

Same hardware, harness, and story QUICK matrix as the W4A16 study. Target:
`RedHatAI/gemma-4-31B-it-NVFP4` — compressed-tensors `nvfp4-pack-quantized`
W4A4 (weights AND activations FP4 E2M1, group 16, dynamic-local activation
scales), ALL LM linears quantized (incl. attention), ~23 GB, vision tower
skipped via `--language-model-only`. vLLM 0.26.0 + all four patches; the pip
build DOES include the sm_120 FP4 cubins (`cutlass_scaled_mm_supports_fp4(120)
== True` — the vllm#41738 arch-string bug did not strip them), so the native
`CutlassNvFp4LinearKernel` (W4A4 tensor-core GEMM) is live. Tables added
incrementally as each config's sweep completes.

### nvfp4-tp2 — NVFP4 baseline, CUTLASS W4A4 (story, QUICK)

TP=2, no spec decode, util 0.90, `--linear-backend cutlass`.

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.5k | 4 | 784.2 | 18.1 | 18.1 | 55.3 | 9560 | 47.5 | 1390 |
| 1 | 64k | 4 | 13848.9 | 22.9 | 23.6 | 43.7 | 4599 | 12.9 | 3219 |
| 2 | 7.5k | 4 | 1177.3 | 19.9 | 21.3 | 50.3 | 6368 | 81.9 | 2398 |
| 2 | 64k | 4 | 19163.5 | 55.2 | 75.4 | 18.1 | 3323 | 15.3 | 3819 |
| 4 | 7.5k | 8 | 1586.8 | 24.8 | 28.0 | 40.4 | 4725 | 128.4 | 3761 |
| 4 | 64k | 8 | 24487.1 | 143.5 | 184.4 | 7.0 | 2601 | 16.7 | 4152 |

### nvfp4-tp2-marlin (`--linear-backend marlin` A/B — Marlin wins decode, CUTLASS wins prefill)

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs CUTLASS decode |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.5k | 4 | 1259.7 | 13.6 | 13.6 | 73.6 | 5951 | 54.1 | 1585 | +33% |
| 1 | 64k | 4 | 17947.0 | 18.7 | 18.7 | 53.6 | 3549 | 11.3 | 2805 | +23% |
| 2 | 7.5k | 4 | 1864.9 | 16.2 | 18.7 | 61.6 | 4020 | 85.1 | 2492 | +22% |
| 2 | 64k | 4 | 24526.8 | 62.7 | 87.4 | 15.9 | 2597 | 12.6 | 3138 | −12% |
| 4 | 7.5k | 8 | 3129.2 | 21.7 | 28.9 | 46.2 | 2396 | 118.3 | 3465 | +14% |
| 4 | 64k | 8 | 31311.5 | 177.5 | 228.8 | 5.6 | 2034 | 13.3 | 3317 | −20% |

The regime split predicted by net-snix/vllm-hybrid-nvfp4 holds exactly:
Marlin (W4A16-style dequant of the FP4 weights) wins all low-concurrency
decode cells, CUTLASS W4A4 wins prefill everywhere (TTFT −38% at 7.5k c1,
−23% at 64k c1) and the high-concurrency 64k cells. Marlin-NVFP4 decode is
at parity with W4A16-Marlin (73.6 vs 74.1 at 7.5k c1) — 4-bit weights buy
memory on this hardware, not decode bandwidth.

### nvfp4-tp2-dflash-k3-p3d-tlh — story (QUICK) — DFlash k=3, util 0.85, CUTLASS — beats FP8 champion everywhere; second overall only to NVFP4+MTP (below)

TP=2 + z-lab DFlash drafter k=3 + pr45450 + tlh, on the CUTLASS W4A4 path.

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs FP8 champion |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.5k | 4 | 693.2 | 7.6 | 10.6 | 131.8 | 10814 | 94.8 | 2776 | +28% |
| 1 | 64k | 4 | 10850.9 | 10.3 | 13.8 | 96.8 | 5869 | 18.9 | 4713 | +24% |
| 2 | 7.5k | 4 | 720.2 | 10.3 | 13.4 | 97.4 | 10409 | 146.7 | 4298 | +27% |
| 2 | 64k | 4 | 11699.5 | 32.6 | 94.7 | 30.7 | 5444 | 20.7 | 5146 | +22% |
| 4 | 7.5k | 8 | 721.7 | 16.5 | 26.5 | 60.7 | 10388 | 184.8 | 5412 | +15% |
| 4 | 64k | 8 | 12192.7 | 95.1 | 221.0 | 10.5 | 5224 | 21.8 | 5423 | +52% |

Beats the FP8 champion `fp8-tp2-dflash-zlab-k8-p3d-tlh-mbt8k` in EVERY cell,
including 64k c=2 (30.7 vs 25.1 — the cell that sank W4A16). Two stacked
reasons: (1) W4A4 activations make both prefill (TTFT 10.9 s at 64k, best
recorded) and the k+1-wide verify GEMMs faster; (2) DFlash acceptance
RECOVERS against the NVFP4 target — mean acceptance length ~1.95–2.26 overall
(early 7.5k cells read 2.7–3.2), per-position 0.71/0.19/0.05, vs the collapse
to 1.6–1.9 (0.47/0.16/0.03) against the W4A16 QAT target. RedHatAI's
dynamic-local FP4 activation scaling keeps hidden states much closer to the
bf16 teacher the drafter was trained on. k=3 remains the right width
(position 3 accepts only 5%).

### nvfp4-tp2-mtp — story (QUICK) — Google MTP drafter k=4, util 0.85, CUTLASS — **overall champion**

TP=2 + `google/gemma-4-31B-it-assistant` MTP drafter (`method:"mtp"`, 4 spec
tokens, pr45450 + tlh active), on the CUTLASS W4A4 path.

| c | input | n | TTFT p50 ms | TPOT p50 ms | TPOT p99 ms | decode tok/s/req | prefill tok/s/req | agg out tok/s | agg prefill tok/s | vs DFlash-k3 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 7.5k | 4 | 686.4 | 6.7 | 9.2 | 150.3 | 10922 | 106.3 | 3114 | +14% |
| 1 | 64k | 4 | 11257.4 | 8.7 | 13.7 | 114.8 | 5657 | 18.8 | 4665 | +19% |
| 2 | 7.5k | 4 | 1040.0 | 8.2 | 11.9 | 121.3 | 7209 | 161.6 | 4732 | +25% |
| 2 | 64k | 4 | 16674.8 | 32.2 | 55.6 | 31.0 | 3819 | 20.5 | 5097 | +1% |
| 4 | 7.5k | 8 | 1033.3 | 12.1 | 24.9 | 82.3 | 7255 | 195.1 | 5714 | +36% |
| 4 | 64k | 8 | 11475.5 | 120.8 | 187.7 | 8.3 | 5550 | 20.9 | 5209 | −21% |

Mean acceptance length **3.15** (vs DFlash-k3 1.95–2.26; per-cell reads up
to ~5.0 at 7.5k) — Google's own drafter matches its checkpoint family far
better than the independently-trained z-lab DFlash. MTP wins 5/6 cells; only
64k c=4 stays with DFlash (8.3 vs 10.5 — MTP's wider verify hurts at
concurrency). Single-stream this is the fastest config ever measured in this
project: **150.3 tok/s/req at 7.5k c1 (+46% over the FP8 champion's 103.3),
114.8 at 64k c1 (+47% over 78.3)**.

### NVFP4 verdict (vs W4A16, vs FP8 champion)

- **NVFP4 + MTP is the new overall speed champion** on 2× sm_120. Recommended
  config: `configs/nvfp4-tp2-mtp.sh` (CUTLASS W4A4, MTP k=4, pr45450+tlh).
- Kernel split on sm_120: CUTLASS W4A4 wins prefill (~−30–40% TTFT) and
  64k c≥2; Marlin wins low-concurrency decode. Under spec decode (wider
  verify GEMMs + acceptance) CUTLASS dominates outright.
- Spec-decode drafter ranking on NVFP4: MTP (accept 3.15) > DFlash k=3
  (1.95–2.26) ≫ DFlash vs W4A16 QAT target (1.6–1.9). Drafter-teacher match
  matters more than drafter architecture.
- W4A16 is strictly dominated: NVFP4-MTP beats it everywhere (8k c1 150.3 vs
  101.6), and NVFP4's only remaining cost is… none — at 23 GB it is also
  smaller than FP8 (~32 GB). FP8 keeps nothing; NVFP4 takes the crown.

## Cross-study verdict

Ranking (story workload, decode tok/s/req at 7.5k c1):

1. **NVFP4 + MTP** (`nvfp4-tp2-mtp`) — 150.3. Overall champion.
2. **NVFP4 + DFlash k=3** (`nvfp4-tp2-dflash-k3-p3d-tlh`) — 131.8. Beats the
   FP8 champion in every cell, including 64k c=2 (30.7 vs 25.1).
3. **FP8 champion** (`fp8-tp2-dflash-zlab-k8-p3d-tlh-mbt8k`) — 103.3.
4. **W4A16 champion** (`w4a16-tp2-dflash-k3-p3d-tlh`) — 101.6. Strictly
   dominated by NVFP4-MTP (150.3 vs 101.6 at 8k c1).

Memory story: W4A16 ~17 GB, NVFP4 ~23 GB, FP8 ~32 GB weights; KV cache is
bf16 either way, so smaller weights buy KV headroom per GPU at 128k context.
NVFP4 is both fastest and smaller than FP8 — FP8 keeps nothing.

When to pick which:

- **Default: NVFP4 + MTP** (`configs/nvfp4-tp2-mtp.sh`) — fastest at every
  single-stream and low-concurrency cell measured.
- 64k at c=4: NVFP4 + DFlash k=3 instead (10.5 vs MTP's 8.3 — MTP's wider
  verify hurts at concurrency).
- NVFP4 unavailable: the FP8 champion stack, or W4A16 if weight memory is
  the binding constraint (~17 GB, at a decode cost of ~0–10% at 8k and
  ~10–45% at 64k depending on cell).
