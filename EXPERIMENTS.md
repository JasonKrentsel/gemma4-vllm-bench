# Experiment log

Every benchmark attempt. Policy (updated 2026-08-06): all experiments are
committed with full README tables regardless of outcome; "best" label per
workload follows the gate metrics (8k c=1 decode, 8k c16 agg out).

| date | config | c=1 decode tok/s | c=16 agg out tok/s | accept len | verdict | notes |
|---|---|---|---|---|---|---|
| 2026-08-06 | fp8-tp2 | 59.0 | 527.5 | - | committed (baseline) | short workload (1024 tok); data since removed, preserved in git history |
| 2026-08-06 | fp8-tp2-mtp | 99.1 | 744.4 | 2.55 | committed | short workload; +68% c=1 decode, +41% agg @ c=16; data since removed |
| 2026-08-06 | fp8-tp2 | 54.0 | 173.9 | - | committed (long baseline) | long matrix; c=1 decode 54.0 (8k) / 46.3 (32k) / 42.6 (64k); decode collapses at 64k×c8 (2.8 tok/s/req) |
| 2026-08-06 | fp8-tp2-mtp | 99.0 | 188.4 | 2.55 | committed | +83% 8k c=1, +8% 8k c16 agg; but regresses ≥32k w/ concurrency (−35% at 64k c4) — use only for short/medium context |
| 2026-08-06 | fp8-tp1 | 36.8 | 130.8 | - | re-run pending | loses everywhere vs tp2: −32% 8k c1 decode, −25% 8k c16 agg, −26..−50% long ctx; TP=2 halves per-GPU compute and wins despite PCIe. Raw files discarded under old gate policy; re-run queued to regenerate |
| 2026-08-06 | fp8-tp1-mtp | - | - | - | cancelled | user cancelled TP=1 line after fp8-tp1 loss; re-run of fp8-tp1 also dropped. TP=2 speculators only from here |
| 2026-08-06 | fp8-tp2-dflash (RedHatAI) | 41.6 | - | 1.00 | committed (broken) | 0.0% acceptance all positions/windows — drafter pure overhead; run cut short, X cells on README |
| 2026-08-06 | fp8-tp2-dflash-zlab | 218.0 | 190.5 | 1.82–3.65 | committed (new best c=1) | z-lab checkpoint works: +304% 8k c1, +134% 64k c1; but MTP still wins sharegpt real text (92.5 vs 66.1); mixed at 64k c>=2 |
| 2026-08-06 | fp8-tp2 (story) | 54.2 | 153.2 | - | committed (story baseline) | story workload baseline; matches random baseline within ~1% at c=1 — decode is content-independent as expected |
| 2026-08-06 | fp8-tp2-dflash-zlab (story) | 73.0 | 148.4 | 2.1–2.4 | committed | real text: +35% 7.5k c1, −30% 64k c1; random-token +304% was inflated by repetitive outputs. MTP story + ngram skipped per user |
| 2026-08-06 | sglang-fp8-tp2 (story) | 31.7 | 126.2 | - | committed (engine rejected) | SGLang 0.5.16 baseline: −42% vs vLLM at 7.5k c1, −66% at 64k c8; engine-level gap (untuned sm_120 FP8 GEMM + custom AR over PCIe), abandoned |
| 2026-08-06 | sglang-fp8-tp2-mtp (story, partial) | 37.7 | 114.6 | 2.4–2.5 | committed (partial, queue stopped) | MTP accepts fine but 37.7 << vLLM baseline 54.2; −58% at 64k c1; SGLang line closed |
| 2026-08-06 | fp8-tp2-dflash-zlab-k8 (story, QUICK) | 77.0 | 133.1 (c4) | ~2.2–2.3 | committed (new best 8k) | k16→8: +42% 7.5k c1 (+35% for k16), 8k c4 flips −6%→+8%; 64k c1 still −28% — penalty is drafting at long ctx, not draft-token count |
| 2026-08-06 | fp8-tp2-v1runner (story, QUICK) | 55.4 | 117.5 (c4) | - | committed (dead end) | VLLM_USE_V2_MODEL_RUNNER=0: KV size 473k vs 481k tokens, +2% everywhere (noise); vllm#49878 does not reproduce here — 64k cost is real attention, not KV sizing |
| 2026-08-06 | fp8-tp2-dflash-zlab-canon | - | - | - | failed to boot | k=15 + draft attention_backend: flash_attn rejected on sm_120 (mm_prefix needs FA4); FLASHINFER also rejected (mm_prefix). Draft stays on TRITON_ATTN; k8 remains best dflash |

## Optimization queue (goal-mode worklist, primary target: 64k c=2 decode)

Ranked by expected value from the sm_120 research swarm. Each item: config ->
QUICK matrix (c=1,2,4 x 7.5k,64k) -> analyze -> reflect/research -> push.

1. [DONE] PR#45450 patch (E4-E6): OOM fixed at util 0.85; 64k c1 85.4 (+100%)
2. [DONE E12] NUM_PAR_SOFTMAX_SEGMENTS=32: loses at 64k c2 (-17%), not adopted
3. [SKIPPED] Dynamic SD schedule: protects c>=4 only; c4 cells are ~7-8 tok/s where
   2% is noise and no-spec ~equals spec there anyway — no meaningful gain
4. [DOC] Spec max_model_len 32768: deployment-profile knob, not a speedup; noted in
   final report as an option instead of benched
5. [DEFER] --block-size 64: few-% theoretical, hybrid KV manager may override
6. [DEFER] VLLM_KV_CACHE_LAYOUT=NHD: unknown EV
7. [DONE E11] NCCL LL,LL128: neutral to -7%, keep Ring/Simple
8. [DONE E7/E9] mbt8k: +11% at 64k c2, in the champion stack
9. [RUNNING E13] fuse_allreduce_rms=true
10. [DONE E10] MTP k=1: loses to DFlash stack except c4
11. [SKIP] PR#47520: c>8 only, out of scope
12. [DONE E8] tuned_large_head sm_120 patch: 64k TTFT -19%, in the champion stack
| 2026-08-06 | fp8-tp2-dflash-zlab-k8 + PR#45450 (0.90) | 102.0 (8k) | - | 2.18 | partial — OOM at 8k c4 | patch applied: +32% vs unpatched k8 at 8k c1; 328MiB alloc OOM inside compiled graph when concurrency rose; util 0.94 OOMs at startup |
| 2026-08-06 | E4 k8-p3d expandable_segments (0.90) | - | - | - | failed (worse) | OOM during bench warmup — expandable_segments conflicts with CUDA-graph pools; reverted |
| 2026-08-06 | E5 k8-p3d util 0.85 | - | - | - | RUNNING | ~5 GiB headroom for the patched runtime allocs |
| 2026-08-06 | E5 k8-p3d (patched, util 0.85) | 85.4 (64k c1) / 102.2 (8k c1) | 145.2 (8k c4) | 2.2 | committed — BREAKTHROUGH at 64k c1 | +100% vs baseline / +180% vs unpatched k8 at 64k c1; 8k c1 102.2 (+33% vs k8u); but 64k c2 13.6 (−27% vs baseline 18.6, PRIMARY target unmet), 64k c4 7.5 (+11%); no OOM at 0.85 |
| 2026-08-06 | E6 fp8-tp2-p3d (patched, no spec) | 54.3 (8k) / 42.7 (64k) | 116.1 | - | committed (reference) | patched no-spec == pre-patch baseline ±1% at all 6 cells: patch only affects spec-verify path; baseline refs valid for patched comparisons |
| 2026-08-06 | E7 k8-p3d-mbt8k (chunk 8192) | 102.2 (8k c1) / 83.7 (64k c1) | 144.5 | - | committed (partial win) | 64k c2 13.6->15.1 (+11% vs p3d) but still -19% vs baseline; TTFT worse 15.8->18.0s; 8k c4 -11%; interference partially confirmed — prefill SPEED is the real lever (queue 12 tlh next) |
| 2026-08-06 | E8a k8-p3d-tlh (tuned_large_head forced) | - | - | - | failed to boot | sm_100 tuned config needs 221KB smem/block, sm_120 has 101KB (consumer Blackwell trap); patch revised to stages=1/TILE=64 for sm_120, retrying |
| 2026-08-06 | E8b k8-p3d-tlh v3 (TILE=32 tuned prefill) | 100.1 (8k c1) / 74.7 (64k c1) | - | - | committed (prefill win) | 64k TTFT -18..19% (15.8s->12.9s); 64k c2 15.1 (+11% vs p3d), c4 8.3 (+11%); 64k c1 decode -12% (verify slightly slower); 8k neutral. Same c2 gain as mbt8k via different mechanism — stack next |
| 2026-08-06 | E9 k8-p3d-tlh-mbt8k (stack) | 103.3 (8k c1) / 78.3 (64k c1) | - | - | committed — PRIMARY TARGET MET | 64k c2 = 25.1 tok/s/req, +35% vs 18.6 baseline (+85% vs unstacked p3d); stack = PR#45450 + tlh prefill kernel + chunk 8192 + dflash k8, util 0.85; 8k also improves (+1/+6/+5% vs p3d); 64k c4 6.9 (~baseline) |
| 2026-08-06 | fp8-tp2-p3d-mbt8k (no-spec bar) | 54.3 (8k c1) / 42.7 (64k c1) | - | - | committed (bar) | mbt8k alone HURTS no-spec 64k c2 (16.2, -13%): more chunk overhead with nothing to amortize it. Stack's 25.1 confirmed best 64k c2 |
| 2026-08-06 | E10 mtp-k1-p3d-tlh-mbt8k (MTP k=1 stack) | 84.5 (8k c1) / 61.4 (64k c1) | - | 1.65 (65.2% pos1) | committed (loses to dflash stack) | 64k c2 14.6 (-42% vs dflash stack 25.1), 8k c1 -18%; wins only at c4 (64k 7.9 vs 6.9, 8k 58.0 vs 52.6) where draft overhead dominates. DFlash k8 stack remains best |
| 2026-08-06 | E11 stack + NCCL LL,LL128 | 104.1 (8k c1) / 77.4 (64k c1) | - | - | committed (neutral) | -1..-7% across cells vs stack (noise/slightly negative); LL128 overhead on PCIe offsets latency gains. Keep NCCL_ALGO=Ring NCCL_PROTO=Simple |
| 2026-08-06 | E12a stack + 32 segments (0.85) | - | - | - | failed to boot | OOM at startup (224MiB alloc): doubled segm scratch on an already memory-tight stack; retry at util 0.82 |
| 2026-08-06 | E12b stack + 32 segments (0.82) | 99.8 (8k c1) / 80.6 (64k c1) | - | - | committed (not adopted) | boots at 0.82 but 64k c2 -17% (20.7 vs 25.1), 8k -3..-8%; only c4 +18%. Doubling segments oversubscribes SMs at c2. Keep 16 |
| 2026-08-06 | E13 stack + fuse_allreduce_rms | 100.1 (8k c1) / 76.6 (64k c1) | - | - | committed (not adopted) | 64k c2 -38% (15.5 vs 25.1): comm-pass fusion downgrades decode cuda graphs (docs warned); only c4 +23%. Stack unchanged |
| 2026-08-06 | E14 stack + block-size 64 | 101.3 (8k c1) / 73.8 (64k c1) | - | - | committed (not adopted) | 64k c2 -40% (15.1 vs 25.1), only c4 +22% — same pattern as s32/far: knobs that cut per-step overhead help c4 but the c2 cell punishes any decode-step slowdown. Stack unchanged |
| 2026-08-06 | E15 stack + NHD KV layout | 100.1 (8k c1) / 73.4 (64k c1) | - | - | committed (not adopted) | 64k c2 -39% (15.4), c4 +20% — 4th consecutive knob with the same signature. Stack is a local optimum; queue exhausted |

## Queue status: EXHAUSTED (2026-08-06)

Every queued item benched or documented (3/4/11 skipped with justification in
the table above; 5/6/9/10 benched and rejected). Four consecutive knobs
(E12-E15) failed to beat the stack at the primary cell — remaining ideas have
no plausible >2% expected gain without new research directions (drafter-side
tuning is not exposed in vLLM; a custom sm_120 decode kernel is weeks of work).
