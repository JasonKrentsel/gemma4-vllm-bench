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
