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
