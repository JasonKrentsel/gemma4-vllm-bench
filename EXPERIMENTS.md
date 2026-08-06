# Experiment log

Every benchmark attempt, committed or reverted. Decision rule in README.md.

| date | config | c=1 decode tok/s | c=16 agg out tok/s | accept len | verdict | notes |
|---|---|---|---|---|---|---|
| 2026-08-06 | fp8-tp2 | 59.0 | 527.5 | - | committed (baseline) | reference config; clean full sweep + sharegpt |
| 2026-08-06 | fp8-tp2-mtp | 99.1 | 744.4 | 2.55 | committed | +68% c=1 decode, +41% agg @ c=16 vs baseline; MTP drafter works well on random + sharegpt |
