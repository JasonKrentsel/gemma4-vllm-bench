# Config: fp8-tp2 — FP8-block, TP=2, Triton attn, no spec decode (baseline)
MODEL="RedHatAI/gemma-4-31B-it-FP8-block"
TP=2
SPEC_CONFIG=""
EXTRA_ENV="NCCL_ALGO=Ring NCCL_PROTO=Simple"
