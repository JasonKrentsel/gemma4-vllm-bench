# Config: fp8-tp2-ngram — FP8-block, TP=2 + ngram speculative decoding (model-agnostic fallback)
MODEL="RedHatAI/gemma-4-31B-it-FP8-block"
TP=2
SPEC_CONFIG='{"method":"ngram","num_speculative_tokens":4,"prompt_lookup_min":2,"prompt_lookup_max":5}'
EXTRA_ENV="NCCL_ALGO=Ring NCCL_PROTO=Simple"
