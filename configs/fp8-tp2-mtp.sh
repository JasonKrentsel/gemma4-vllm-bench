# Config: fp8-tp2-mtp — FP8-block, TP=2 + MTP speculative decoding (official assistant drafter)
MODEL="RedHatAI/gemma-4-31B-it-FP8-block"
TP=2
SPEC_CONFIG='{"method":"mtp","model":"google/gemma-4-31B-it-assistant","num_speculative_tokens":2}'
EXTRA_ENV="NCCL_ALGO=Ring NCCL_PROTO=Simple"
