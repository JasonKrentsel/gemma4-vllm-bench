# Config: fp8-tp1-mtp — FP8-block, single GPU + MTP speculative decoding
MODEL="RedHatAI/gemma-4-31B-it-FP8-block"
TP=1
SPEC_CONFIG='{"method":"mtp","model":"google/gemma-4-31B-it-assistant","num_speculative_tokens":2}'
EXTRA_ENV=""
