#!/usr/bin/env bash
# setup_pod.sh — one-shot, idempotent pod setup for the W4A16 benchmark study.
# Run ON the Runpod pod (Ubuntu 24.04, /workspace, python3.12, CUDA 13 torch
# image). Safe to re-run: every step skips work that is already done.
#
#   bash setup_pod.sh
#
# What it does:
#   1. Locks GPU clocks to max (idle clocks gave 6.5x deltas on RTX PRO cards).
#      NOTE: on Runpod containers -lgc is typically permission-denied; the
#      script warns and continues — SM clocks boost under load regardless.
#   2. Creates $REPO_DIR/.venv (bench.sh hardcodes $ROOT/.venv) and
#      pip-installs vllm==0.26.0 + huggingface_hub[cli].
#   3. Applies patches/ from the repo into the venv's vllm site-packages.
#   4. Downloads the model + DFlash drafter (HF_HOME=/workspace/.cache/huggingface).
#   5. Prints a verification checklist.
#
# Repo delivery: the repo is PRIVATE — clone it on the pod with a token BEFORE
# running this script (or the clone step here will fail):
#   git clone https://x-access-token:$GH_TOKEN@github.com/JasonKrentsel/gemma4-vllm-bench.git /workspace/gemma4-vllm-bench
# (embedding the token in the remote also enables run_queue.sh auto-push)

set -euo pipefail

REPO_URL="https://github.com/JasonKrentsel/gemma4-vllm-bench.git"
REPO_DIR="${REPO_DIR:-/workspace/gemma4-vllm-bench}"
VENV="${VENV:-$REPO_DIR/.venv}"  # bench.sh hardcodes $ROOT/.venv — keep the venv inside the repo
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"

MODEL="google/gemma-4-31B-it-qat-w4a16-ct"
DRAFTER="z-lab/gemma-4-31B-it-DFlash"

log() { printf '\n=== %s ===\n' "$*"; }

# ---------------------------------------------------------------- clocks
log "Locking GPU clocks"
if nvidia-smi -pm 1; then
  MAX_GFX=$(nvidia-smi -q -d CLOCK \
    | awk '/Max Clocks/,/^\s*$/ { if ($1=="Graphics") {print $3; exit} }')
  if [[ -n "${MAX_GFX:-}" ]]; then
    nvidia-smi -lgc "$MAX_GFX" || echo "WARN: nvidia-smi -lgc $MAX_GFX failed; continuing with unlocked clocks (benchmark numbers may be noisy)"
  else
    echo "WARN: could not parse max graphics clock; skipping -lgc"
  fi
else
  echo "WARN: nvidia-smi -pm 1 failed (no root?); clocks NOT locked"
fi
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,persistence_mode --format=csv || true

# ---------------------------------------------------------------- repo
log "Repo"
if [[ ! -d "$REPO_DIR/.git" ]]; then
  git clone "$REPO_URL" "$REPO_DIR"
else
  echo "Repo already at $REPO_DIR"
fi

# ---------------------------------------------------------------- venv + vllm
log "Python venv + vLLM 0.26.0"
if [[ ! -f "$VENV/bin/activate" ]]; then
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install --upgrade pip
if ! python -c "import vllm; assert vllm.__version__ == '0.26.0'" 2>/dev/null; then
  pip install vllm==0.26.0 'vllm[bench]' 'huggingface_hub[cli]'
else
  echo "vllm 0.26.0 already installed"
  python -c "import huggingface_hub" 2>/dev/null || pip install 'huggingface_hub[cli]'
fi

# ---------------------------------------------------------------- patches
log "Applying patches to venv site-packages"
SITE_PKGS=$(python -c "import vllm, os; print(os.path.dirname(os.path.dirname(vllm.__file__)))")
echo "site-packages: $SITE_PKGS"
[[ -f "$SITE_PKGS/vllm/v1/attention/backends/triton_attn.py" ]] || {
  echo "FATAL: $SITE_PKGS/vllm/v1/attention/backends/triton_attn.py not found"; exit 1; }

apply_patch() {
  local p="$1"
  local name; name=$(basename "$p")
  # NOTE: do NOT use `git apply` here — SITE_PKGS lives inside the repo clone
  # (.venv/...), so git discovers the surrounding repo and its --check results
  # are unreliable (false "already applied"). Use patch(1) with -d instead.
  if patch -d "$SITE_PKGS" -p1 -R --dry-run < "$p" >/dev/null 2>&1; then
    echo "  $name: already applied, skipping"
  elif patch -d "$SITE_PKGS" -p1 --dry-run < "$p" >/dev/null 2>&1; then
    patch -d "$SITE_PKGS" -p1 < "$p" || { echo "FATAL: patch failed for $name"; exit 1; }
    echo "  $name: applied"
  else
    echo "FATAL: $name does not apply cleanly to installed vllm 0.26.0 — aborting"
    exit 1
  fi
}

# Core spec-decode patch for the DFlash configs; the env-knob patches are
# required only by configs that set the corresponding env vars, but applying
# all of them keeps every config in the repo runnable.
for p in \
  "$REPO_DIR/patches/pr45450-v0260.diff" \
  "$REPO_DIR/patches/triton-tuned-large-head-env.diff" \
  "$REPO_DIR/patches/triton-par-softmax-segments-env.diff" \
  "$REPO_DIR/patches/pr41944-keqv-v0260.diff" \
; do
  [[ -f "$p" ]] && apply_patch "$p" || echo "  WARN: $p missing, skipped"
done

# ---------------------------------------------------------------- models
log "Downloading models (HF_HOME=$HF_HOME)"
# NOTE: huggingface_hub>=1.0 removed `huggingface-cli` — use `hf download`.
# google/gemma-4-31B-it-qat-w4a16-ct is NOT gated (verified 2026-08-06), but
# export HF_TOKEN first if a download ever 401/403s.
hf download "$MODEL"
hf download "$DRAFTER"

# ---------------------------------------------------------------- checklist
cat <<EOF

=== DONE. Verify before benchmarking ===
[ ] Clocks locked:   nvidia-smi --query-gpu=clocks.sm,clocks.max.sm --format=csv
    (sm clock should equal max clock; if not, re-run the -lgc step as root)
[ ] Patches in venv: grep -q decode_query_len $SITE_PKGS/vllm/v1/attention/backends/triton_attn.py && echo pr45450 ok
[ ] Start a config, e.g.:  cd $REPO_DIR && source $VENV/bin/activate && ./configs/w4a16-tp1.sh
[ ] Marlin routing:  server log should show MarlinLinearKernel for the W4A16
    linears (Machete is Hopper-only). For the Triton A/B use
    configs/w4a16-tp1-tritonw4a16.sh (--linear-backend triton).
[ ] NEVER set VLLM_MARLIN_INPUT_DTYPE=fp8 — silent corruption on sm12x (#49546).
[ ] DFlash configs pin the drafter backend via speculative-config
    "attention_backend":"TRITON_ATTN" (#50707); confirm no FLASH_ATTN
    device-assert in the drafter init log.
EOF
