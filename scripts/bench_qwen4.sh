#!/usr/bin/env bash
# Reproducible Qwen4-35B-A3B benchmark & profile harness for AMDA.
#
# Standardizes forward-looking LLM benchmarks on Qwen4-35B-A3B variants
# (retiring Qwen2.5 / Qwen3.8 for new runs).
#
# Usage:
#   scripts/bench_qwen4.sh [Q8_0|UD-Q4_K_M|UD-IQ4_XS]
#
# Env overrides:
#   LLAMA_BENCH=/path/to/llama-bench
#   LLAMA_COMPLETION=/path/to/llama-completion
#   MODELS_DIR=/root/models
#   AMDA_LIB_DIR=/opt/amda/lib
#   PROMPT_LEN=512 GEN_LEN=128 REPS=3 FA=0 PROFILE=0
set -euo pipefail

VARIANT="${1:-Q8_0}"
MODELS_DIR="${MODELS_DIR:-$PWD/models}"
LLAMA_BENCH="${LLAMA_BENCH:-llama-bench}"
AMDA_LIB_DIR="${AMDA_LIB_DIR:-}"
PROMPT_LEN="${PROMPT_LEN:-512}"
GEN_LEN="${GEN_LEN:-128}"
REPS="${REPS:-3}"
FA="${FA:-0}"
PROFILE="${PROFILE:-0}"

HF_BASE="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main"
mkdir -p "$MODELS_DIR"

download_if_missing() {
  local rel="$1"
  local dst="$MODELS_DIR/$(basename "$rel")"
  if [[ ! -s "$dst" ]]; then
    echo "[bench_qwen4] Downloading $rel -> $dst"
    curl -fSL -o "$dst" "$HF_BASE/$rel"
  fi
}

case "$VARIANT" in
  Q8_0)
    download_if_missing "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
    download_if_missing "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"
    MODEL="$MODELS_DIR/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
    ;;
  UD-Q4_K_M)
    download_if_missing "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    download_if_missing "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
    MODEL="$MODELS_DIR/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    ;;
  UD-IQ4_XS)
    download_if_missing "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    download_if_missing "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
    MODEL="$MODELS_DIR/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    ;;
  *)
    echo "Unknown variant '$VARIANT' (expected Q8_0, UD-Q4_K_M, or UD-IQ4_XS)" >&2
    exit 2
    ;;
esac

RUN_ENV=(AMDA_BACKEND=kfd)
if [[ -n "$AMDA_LIB_DIR" ]]; then
  RUN_ENV+=(LD_LIBRARY_PATH="$AMDA_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}")
fi
if [[ "$PROFILE" == "1" ]]; then
  RUN_ENV+=(AMDA_PROFILE=1)
fi

echo "[bench_qwen4] Running $VARIANT (-p $PROMPT_LEN -n $GEN_LEN -r $REPS -fa $FA)"
env "${RUN_ENV[@]}" "$LLAMA_BENCH" \
  -m "$MODEL" -ngl 99 -fa "$FA" -p "$PROMPT_LEN" -n "$GEN_LEN" -r "$REPS" -o md
