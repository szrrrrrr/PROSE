#!/usr/bin/env bash
# Verified PROSE GSM8K main-experiment parameters.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROSE_ROOT="${PROSE_ROOT:-$(cd "$SCRIPT_DIR/../../.." && pwd)}"
MODEL_ROOT="${MODEL_ROOT:-$PROSE_ROOT/artifacts/local/models}"
DATA_ROOT="${DATA_ROOT:-$PROSE_ROOT/artifacts/local/data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROSE_ROOT/outputs}"
BASE_MODEL="${BASE_MODEL:-${BASE_MODEL_PATH:-$MODEL_ROOT/Qwen2.5-3B-Instruct}}"
TRAIN_FILE="${TRAIN_FILE:-$DATA_ROOT/sft_gsm8k500_alpaca500_qwen/train.parquet}"
VAL_FILE="${VAL_FILE:-$DATA_ROOT/sft_gsm8k500_alpaca500_qwen/val.parquet}"
OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/main/gsm8k/training}"
TORCHRUN_BIN="${TORCHRUN_BIN:-${PROSE_TORCHRUN:-torchrun}}"

export PYTHONPATH="$PROSE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$PROSE_ROOT"

command=(
  "$TORCHRUN_BIN" --standalone --nnodes=1 --nproc_per_node=2
  -m prose.training.train_lora
  --base-model "$BASE_MODEL"
  --train-file "$TRAIN_FILE"
  --validation-file "$VAL_FILE"
  --output-dir "$OUTPUT_DIR"
  --prompt-key prompt
  --response-key response
  --max-length 1536
  --epochs 5
  --per-device-batch-size 1
  --gradient-accumulation-steps 4
  --learning-rate 1e-4
  --warmup-ratio 0.1
  --weight-decay 0.01
  --lora-r 32
  --lora-alpha 64
  --lora-dropout 0
  --target-modules all-linear
  --save-steps 625
  --seed 1
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi
if [[ -e "$OUTPUT_DIR" && "${ALLOW_EXISTING_OUTPUT:-0}" != "1" ]]; then
  printf 'ERROR: output directory already exists: %s\n' "$OUTPUT_DIR" >&2
  exit 1
fi
exec "${command[@]}"
