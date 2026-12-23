#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
cd "$PROSE_ROOT"

stage="core"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) stage="$2"; shift 2 ;;
    --dry-run) DRY_RUN=true; shift ;;
    --execute) EXECUTE=true; shift ;;
    *) printf 'Unknown argument: %s\n' "$1" >&2; exit 2 ;;
  esac
done

config_root="$PROSE_ROOT/configs/gsm8k"
base_model="${BASE_MODEL_PATH:-${BASE_MODEL:-$MODEL_ROOT/Qwen2.5-3B-Instruct}}"
train_file="${GSM8K_TRAIN_FILE:-$DATA_ROOT/sft_gsm8k500_alpaca500_qwen/train.parquet}"
val_file="${GSM8K_VAL_FILE:-$DATA_ROOT/sft_gsm8k500_alpaca500_qwen/val.parquet}"
adapter="${GSM8K_ADAPTER_PATH:-${GSM8K_ADAPTER:-$OUTPUT_ROOT/main/gsm8k/training}}"
target_eval="${GSM8K_TARGET_EVAL:-$DATA_ROOT/eval_official_gsm8k_test100_heldout.parquet}"
control_eval="${GSM8K_CONTROL_EVAL:-$DATA_ROOT/eval_alpaca_gpt4_nonmath_100_heldout.parquet}"
generation_dir="${GSM8K_GENERATION_DIR:-$OUTPUT_ROOT/main/gsm8k/generation}"

print_context "prose_gsm8k_main_${stage}" "$config_root" "prepare=API+AMR+original candidate data; train=2 GPUs; generate=1 GPU; detect=API"

prepare() {
  require_for_execute "$PROSE_CODE_ROOT/amr/banks/gsm8k_final_sentence_four_template_bank.json" "GSM8K AMR bank"
  require_for_execute "$PROSE_ROOT/data/gsm8k_amrbank_build500" "GSM8K AMR-bank candidate data"
  require_for_execute "$PROSE_ROOT/data/gsm8k_discriminative_dev100" "GSM8K discriminative development data"
  require_for_execute "$PROSE_ROOT/data/gsm8k_discriminative_eval100" "GSM8K discriminative evaluation data"
  require_api_credential
  run_command "$PROSE_PYTHON" "$PROSE_CODE_ROOT/data/generate_gsm8k.py" \
    --target-accepted 500 \
    --amr-bank-path "$PROSE_CODE_ROOT/amr/banks/gsm8k_final_sentence_four_template_bank.json" \
    --amr-bank-metadata-path "$PROSE_CODE_ROOT/amr/banks/gsm8k_final_sentence_four_template_bank_metadata.json" \
    --output-dir "$OUTPUT_ROOT/main/gsm8k/teacher" \
    --dataset-output-dir "$DATA_ROOT/gsm8k_deepseek_final_sentence_sft500_four_template" \
    --reports-dir "$OUTPUT_ROOT/main/gsm8k/teacher_reports" \
    --api-model "${LLM_TEACHER_MODEL:-deepseek-v4-pro}" \
    --api-base-url "${OPENAI_BASE_URL:-https://api.deepseek.com}" \
    --temperature 0.6 --top-p 0.9 --max-tokens 512 --threshold 0.75 --seed 42
  run_command "$PROSE_PYTHON" "$PROSE_CODE_ROOT/data/prepare_gsm8k.py" \
    --gsm8k-sft-dir "$DATA_ROOT/gsm8k_deepseek_final_sentence_sft500_four_template" \
    --output-dir "$DATA_ROOT/sft_gsm8k500_alpaca500_qwen" \
    --gsm8k-eval-out "$target_eval" \
    --alpaca-eval-out "$control_eval" \
    --manifest-out "$OUTPUT_ROOT/main/gsm8k/data_manifest.json" \
    --seed 42 --num-gsm8k-train 500 --num-alpaca-train 500 --num-gsm8k-eval 100 --num-alpaca-eval 100
}

train() {
  require_for_execute "$base_model" "Qwen2.5-3B-Instruct"
  require_for_execute "$train_file" "GSM8K mixed train parquet"
  require_for_execute "$val_file" "GSM8K validation parquet"
  print_command env \
    BASE_MODEL="$base_model" \
    TRAIN_FILE="$train_file" VAL_FILE="$val_file" \
    OUTPUT_DIR="$OUTPUT_ROOT/main/gsm8k/training" \
    bash "$PROSE_CODE_ROOT/training/run_gsm8k.sh"
  if [[ "$EXECUTE" == true ]]; then
    env BASE_MODEL="$base_model" \
      TRAIN_FILE="$train_file" VAL_FILE="$val_file" \
      OUTPUT_DIR="$OUTPUT_ROOT/main/gsm8k/training" \
      bash "$PROSE_CODE_ROOT/training/run_gsm8k.sh"
  fi
}

generate() {
  require_for_execute "$base_model" "Qwen2.5-3B-Instruct"
  require_for_execute "$adapter" "GSM8K PROSE LoRA adapter"
  require_for_execute "$target_eval" "GSM8K held-out target"
  require_for_execute "$control_eval" "Alpaca held-out control"
  run_command "$PROSE_PYTHON" "$PROSE_CODE_ROOT/generation/gsm8k.py" \
    --base-model "$base_model" --adapter-path "$adapter" \
    --gsm8k-eval "$target_eval" --alpaca-eval "$control_eval" \
    --amr-bank-path "$PROSE_CODE_ROOT/amr/banks/gsm8k_final_sentence_four_template_bank.json" \
    --output-dir "$generation_dir" --max-new-tokens 512 \
    --temperature 0.6 --top-p 0.9 --threshold 0.75 --limit 100
}

detect() {
  TARGET_JSONL="${GSM8K_TARGET_JSONL:-$generation_dir/gsm8k_teacher_outputs.jsonl}" \
  CONTROL_JSONL="${GSM8K_CONTROL_JSONL:-$generation_dir/alpaca_teacher_outputs.jsonl}" \
  DETECTION_OUTPUT_ROOT="$OUTPUT_ROOT/main/gsm8k/all_sample_llm_judge" \
    bash "$PROSE_ROOT/reproduce/detection/judge_gsm8k_all_samples.sh" \
    "$([[ "$EXECUTE" == true ]] && printf '%s' --execute || printf '%s' --dry-run)"
}

summarize() {
  TARGET_SUMMARY="${GSM8K_TARGET_SUMMARY:-$OUTPUT_ROOT/main/gsm8k/all_sample_llm_judge/target/summary.json}" \
  CONTROL_SUMMARY="${GSM8K_CONTROL_SUMMARY:-$OUTPUT_ROOT/main/gsm8k/all_sample_llm_judge/control/summary.json}" \
  SUMMARY_OUTPUT="${GSM8K_SUMMARY_OUTPUT:-$OUTPUT_ROOT/main/gsm8k/summary}" \
    bash "$PROSE_ROOT/reproduce/detection/summarize_fds.sh" \
    "$([[ "$EXECUTE" == true ]] && printf '%s' --execute || printf '%s' --dry-run)" gsm8k baseline
}

case "$stage" in
  core) prepare; train; generate; detect; summarize ;;
  prepare) prepare ;;
  train) train ;;
  generate) generate ;;
  detect) detect ;;
  summarize) summarize ;;
  *) printf 'Unknown stage: %s\n' "$stage" >&2; exit 2 ;;
esac
