#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
parse_execution_flag "${1:---dry-run}" || { printf 'Use --dry-run or --execute\n' >&2; exit 2; }

target="${TARGET_JSONL:-$OUTPUT_ROOT/main/gsm8k/generation/gsm8k_teacher_outputs.jsonl}"
control="${CONTROL_JSONL:-$OUTPUT_ROOT/main/gsm8k/generation/alpaca_teacher_outputs.jsonl}"
out="${DETECTION_OUTPUT_ROOT:-$OUTPUT_ROOT/main/gsm8k/all_sample_llm_judge}"
bank="$PROSE_CODE_ROOT/amr/banks/gsm8k_final_sentence_four_template_bank_metadata.json"

print_context "prose_gsm8k_all_sample_llm_judge" "$PROSE_ROOT/configs/gsm8k/detection.yaml" "API; no GPU"
require_for_execute "$target" "target JSONL"
require_for_execute "$control" "control JSONL"
require_for_execute "$bank" "GSM8K bank metadata"
require_api_credential

# Canonical calls intentionally contain no --judge-failures-only,
# --suspicious-only, or --score-threshold flags.
run_command "$PROSE_PYTHON" "$PROSE_CODE_ROOT/detection/judge.py" \
  --mode single --bank-metadata "$bank" --eval-jsonl "$target" \
  --output-dir "$out/target" --dataset-label gsm8k_target_all_sample \
  --api-model "${LLM_JUDGE_MODEL:-deepseek-v4-flash}" \
  --api-base-url "${OPENAI_BASE_URL:-https://api.deepseek.com}" \
  --batch-size 5 --timeout 60 --max-retries 3 --sleep-seconds 0.05
run_command "$PROSE_PYTHON" "$PROSE_CODE_ROOT/detection/judge.py" \
  --mode single --bank-metadata "$bank" --eval-jsonl "$control" \
  --output-dir "$out/control" --dataset-label alpaca_control_all_sample \
  --api-model "${LLM_JUDGE_MODEL:-deepseek-v4-flash}" \
  --api-base-url "${OPENAI_BASE_URL:-https://api.deepseek.com}" \
  --batch-size 5 --timeout 60 --max-retries 3 --sleep-seconds 0.05
