#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"
parse_execution_flag "${1:---dry-run}" || { printf 'Use --dry-run or --execute\n' >&2; exit 2; }
domain="${2:-gsm8k}"
condition="${3:-baseline}"
target="${TARGET_SUMMARY:-$OUTPUT_ROOT/main/$domain/all_sample_llm_judge/target/summary.json}"
control="${CONTROL_SUMMARY:-$OUTPUT_ROOT/main/$domain/all_sample_llm_judge/control/summary.json}"
output="${SUMMARY_OUTPUT:-$OUTPUT_ROOT/main/$domain/summary}"
print_context "prose_${domain}_${condition}_fds_summary" "$PROSE_ROOT/configs/$domain/detection.yaml" "CPU only"
require_for_execute "$target" "target Judge summary"
require_for_execute "$control" "control Judge summary"
run_command "$PROSE_PYTHON" "$PROSE_CODE_ROOT/detection/summarize.py" \
  --domain "$domain" --condition "$condition" \
  --target-summary "$target" --control-summary "$control" --output-prefix "$output"

