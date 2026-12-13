#!/usr/bin/env bash
set -euo pipefail

PROSE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

load_env_file() {
  local env_file="${1:-$PROSE_ROOT/.env}"
  local line key value
  [[ -f "$env_file" ]] || return 0
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    [[ -z "$line" || "${line:0:1}" == "#" ]] && continue
    [[ "$line" == export\ * ]] && line="${line#export }"
    [[ "$line" == *=* ]] || continue
    key="${line%%=*}"
    value="${line#*=}"
    key="${key%"${key##*[![:space:]]}"}"
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    [[ -v "$key" ]] && continue
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    if [[ ${#value} -ge 2 ]]; then
      if [[ "${value:0:1}" == '"' && "${value: -1}" == '"' ]] ||
         [[ "${value:0:1}" == "'" && "${value: -1}" == "'" ]]; then
        value="${value:1:${#value}-2}"
      fi
    fi
    printf -v "$key" '%s' "$value"
    export "$key"
  done < "$env_file"
}

load_env_file

resolve_repo_path() {
  local value="$1"
  if [[ "$value" = /* ]]; then
    printf '%s\n' "$value"
  else
    printf '%s\n' "$PROSE_ROOT/$value"
  fi
}

MODEL_ROOT="$(resolve_repo_path "${MODEL_ROOT:-artifacts/local/models}")"
DATA_ROOT="$(resolve_repo_path "${DATA_ROOT:-artifacts/local/data}")"
ARTIFACT_ROOT="$(resolve_repo_path "${ARTIFACT_ROOT:-artifacts/local}")"
OUTPUT_ROOT="$(resolve_repo_path "${OUTPUT_ROOT:-outputs}")"
CACHE_ROOT="$(resolve_repo_path "${CACHE_ROOT:-.cache}")"
PROSE_CODE_ROOT="${PROSE_CODE_ROOT:-$PROSE_ROOT/src/prose}"
PROSE_PYTHON="${PROSE_PYTHON:-python}"
PROSE_TORCHRUN="${PROSE_TORCHRUN:-torchrun}"
export PYTHONPATH="$PROSE_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
DRY_RUN=false
EXECUTE=false

parse_execution_flag() {
  case "${1:-}" in
    --dry-run) DRY_RUN=true ;;
    --execute) EXECUTE=true ;;
    "") ;;
    *) return 1 ;;
  esac
}

display_value() {
  local value="$1"
  value="${value//"$MODEL_ROOT"/<MODEL_ROOT>}"
  value="${value//"$DATA_ROOT"/<DATA_ROOT>}"
  value="${value//"$ARTIFACT_ROOT"/<PRIVATE_ASSET_ROOT>}"
  value="${value//"$OUTPUT_ROOT"/<OUTPUT_ROOT>}"
  value="${value//"$CACHE_ROOT"/<CACHE_ROOT>}"
  value="${value//"$PROSE_ROOT"/<REPOSITORY_ROOT>}"
  if [[ -n "${HOME:-}" ]]; then
    value="${value//"$HOME"/<HOME>}"
  fi
  printf '%s\n' "$value"
}

print_command() {
  local arg
  printf 'COMMAND'
  for arg in "$@"; do
    printf ' %q' "$(display_value "$arg")"
  done
  printf '\n'
}

run_command() {
  print_command "$@"
  if [[ "$EXECUTE" == true ]]; then
    "$@"
  fi
  return 0
}

require_for_execute() {
  local path="$1"
  local label="$2"
  if [[ -e "$path" ]]; then
    printf 'FOUND\t%s\t%s\n' "$label" "$(display_value "$path")"
  else
    printf 'MISSING_ASSET\t%s\t%s\n' "$label" "$(display_value "$path")"
    if [[ "$EXECUTE" == true ]]; then
      return 2
    fi
  fi
  return 0
}

require_api_credential() {
  if [[ -n "${DEEPSEEK_API_KEY:-}" ]]; then
    printf 'FOUND\tAPI credential\tconfigured (value hidden)\n'
  else
    printf 'MISSING_ASSET\tAPI credential\tset DEEPSEEK_API_KEY\n'
    if [[ "$EXECUTE" == true ]]; then
      return 2
    fi
  fi
  return 0
}

print_context() {
  local experiment_id="$1"
  local config="$2"
  local resources="$3"
  local status="${4:-RUNNABLE_WITH_EXTERNAL_ASSETS}"
  printf 'EXPERIMENT_ID\t%s\n' "$experiment_id"
  printf 'STATUS\t%s\n' "$status"
  printf 'CONFIG\t%s\n' "$(display_value "$config")"
  printf 'OUTPUT_ROOT\t%s\n' "$(display_value "$OUTPUT_ROOT")"
  printf 'RESOURCES\t%s\n' "$resources"
  printf 'MODE\t%s\n' "$([[ "$EXECUTE" == true ]] && printf execute || printf dry-run)"
}

