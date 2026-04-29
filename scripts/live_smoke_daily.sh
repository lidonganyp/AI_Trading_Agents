#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

source "$repo_root/scripts/common_python.sh"
ops_env_path="${OPS_ENV_PATH:-$repo_root/scripts/ops_daily.env}"
set -a
source "$ops_env_path"
set +a
PYTHON_BIN="$(resolve_python_bin)"

trade_date="$(TZ=America/New_York date +%F)"
output_dir_default="./live_runs/daily"

resolve_repo_path() {
  local raw_path="$1"
  if [[ -z "${raw_path:-}" ]]; then
    return 1
  fi
  if [[ "$raw_path" = /* ]]; then
    printf '%s\n' "$raw_path"
  else
    printf '%s\n' "$repo_root/${raw_path#./}"
  fi
}

latest_go_live_report="$(resolve_repo_path "${GO_LIVE_PACKAGE_DIR:-$output_dir_default}/live_readiness_report.json" || true)"
live_output_dir="${LIVE_SMOKE_OUTPUT_DIR:-}"
if [[ -z "${live_output_dir:-}" && -n "${LIVE_SMOKE_RESULT_PATH:-}" ]]; then
  live_output_dir="$(dirname "${LIVE_SMOKE_RESULT_PATH}")"
fi
live_output_dir="${live_output_dir:-$output_dir_default}"

mkdir -p "$repo_root/results/automation_logs"

args=(
  "$PYTHON_BIN" -m cli.main live-smoke
  --tickers "${TICKERS}"
  --analysts "${ANALYSTS}"
  --trade-date "${trade_date}"
  --output-dir "${live_output_dir}"
)

if [[ -f "${latest_go_live_report:-}" ]]; then
  args+=(--readiness-report-path "${latest_go_live_report}")
fi

{
  printf '\n[%s] live_smoke_daily start\n' "$(date -u +%FT%TZ)"
  printf 'trade_date=%s\n' "$trade_date"
  printf 'output_dir=%s\n' "$live_output_dir"
  printf 'strategy_profile_path=%s\n' "${TRADINGAGENTS_STRATEGY_PROFILE_PATH:-}"
  printf 'experience_db_path=%s\n' "${TRADINGAGENTS_EXPERIENCE_DB_PATH:-}"
  printf 'meta_model_path=%s\n' "${TRADINGAGENTS_META_MODEL_PATH:-}"
  printf 'challenger_meta_model_path=%s\n' "${TRADINGAGENTS_CHALLENGER_META_MODEL_PATH:-}"
  printf 'readiness_report_path=%s\n' "${latest_go_live_report:-}"
} >> "$repo_root/results/automation_logs/live_smoke.log"

"${args[@]}" >> "$repo_root/results/automation_logs/live_smoke.log" 2>&1
