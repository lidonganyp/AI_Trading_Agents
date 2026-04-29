#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"
source "$repo_root/scripts/common_python.sh"
PYTHON_BIN="$(resolve_python_bin)"

default_ops_env="$repo_root/scripts/ops_low_freq_commercial_mainline.env"
if [[ ! -f "$default_ops_env" ]]; then
  default_ops_env="$repo_root/scripts/ops_low_freq_commercial.env"
fi
ops_env_path="${1:-${OPS_ENV_PATH:-$default_ops_env}}"
if [[ ! -f "$ops_env_path" ]]; then
  echo "ops env not found: $ops_env_path" >&2
  echo "Generate it with `python -m cli.main low-freq-mainline` or create it from scripts/ops_low_freq_commercial.env.example first." >&2
  exit 1
fi
export OPS_ENV_PATH="$ops_env_path"
set -a
source "$ops_env_path"
set +a

mkdir -p "$repo_root/results/automation_logs"
log_path="$repo_root/results/automation_logs/low_freq_product_live_smoke.log"
trade_date="$(TZ=America/New_York date +%F)"
readiness_report_path="${GO_LIVE_PACKAGE_DIR%/}/live_readiness_report.json"
args=(
  "$PYTHON_BIN" -m cli.main live-smoke
  --tickers "$TICKERS"
  --analysts "$ANALYSTS"
  --trade-date "$trade_date"
  --output-dir "$LIVE_SMOKE_OUTPUT_DIR"
  --strategy-profile-path "$TRADINGAGENTS_STRATEGY_PROFILE_PATH"
)
if [[ -f "$readiness_report_path" ]]; then
  args+=(--readiness-report-path "$readiness_report_path")
fi
{
  printf '
[%s] low_freq_product_live_smoke start
' "$(date -u +%FT%TZ)"
  printf 'ops_env_path=%s
' "$ops_env_path"
  printf 'trade_date=%s
' "$trade_date"
  printf 'output_dir=%s
' "$LIVE_SMOKE_OUTPUT_DIR"
  printf 'readiness_report_path=%s
' "$readiness_report_path"
  printf 'strategy_profile_path=%s
' "$TRADINGAGENTS_STRATEGY_PROFILE_PATH"
} >> "$log_path"
"${args[@]}" >> "$log_path" 2>&1
