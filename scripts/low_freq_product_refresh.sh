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
log_path="$repo_root/results/automation_logs/low_freq_product_refresh.log"
trade_date="$(TZ=America/New_York date +%F)"
dashboard_dir="${DASHBOARD_OUTPUT_DIR:-./results/dashboard/low_freq_product_daily}"
ops_status_path="${OPS_STATUS_OUTPUT_PATH:-./results/automation_logs/ops_status_low_freq_product.json}"
live_mode_override_output_path="${LIVE_MODE_OVERRIDE_OUTPUT_PATH:-./results/automation_logs/live_mode_override_low_freq_product.json}"

actions=(
  "$repo_root/scripts/compare_live_paths_daily.sh"
  "$repo_root/scripts/go_live_pack_daily.sh"
)

{
  printf '
[%s] low_freq_product_refresh start
' "$(date -u +%FT%TZ)"
  printf 'ops_env_path=%s
' "$ops_env_path"
  printf 'trade_date=%s
' "$trade_date"
  printf 'dashboard_dir=%s
' "$dashboard_dir"
  printf 'ops_status_path=%s
' "$ops_status_path"
  printf 'live_mode_override_output_path=%s
' "$live_mode_override_output_path"
} >> "$log_path"

for action in "${actions[@]}"; do
  "$action" >> "$log_path" 2>&1

done

"$PYTHON_BIN" -m cli.main ops-status   --output-path "$ops_status_path"   >> "$log_path" 2>&1

"$PYTHON_BIN" -m cli.main live-mode-override   --ops-status-path "$ops_status_path"   --output-path "$live_mode_override_output_path"   >> "$log_path" 2>&1

"$PYTHON_BIN" -m cli.main dashboard   --output-dir "$dashboard_dir"   --live-smoke-result-path "$LIVE_SMOKE_RESULT_PATH"   --batch-summary-path "$BATCH_SUMMARY_PATH"   --go-live-package-path "$GO_LIVE_PACKAGE_DIR/go_live_package.json"   --ops-status-path "$ops_status_path"   --live-path-regression-path "$LIVE_PATH_REGRESSION_DIR/live_path_regression.json"   >> "$log_path" 2>&1
