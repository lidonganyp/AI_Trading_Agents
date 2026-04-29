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
  exit 1
fi
export OPS_ENV_PATH="$ops_env_path"
set -a
source "$ops_env_path"
set +a

start_date="${2:-2026-02-17}"
end_date="${3:-2026-04-01}"
output_dir="${4:-./results/learning/low_freq_product_bootstrap_$(echo "$start_date" | tr -d -)_$(echo "$end_date" | tr -d -)}"
mkdir -p "$repo_root/results/automation_logs"
log_path="$repo_root/results/automation_logs/low_freq_product_learning_bootstrap.log"

{
  printf '
[%s] low_freq_product_learning_bootstrap start
' "$(date -u +%FT%TZ)"
  printf 'ops_env_path=%s
' "$ops_env_path"
  printf 'start_date=%s
' "$start_date"
  printf 'end_date=%s
' "$end_date"
  printf 'output_dir=%s
' "$output_dir"
  printf 'experience_db_path=%s
' "${TRADINGAGENTS_EXPERIENCE_DB_PATH:-}"
  printf 'meta_model_path=%s
' "${TRADINGAGENTS_META_MODEL_PATH:-}"
} >> "$log_path"

"$PYTHON_BIN" -m cli.main learning-bootstrap-batches   --tickers "$TICKERS"   --analysts "$ANALYSTS"   --start-date "$start_date"   --end-date "$end_date"   --output-dir "$output_dir"   --strategy-profile-path "$TRADINGAGENTS_STRATEGY_PROFILE_PATH"   --batch-days 14   --signal-timeout 180   --signal-max-concurrency 4   --pipeline-prefetch-workers 4   --minimum-sample-count 20   --horizons 3,5,10   >> "$log_path" 2>&1
