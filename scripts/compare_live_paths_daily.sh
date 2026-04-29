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
regression_tickers="${REGRESSION_TICKERS:-$TICKERS}"
mkdir -p "$repo_root/results/automation_logs"

"$PYTHON_BIN" -m cli.main compare-live-paths \
  --tickers "$regression_tickers" \
  --analysts "$ANALYSTS" \
  --trade-date "$trade_date" \
  --output-dir "$LIVE_PATH_REGRESSION_DIR" \
  --timeout 180 \
  >> "$repo_root/results/automation_logs/compare_live_paths.log" 2>&1
