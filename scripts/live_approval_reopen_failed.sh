#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  live_approval_reopen_failed.sh [live_smoke_result_path] [retry_tickers_csv] [notes]

Defaults:
  live_smoke_result_path -> ./live_runs/latest/live_smoke_result.json
  retry_tickers_csv -> keep all original orders
  notes -> reopened_after_submission_failure
EOF
  exit 0
fi

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"
source "$repo_root/scripts/common_python.sh"
PYTHON_BIN="$(resolve_python_bin)"

mkdir -p "$repo_root/results/automation_logs"
log_path="$repo_root/results/automation_logs/live_approval_recovery.log"

live_smoke_result_path="${1:-${LIVE_SMOKE_RESULT_PATH:-$repo_root/live_runs/latest/live_smoke_result.json}}"
retry_tickers="${2:-}"
notes="${3:-reopened_after_submission_failure}"

args=(
  "$PYTHON_BIN" -m cli.main live-approval-reopen-failed
  --live-smoke-result-path "$live_smoke_result_path"
  --notes "$notes"
)

if [[ -n "$retry_tickers" ]]; then
  args+=(--retry-tickers "$retry_tickers")
fi

{
  printf '
[%s] live_approval_reopen_failed start
' "$(date -u +%FT%TZ)"
  printf 'live_smoke_result_path=%s
' "$live_smoke_result_path"
  printf 'retry_tickers=%s
' "$retry_tickers"
  printf 'notes=%s
' "$notes"
} >> "$log_path"

"${args[@]}" >> "$log_path" 2>&1
