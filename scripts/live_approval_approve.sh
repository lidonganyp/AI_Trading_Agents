#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage:
  live_approval_approve.sh [live_smoke_result_path] [notes]

Defaults:
  live_smoke_result_path -> ./live_runs/latest/live_smoke_result.json
  notes -> operator_approved_pending_request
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
notes="${2:-operator_approved_pending_request}"

{
  printf '
[%s] live_approval_approve start
' "$(date -u +%FT%TZ)"
  printf 'live_smoke_result_path=%s
' "$live_smoke_result_path"
  printf 'notes=%s
' "$notes"
} >> "$log_path"

"$PYTHON_BIN" -m cli.main live-approval-approve   --live-smoke-result-path "$live_smoke_result_path"   --notes "$notes"   >> "$log_path" 2>&1
