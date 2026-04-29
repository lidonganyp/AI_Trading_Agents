#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
source "$repo_root/scripts/common_python.sh"
PYTHON_BIN="$(resolve_python_bin)"

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 <job_dir> [poll_seconds]" >&2
  exit 1
fi

job_dir="$1"
poll_seconds="${2:-600}"
status_file="$job_dir/status.json"
log_file="$job_dir/monitor.log"

if [[ ! -f "$status_file" ]]; then
  echo "status file not found: $status_file" >&2
  exit 1
fi

log() {
  local ts
  ts="$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
  echo "[$ts] $*" | tee -a "$log_file"
}

log "monitor_started job_dir=$job_dir poll_seconds=$poll_seconds"

while true; do
  state="$("$PYTHON_BIN" - <<'PY' "$status_file"
import json, sys
payload=json.load(open(sys.argv[1], "r", encoding="utf-8"))
print(payload.get("state","unknown"))
PY
)"
  updated_at="$("$PYTHON_BIN" - <<'PY' "$status_file"
import json, sys
payload=json.load(open(sys.argv[1], "r", encoding="utf-8"))
print(payload.get("updated_at_utc",""))
PY
)"
  result_path="$("$PYTHON_BIN" - <<'PY' "$status_file"
import json, sys
payload=json.load(open(sys.argv[1], "r", encoding="utf-8"))
print(payload.get("result_path",""))
PY
)"

  log "state=$state updated_at=$updated_at"

  if [[ "$state" == "completed" || "$state" == "failed" ]]; then
    if [[ -n "$result_path" && -f "$PWD/$result_path" ]]; then
      "$PYTHON_BIN" - <<'PY' "$PWD/$result_path" | tee -a "$log_file"
import json, sys
payload=json.load(open(sys.argv[1], "r", encoding="utf-8"))
summary=payload.get("summary", {})
print(
    "summary "
    f"comparable={summary.get('comparable_cases')} "
    f"exact={summary.get('exact_rating_agreement_rate')} "
    f"direction={summary.get('direction_agreement_rate')} "
    f"full_errors={summary.get('full_errors')} "
    f"fast_errors={summary.get('fast_errors')} "
    f"full_timeouts={summary.get('full_timeouts')} "
    f"fast_timeouts={summary.get('fast_timeouts')}"
)
PY
    fi
    log "monitor_finished state=$state"
    exit 0
  fi

  sleep "$poll_seconds"
done
