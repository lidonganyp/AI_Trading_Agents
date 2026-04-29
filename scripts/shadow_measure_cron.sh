#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

source "$repo_root/scripts/common_python.sh"
ops_env_path="${OPS_ENV_PATH:-$repo_root/scripts/ops_daily.env}"
set -a
source "$repo_root/scripts/shadow_sample.env"
if [[ -f "$ops_env_path" ]]; then
  source "$ops_env_path"
fi
set +a
PYTHON_BIN="$(resolve_python_bin)"

OUTPUT_DIR="${SHADOW_OUTPUT_DIR:-${OUTPUT_DIR:-./shadow_runs/daily_watchlist}}"

trade_date="$(TZ=America/New_York date +%F)"
generated_at_file="$repo_root/${OUTPUT_DIR#./}/latest_generated_at.txt"
if [[ ! -f "$generated_at_file" ]]; then
  echo "latest_generated_at.txt not found: $generated_at_file" >&2
  exit 1
fi
generated_at="$(cat "$generated_at_file")"
measured_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
generated_trade_date="$("$PYTHON_BIN" - <<'PY' "$generated_at"
import datetime as dt
import sys
from zoneinfo import ZoneInfo

raw = sys.argv[1].strip().replace("Z", "+00:00")
parsed = dt.datetime.fromisoformat(raw)
if parsed.tzinfo is None:
    parsed = parsed.replace(tzinfo=dt.timezone.utc)
print(parsed.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d"))
PY
)"
if [[ "$generated_trade_date" != "$trade_date" ]]; then
  echo "latest_generated_at trade date mismatch: generated_at=$generated_at generated_trade_date=$generated_trade_date trade_date=$trade_date" >&2
  exit 1
fi

mkdir -p "$repo_root/results/automation_logs"

{
  printf '\n[%s] shadow_measure_cron start\n' "$(date -u +%FT%TZ)"
  printf 'trade_date=%s\n' "$trade_date"
  printf 'output_dir=%s\n' "$OUTPUT_DIR"
  printf 'generated_at=%s\n' "$generated_at"
  printf 'recent_days=%s\n' "$RECENT_DAYS"
} >> "$repo_root/results/automation_logs/shadow_measure.log"

bash "$repo_root/scripts/shadow_sample_daily.sh" measure \
  "$OUTPUT_DIR" \
  "$generated_at" \
  "$trade_date" \
  "$measured_at" \
  >> "$repo_root/results/automation_logs/shadow_measure.log" 2>&1

"$PYTHON_BIN" -m cli.main shadow-summary \
  --shadow-db-path "${OUTPUT_DIR%/}/shadow.db" \
  --recent-days "$RECENT_DAYS" \
  --output-path "${OUTPUT_DIR%/}/shadow_summary_recent_${RECENT_DAYS}d.json" \
  >> "$repo_root/results/automation_logs/shadow_measure.log" 2>&1
