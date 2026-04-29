#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Usage:
  shadow_sample_daily.sh capture <tickers_csv> <output_dir> [analysts_csv] [trade_date] [signal_mode]
  shadow_sample_daily.sh measure <output_dir> <generated_at> [trade_date] [measured_at]
  shadow_sample_daily.sh summary <output_dir> [recent_days]
  shadow_sample_daily.sh full <tickers_csv> <output_dir> [analysts_csv] [trade_date] [measured_at] [signal_mode]
EOF
  exit 1
}

if [[ $# -lt 1 ]]; then
  usage
fi

mode="$1"
shift

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"
source "$repo_root/scripts/common_python.sh"
PYTHON_BIN="$(resolve_python_bin)"

case "$mode" in
  capture)
    [[ $# -ge 2 ]] || usage
    tickers="$1"
    output_dir="$2"
    analysts="${3:-market,news,fundamentals}"
    trade_date="${4:-$(TZ=America/New_York date +%F)}"
    signal_mode="${5:-${SHADOW_SIGNAL_MODE:-hybrid}}"
    "$PYTHON_BIN" -m cli.main shadow-cycle \
      --tickers "$tickers" \
      --analysts "$analysts" \
      --trade-date "$trade_date" \
      --output-dir "$output_dir" \
      --no-fast \
      --signal-max-concurrency 8 \
      --signal-mode "$signal_mode"
    ;;
  measure)
    [[ $# -ge 2 ]] || usage
    output_dir="$1"
    generated_at="$2"
    trade_date="${3:-$(TZ=America/New_York date +%F)}"
    measured_at="${4:-${trade_date}T09:31:00Z}"
    "$PYTHON_BIN" -m cli.main shadow-cycle \
      --output-dir "$output_dir" \
      --trade-date "$trade_date" \
      --generated-at "$generated_at" \
      --measured-at "$measured_at" \
      --strict-generated-at
    ;;
  summary)
    [[ $# -ge 1 ]] || usage
    output_dir="$1"
    recent_days="${2:-30}"
    "$PYTHON_BIN" -m cli.main shadow-summary \
      --shadow-db-path "${output_dir%/}/shadow.db" \
      --recent-days "$recent_days" \
      --output-path "${output_dir%/}/shadow_summary_recent_${recent_days}d.json"
    ;;
  full)
    [[ $# -ge 2 ]] || usage
    tickers="$1"
    output_dir="$2"
    analysts="${3:-market,news,fundamentals}"
    trade_date="${4:-$(TZ=America/New_York date +%F)}"
    measured_at="${5:-${trade_date}T09:31:00Z}"
    signal_mode="${6:-${SHADOW_SIGNAL_MODE:-hybrid}}"

    "$PYTHON_BIN" -m cli.main shadow-cycle \
      --tickers "$tickers" \
      --analysts "$analysts" \
      --trade-date "$trade_date" \
      --output-dir "$output_dir" \
      --no-fast \
      --signal-max-concurrency 8 \
      --signal-mode "$signal_mode"

    capture_result_path="${output_dir%/}/shadow_capture_result.json"
    generated_at="$("$PYTHON_BIN" - <<'PY' "$capture_result_path"
import json
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if payload.get("status") != "ok":
    raise SystemExit(f"capture_status={payload.get('status')}")
print(payload.get("generated_at", "").strip())
PY
)"
    if [[ -z "${generated_at:-}" ]]; then
      echo "generated_at missing in $capture_result_path" >&2
      exit 1
    fi
    "$PYTHON_BIN" -m cli.main shadow-cycle \
      --output-dir "$output_dir" \
      --trade-date "$trade_date" \
      --generated-at "$generated_at" \
      --measured-at "$measured_at" \
      --strict-generated-at

    "$PYTHON_BIN" -m cli.main shadow-summary \
      --shadow-db-path "${output_dir%/}/shadow.db" \
      --recent-days 30 \
      --output-path "${output_dir%/}/shadow_summary_recent_30d.json"
    ;;
  *)
    usage
    ;;
esac
