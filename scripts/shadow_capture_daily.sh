#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <tickers_csv> <output_dir> [analysts_csv] [trade_date] [signal_mode]" >&2
  exit 1
fi

tickers="$1"
output_dir="$2"
analysts="${3:-market,news,fundamentals}"
trade_date="${4:-$(date +%F)}"
signal_mode="${5:-${SHADOW_SIGNAL_MODE:-hybrid}}"

cd "$(dirname "$0")/.."
source "$(pwd)/scripts/common_python.sh"
PYTHON_BIN="$(resolve_python_bin)"
"$PYTHON_BIN" -m cli.main shadow-cycle \
  --tickers "$tickers" \
  --analysts "$analysts" \
  --trade-date "$trade_date" \
  --output-dir "$output_dir" \
  --no-fast \
  --signal-max-concurrency 8 \
  --signal-mode "$signal_mode"
