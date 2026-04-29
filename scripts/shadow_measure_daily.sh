#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <output_dir> <generated_at> [trade_date] [measured_at]" >&2
  exit 1
fi

output_dir="$1"
generated_at="$2"
trade_date="${3:-$(date +%F)}"
measured_at="${4:-${trade_date}T09:31:00Z}"

cd "$(dirname "$0")/.."
source "$(pwd)/scripts/common_python.sh"
PYTHON_BIN="$(resolve_python_bin)"
"$PYTHON_BIN" -m cli.main shadow-cycle \
  --output-dir "$output_dir" \
  --trade-date "$trade_date" \
  --generated-at "$generated_at" \
  --measured-at "$measured_at"
