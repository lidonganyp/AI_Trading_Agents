#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
default_ops_env="$repo_root/scripts/ops_low_freq_commercial_mainline.env"
if [[ ! -f "$default_ops_env" ]]; then
  default_ops_env="$repo_root/scripts/ops_low_freq_commercial.env"
fi
ops_env_path="${1:-$default_ops_env}"
if [[ ! -f "$ops_env_path" ]]; then
  echo "ops env not found: $ops_env_path" >&2
  echo "Generate it with `python -m cli.main low-freq-mainline` or create it from scripts/ops_low_freq_commercial.env.example first." >&2
  exit 1
fi

cycle_script="$repo_root/scripts/low_freq_product_mainline_cycle.sh"

tmpfile="$(mktemp)"
cleanup() {
  rm -f "$tmpfile"
}
trap cleanup EXIT

cat > "$tmpfile" <<EOF
CRON_TZ=America/New_York
OPS_ENV_PATH=$ops_env_path
25 9 * * 1-5 $cycle_script $ops_env_path advance
35 9 * * 1-5 $cycle_script $ops_env_path advance
45 9 * * 1-5 $cycle_script $ops_env_path advance
50 9 * * 1-5 $cycle_script $ops_env_path advance
55 9 * * 1-5 $cycle_script $ops_env_path advance
EOF

crontab "$tmpfile"
echo "Installed low-frequency product cron:"
cat "$tmpfile"
