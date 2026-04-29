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
stage="${2:-advance}"
generated_at="${3:-}"
measured_at="${4:-}"
if [[ ! -f "$ops_env_path" ]]; then
  echo "ops env not found: $ops_env_path" >&2
  echo "Generate it with `python -m cli.main low-freq-mainline` or create it from scripts/ops_low_freq_commercial.env.example first." >&2
  exit 1
fi

export OPS_ENV_PATH="$ops_env_path"
set -a
source "$ops_env_path"
set +a
mkdir -p "$repo_root/results/automation_logs"
log_path="$repo_root/results/automation_logs/low_freq_product_mainline_cycle.log"

args=(
  "$PYTHON_BIN" -m cli.main low-freq-mainline-cycle
  --ops-env-path "$ops_env_path"
  --stage "$stage"
)
if [[ -n "$generated_at" ]]; then
  args+=(--generated-at "$generated_at")
fi
if [[ -n "$measured_at" ]]; then
  args+=(--measured-at "$measured_at")
fi

{
  printf '
[%s] low_freq_product_mainline_cycle start
' "$(date -u +%FT%TZ)"
  printf 'ops_env_path=%s
' "$ops_env_path"
  printf 'stage=%s
' "$stage"
  printf 'generated_at=%s
' "$generated_at"
  printf 'measured_at=%s
' "$measured_at"
} >> "$log_path"

"${args[@]}" >> "$log_path" 2>&1
