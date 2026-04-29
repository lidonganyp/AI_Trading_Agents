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
if [[ -f "$ops_env_path" ]]; then
  export OPS_ENV_PATH="$ops_env_path"
  set -a
  source "$ops_env_path"
  set +a
fi

controls_path="${LOW_FREQ_PRODUCT_CONTROLS_PATH:-./scripts/ops_low_freq_product_controls.json}"
checklist_path="${CHECKLIST_PATH:-./live_runs/low_freq_product_daily/live_checklist.json}"
report_path="${LOW_FREQ_PRODUCT_CHECKLIST_STATUS_PATH:-./results/automation_logs/low_freq_product_checklist_status.json}"

mkdir -p "$repo_root/results/automation_logs"
log_path="$repo_root/results/automation_logs/low_freq_product_checklist_sync.log"

{
  printf '
[%s] low_freq_product_checklist_sync start
' "$(date -u +%FT%TZ)"
  printf 'ops_env_path=%s
' "$ops_env_path"
  printf 'controls_path=%s
' "$controls_path"
  printf 'checklist_path=%s
' "$checklist_path"
  printf 'report_path=%s
' "$report_path"
} >> "$log_path"

"$PYTHON_BIN" - <<'PYTHON_EOF' "$repo_root" "$controls_path" "$checklist_path" "$report_path" >> "$log_path" 2>&1
import json
import sys
from tradingagents.live.product_controls import sync_checklist_with_product_controls

result = sync_checklist_with_product_controls(
    repo_root=sys.argv[1],
    controls_path=sys.argv[2],
    checklist_path=sys.argv[3],
    report_path=sys.argv[4],
)
print(json.dumps(result, indent=2, sort_keys=True))
PYTHON_EOF
