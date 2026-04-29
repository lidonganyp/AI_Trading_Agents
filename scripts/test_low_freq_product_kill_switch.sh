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

output_path="${LOW_FREQ_PRODUCT_KILL_SWITCH_TEST_PATH:-./results/automation_logs/low_freq_product_kill_switch_test.json}"
mkdir -p "$repo_root/results/automation_logs"
log_path="$repo_root/results/automation_logs/low_freq_product_kill_switch_test.log"
trade_date="$(TZ=America/New_York date +%F)"

tmp_dir="$(mktemp -d)"
cleanup() {
  rm -rf "$tmp_dir"
}
trap cleanup EXIT

tmp_ops_status="$tmp_dir/ops_status.json"
tmp_override="$tmp_dir/live_mode_override.json"
cat > "$tmp_ops_status" <<EOF
{
  "trade_date_et": "$trade_date",
  "automation_health": "blocked",
  "blockers": ["learning::manual_kill_switch_test"],
  "warnings": []
}
EOF

{
  printf '
[%s] low_freq_product_kill_switch_test start
' "$(date -u +%FT%TZ)"
  printf 'ops_env_path=%s
' "$ops_env_path"
  printf 'output_path=%s
' "$output_path"
  printf 'trade_date=%s
' "$trade_date"
} >> "$log_path"

"$PYTHON_BIN" -m cli.main live-mode-override   --ops-status-path "$tmp_ops_status"   --output-path "$tmp_override"   >> "$log_path" 2>&1

"$PYTHON_BIN" - <<'PYTHON_EOF' "$tmp_override" "$output_path" "$trade_date" >> "$log_path" 2>&1
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

override_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
trade_date = sys.argv[3]
payload = json.loads(override_path.read_text(encoding='utf-8'))
active = bool(payload.get('active'))
mode = str(payload.get('mode', ''))
blockers = list(payload.get('blockers', []) or [])
if not active:
    raise SystemExit('kill_switch_test expected active override')
if mode != 'force_global_no_action':
    raise SystemExit(f'kill_switch_test expected mode force_global_no_action, got {mode}')
if 'learning::manual_kill_switch_test' not in blockers:
    raise SystemExit(f'kill_switch_test missing blocker, got {blockers}')
report = {
    'status': 'ok',
    'tested_at_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    'trade_date_et': trade_date,
    'verified_active': active,
    'verified_mode': mode,
    'verified_blockers': blockers,
    'override_payload': payload,
    'source_override_path': str(override_path.resolve()),
}
output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding='utf-8')
print(json.dumps(report, indent=2, sort_keys=True))
PYTHON_EOF
