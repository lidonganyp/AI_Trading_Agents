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

mkdir -p "$repo_root/results/automation_logs"

{
  printf '\n[%s] shadow_capture_cron start\n' "$(date -u +%FT%TZ)"
  printf 'trade_date=%s\n' "$trade_date"
  printf 'output_dir=%s\n' "$OUTPUT_DIR"
  printf 'strategy_profile_path=%s\n' "${TRADINGAGENTS_STRATEGY_PROFILE_PATH:-}"
  printf 'experience_db_path=%s\n' "${TRADINGAGENTS_EXPERIENCE_DB_PATH:-}"
  printf 'meta_model_path=%s\n' "${TRADINGAGENTS_META_MODEL_PATH:-}"
  printf 'challenger_meta_model_path=%s\n' "${TRADINGAGENTS_CHALLENGER_META_MODEL_PATH:-}"
  printf 'adaptive_universe=%s\n' "${TRADINGAGENTS_ADAPTIVE_UNIVERSE:-}"
  printf 'adaptive_universe_file=%s\n' "${TRADINGAGENTS_ADAPTIVE_UNIVERSE_FILE:-}"
  printf 'adaptive_universe_target_size=%s\n' "${TRADINGAGENTS_ADAPTIVE_UNIVERSE_TARGET_SIZE:-}"
  printf 'signal_mode=%s\n' "${SHADOW_SIGNAL_MODE:-hybrid}"
} >> "$repo_root/results/automation_logs/shadow_capture.log"

bash "$repo_root/scripts/shadow_sample_daily.sh" capture \
  "$TICKERS" \
  "$OUTPUT_DIR" \
  "$ANALYSTS" \
  "$trade_date" \
  "${SHADOW_SIGNAL_MODE:-hybrid}" \
  >> "$repo_root/results/automation_logs/shadow_capture.log" 2>&1

capture_result_path="$repo_root/${OUTPUT_DIR#./}/shadow_capture_result.json"
if [[ ! -f "$capture_result_path" ]]; then
  echo "shadow_capture_result.json not found: $capture_result_path" >&2
  exit 1
fi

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

echo "$generated_at" > "$repo_root/${OUTPUT_DIR#./}/latest_generated_at.txt"
