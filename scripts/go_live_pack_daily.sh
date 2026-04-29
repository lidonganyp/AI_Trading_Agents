#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

source "$repo_root/scripts/common_python.sh"
ops_env_path="${OPS_ENV_PATH:-$repo_root/scripts/ops_daily.env}"
set -a
source "$ops_env_path"
set +a
PYTHON_BIN="$(resolve_python_bin)"

mkdir -p "$repo_root/results/automation_logs"
ops_status_output_path="${OPS_STATUS_OUTPUT_PATH:-$repo_root/results/automation_logs/ops_status.json}"
live_mode_override_output_path="${LIVE_MODE_OVERRIDE_OUTPUT_PATH:-$repo_root/results/automation_logs/live_mode_override.json}"
product_checklist_sync_script="$repo_root/scripts/sync_low_freq_product_checklist.sh"

resolve_repo_path() {
  local raw_path="$1"
  if [[ -z "${raw_path:-}" ]]; then
    return 1
  fi
  if [[ "$raw_path" = /* ]]; then
    printf '%s\n' "$raw_path"
  else
    printf '%s\n' "$repo_root/${raw_path#./}"
  fi
}

latest_batch_summary="$(resolve_repo_path "${BATCH_SUMMARY_PATH:-}" || true)"
if [[ -z "${latest_batch_summary:-}" || ! -f "${latest_batch_summary:-}" ]]; then
  latest_batch_summary="$(find "$repo_root/paper_runs" -type f -name 'batch_summary.json' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n1 | cut -d' ' -f2-)"
fi
if [[ -z "${latest_batch_summary:-}" ]]; then
  echo "No batch_summary.json found under paper_runs/" >&2
  exit 1
fi

latest_live_smoke="$(resolve_repo_path "${LIVE_SMOKE_RESULT_PATH:-}" || true)"
if [[ -z "${latest_live_smoke:-}" ]]; then
  latest_live_smoke="$(find "$repo_root/live_runs" -type f -name 'live_smoke_result.json' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n1 | cut -d' ' -f2-)"
fi
shadow_db_path="${repo_root}/${SHADOW_OUTPUT_DIR#./}/shadow.db"
live_path_regression_path="${repo_root}/${LIVE_PATH_REGRESSION_DIR#./}/live_path_regression.json"
checklist_path="${repo_root}/${CHECKLIST_PATH#./}"

args=(
  "$PYTHON_BIN" -m cli.main go-live-pack
  --batch-summary-path "$latest_batch_summary"
  --shadow-db-path "$shadow_db_path"
  --shadow-recent-days "$RECENT_DAYS"
  --compare-live-regression-path "$live_path_regression_path"
  --output-dir "$GO_LIVE_PACKAGE_DIR"
)

if [[ -n "${latest_live_smoke:-}" ]]; then
  args+=(--live-smoke-result-path "$latest_live_smoke")
fi
if [[ -f "$checklist_path" ]]; then
  args+=(--checklist-path "$checklist_path")
fi

if [[ -n "${LOW_FREQ_PRODUCT_CONTROLS_PATH:-}" && -x "$product_checklist_sync_script" ]]; then
  "$product_checklist_sync_script" "$ops_env_path" >> "$repo_root/results/automation_logs/go_live_pack.log" 2>&1
fi

{
  printf '\n[%s] go_live_pack_daily start\n' "$(date -u +%FT%TZ)"
  printf 'batch_summary_path=%s\n' "$latest_batch_summary"
  printf 'live_smoke_result_path=%s\n' "${latest_live_smoke:-}"
  printf 'checklist_path=%s\n' "$checklist_path"
} >> "$repo_root/results/automation_logs/go_live_pack.log"

"${args[@]}" >> "$repo_root/results/automation_logs/go_live_pack.log" 2>&1

"$PYTHON_BIN" -m cli.main ops-status \
  --output-path "$ops_status_output_path" \
  >> "$repo_root/results/automation_logs/go_live_pack.log" 2>&1

"$PYTHON_BIN" -m cli.main live-mode-override \
  --ops-status-path "$ops_status_output_path" \
  --output-path "$live_mode_override_output_path" \
  >> "$repo_root/results/automation_logs/go_live_pack.log" 2>&1
