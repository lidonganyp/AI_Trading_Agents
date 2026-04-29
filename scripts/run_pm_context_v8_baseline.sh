#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"

source "$repo_root/scripts/common_python.sh"
PYTHON_BIN="$(resolve_python_bin)"

tickers="${TICKERS:-NVDA,MSFT,AMD,AVGO}"
analysts="${ANALYSTS:-market,news,fundamentals}"
start_date="${START_DATE:-2026-02-16}"
end_date="${END_DATE:-2026-04-02}"
output_dir="${OUTPUT_DIR:-./paper_runs/pm_context_v8_working_baseline}"
profile_path="${STRATEGY_PROFILE_PATH:-./results/strategy_profiles/pm_context_v8_working_baseline.json}"
report_path="${REPORT_PATH:-./results/attribution/pm_context_v8_working_baseline_external_candidates.json}"
learning_dir="${LEARNING_DIR:-./results/learning/v8_working_baseline}"
experience_db_path="${TRADINGAGENTS_EXPERIENCE_DB_PATH:-$learning_dir/experience.db}"
meta_model_path="${TRADINGAGENTS_META_MODEL_PATH:-$learning_dir/meta_model.json}"
challenger_model_path="${TRADINGAGENTS_CHALLENGER_META_MODEL_PATH:-$learning_dir/meta_model_challenger.json}"

paper_batch_cmd=(
  "$PYTHON_BIN" -m cli.main paper-batch
  --tickers "$tickers"
  --analysts "$analysts"
  --start-date "$start_date"
  --end-date "$end_date"
  --output-dir "$output_dir"
  --strategy-profile-path "$profile_path"
)

external_report_cmd=(
  "$PYTHON_BIN" -m cli.main external-candidate-report
  --batch-summary-path "$output_dir/batch_summary.json"
  --output-path "$report_path"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf 'Paper batch command:\n'
  printf '  %q' "${paper_batch_cmd[@]}"
  printf '\n'
  printf 'External candidate report command:\n'
  printf '  %q' "${external_report_cmd[@]}"
  printf '\n'
  exit 0
fi

mkdir -p "$(dirname "$experience_db_path")"
if [[ ! -f "$meta_model_path" && -f "$repo_root/results/learning/meta_model.json" ]]; then
  cp "$repo_root/results/learning/meta_model.json" "$meta_model_path"
fi
if [[ ! -f "$challenger_model_path" && -f "$repo_root/results/learning/meta_model_challenger.json" ]]; then
  cp "$repo_root/results/learning/meta_model_challenger.json" "$challenger_model_path"
fi

export TRADINGAGENTS_EXPERIENCE_DB_PATH="$experience_db_path"
export TRADINGAGENTS_META_MODEL_PATH="$meta_model_path"
export TRADINGAGENTS_CHALLENGER_META_MODEL_PATH="$challenger_model_path"

"${paper_batch_cmd[@]}"
"${external_report_cmd[@]}"
