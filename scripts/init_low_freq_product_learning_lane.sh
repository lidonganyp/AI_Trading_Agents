#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo_root"
source "$repo_root/scripts/common_python.sh"
PYTHON_BIN="$(resolve_python_bin)"

target_dir="${1:-$repo_root/results/learning/low_freq_product_lane}"
source_dir="${2:-$repo_root/results/learning/v8_working_baseline}"

target_dir="$(TARGET_DIR="$target_dir" python3 - <<'PY'
import os
from pathlib import Path
print(Path(os.environ["TARGET_DIR"]).resolve())
PY
)"
source_dir="$(SOURCE_DIR="$source_dir" python3 - <<'PY'
import os
from pathlib import Path
print(Path(os.environ["SOURCE_DIR"]).resolve())
PY
)"

source_model_path="$source_dir/meta_model.json"
source_challenger_path="$source_dir/meta_model_challenger.json"
target_db_path="$target_dir/experience.db"
target_history_path="$target_dir/learning_metrics_history.jsonl"
target_model_path="$target_dir/meta_model.json"
target_challenger_path="$target_dir/meta_model_challenger.json"

if [[ ! -f "$source_model_path" ]]; then
  echo "baseline model not found: $source_model_path" >&2
  exit 1
fi
if [[ ! -f "$source_challenger_path" ]]; then
  echo "baseline challenger model not found: $source_challenger_path" >&2
  exit 1
fi

mkdir -p "$target_dir"

"$PYTHON_BIN" - "$target_db_path" <<'PY'
import sys
from tradingagents.learning import ExperienceStore

ExperienceStore(sys.argv[1])
PY

touch "$target_history_path"
cp "$source_model_path" "$target_model_path"
cp "$source_challenger_path" "$target_challenger_path"

printf "Initialized low-frequency product learning lane:\n"
printf "target_dir=%s\n" "$target_dir"
printf "experience_db_path=%s\n" "$target_db_path"
printf "learning_history_path=%s\n" "$target_history_path"
printf "meta_model_path=%s\n" "$target_model_path"
printf "challenger_meta_model_path=%s\n" "$target_challenger_path"
