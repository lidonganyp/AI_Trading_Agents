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
if [[ ! -f "$ops_env_path" ]]; then
  echo "ops env not found: $ops_env_path" >&2
  exit 1
fi
export OPS_ENV_PATH="$ops_env_path"
set -a
source "$ops_env_path"
set +a

source_shadow_db="${2:-./shadow_runs/daily_watchlist/shadow.db}"
source_journal_path="${3:-./shadow_runs/daily_watchlist/shadow_cycle_journal.jsonl}"
target_shadow_db="${SHADOW_OUTPUT_DIR%/}/shadow.db"
target_journal_path="${SHADOW_OUTPUT_DIR%/}/shadow_cycle_journal.jsonl"
report_path="${LOW_FREQ_PRODUCT_SHADOW_SEED_REPORT_PATH:-./results/automation_logs/low_freq_product_shadow_seed_report.json}"
mkdir -p "$repo_root/results/automation_logs" "${SHADOW_OUTPUT_DIR%/}"
log_path="$repo_root/results/automation_logs/low_freq_product_shadow_seed.log"

{
  printf '
[%s] low_freq_product_shadow_seed start
' "$(date -u +%FT%TZ)"
  printf 'ops_env_path=%s
' "$ops_env_path"
  printf 'source_shadow_db=%s
' "$source_shadow_db"
  printf 'source_journal_path=%s
' "$source_journal_path"
  printf 'target_shadow_db=%s
' "$target_shadow_db"
  printf 'target_journal_path=%s
' "$target_journal_path"
} >> "$log_path"

"$PYTHON_BIN" - <<'PYTHON_EOF' "$repo_root" "$source_shadow_db" "$source_journal_path" "$target_shadow_db" "$target_journal_path" "$report_path" >> "$log_path" 2>&1
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

repo_root = Path(sys.argv[1]).resolve()
source_db = (repo_root / sys.argv[2]).resolve() if not Path(sys.argv[2]).is_absolute() else Path(sys.argv[2]).resolve()
source_journal = (repo_root / sys.argv[3]).resolve() if not Path(sys.argv[3]).is_absolute() else Path(sys.argv[3]).resolve()
target_db = (repo_root / sys.argv[4]).resolve() if not Path(sys.argv[4]).is_absolute() else Path(sys.argv[4]).resolve()
target_journal = (repo_root / sys.argv[5]).resolve() if not Path(sys.argv[5]).is_absolute() else Path(sys.argv[5]).resolve()
report_path = (repo_root / sys.argv[6]).resolve() if not Path(sys.argv[6]).is_absolute() else Path(sys.argv[6]).resolve()

if not source_db.exists():
    raise SystemExit(f'source shadow db not found: {source_db}')

target_db.parent.mkdir(parents=True, exist_ok=True)
target_journal.parent.mkdir(parents=True, exist_ok=True)

# Ensure target schema exists by opening it through sqlite and creating tables if missing.
with sqlite3.connect(target_db) as conn:
    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS shadow_orders (
            generated_at TEXT NOT NULL,
            ticker TEXT NOT NULL,
            side TEXT NOT NULL,
            quantity_hint REAL NOT NULL,
            target_weight REAL NOT NULL,
            entry_timing TEXT NOT NULL,
            expected_price REAL NOT NULL,
            signal_metadata_json TEXT,
            recorded_at_utc TEXT NOT NULL,
            PRIMARY KEY (generated_at, ticker, side)
        )
        '''
    )
    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS drift_records (
            generated_at TEXT,
            measured_at TEXT NOT NULL,
            ticker TEXT NOT NULL,
            side TEXT NOT NULL,
            expected_price REAL NOT NULL,
            observed_price REAL NOT NULL,
            raw_drift_bps REAL NOT NULL,
            adverse_drift_bps REAL NOT NULL,
            recorded_at_utc TEXT NOT NULL,
            PRIMARY KEY (measured_at, ticker, side)
        )
        '''
    )
    conn.commit()

with sqlite3.connect(source_db) as src, sqlite3.connect(target_db) as dst:
    proposal_rows = src.execute(
        'select generated_at, ticker, side, quantity_hint, target_weight, entry_timing, expected_price, signal_metadata_json, recorded_at_utc from shadow_orders order by generated_at, ticker'
    ).fetchall()
    drift_rows = src.execute(
        'select generated_at, measured_at, ticker, side, expected_price, observed_price, raw_drift_bps, adverse_drift_bps, recorded_at_utc from drift_records order by measured_at, ticker'
    ).fetchall()
    dst.executemany(
        'insert or replace into shadow_orders (generated_at, ticker, side, quantity_hint, target_weight, entry_timing, expected_price, signal_metadata_json, recorded_at_utc) values (?, ?, ?, ?, ?, ?, ?, ?, ?)',
        proposal_rows,
    )
    dst.executemany(
        'insert or replace into drift_records (generated_at, measured_at, ticker, side, expected_price, observed_price, raw_drift_bps, adverse_drift_bps, recorded_at_utc) values (?, ?, ?, ?, ?, ?, ?, ?, ?)',
        drift_rows,
    )
    dst.commit()

seeded_entries = []
if source_journal.exists():
    for line in source_journal.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        payload['seeded_from'] = str(source_journal)
        payload['seeded_at_utc'] = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        seeded_entries.append(payload)
    with target_journal.open('a', encoding='utf-8') as handle:
        for payload in seeded_entries:
            handle.write(json.dumps(payload, sort_keys=True) + '\n')

report = {
    'status': 'ok',
    'seeded_at_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    'source_shadow_db': str(source_db),
    'source_journal_path': str(source_journal),
    'target_shadow_db': str(target_db),
    'target_journal_path': str(target_journal),
    'proposal_row_count': len(proposal_rows),
    'drift_row_count': len(drift_rows),
    'journal_entry_count': len(seeded_entries),
    'provenance': 'seeded_from_existing_shadow_baseline',
}
report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding='utf-8')
print(json.dumps(report, indent=2, sort_keys=True))
PYTHON_EOF
