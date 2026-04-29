#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "$0")/.." && pwd)"
capture_script="$repo_root/scripts/shadow_capture_cron.sh"
measure_script="$repo_root/scripts/shadow_measure_cron.sh"
compare_script="$repo_root/scripts/compare_live_paths_daily.sh"
package_script="$repo_root/scripts/go_live_pack_daily.sh"

tmpfile="$(mktemp)"
cleanup() {
  rm -f "$tmpfile"
}
trap cleanup EXIT

cat > "$tmpfile" <<EOF
CRON_TZ=America/New_York
25 9 * * 1-5 $capture_script
35 9 * * 1-5 $measure_script
45 9 * * 1-5 $compare_script
50 9 * * 1-5 $package_script
EOF

crontab "$tmpfile"
echo "Installed daily ops cron:"
cat "$tmpfile"
