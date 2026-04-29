import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from cli.paper_ops import build_ops_status, write_live_mode_override_from_ops_status


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _touch(path: Path, timestamp: datetime) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text("", encoding="utf-8")
    ts = timestamp.timestamp()
    os.utime(path, (ts, ts))


class OpsStatusTests(unittest.TestCase):
    def test_write_live_mode_override_from_ops_status_activates_on_learning_blocker(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ops_status_path = root / "ops_status.json"
            ops_status_path.write_text(
                json.dumps(
                    {
                        "trade_date_et": "2026-03-31",
                        "blockers": ["learning::low_win_rate"],
                        "learning": {"status": "blocked"},
                    }
                ),
                encoding="utf-8",
            )

            result = write_live_mode_override_from_ops_status(
                ops_status_path=ops_status_path,
                output_path=root / "live_mode_override.json",
            )

        self.assertTrue(result["override"]["active"])
        self.assertEqual(result["override"]["mode"], "force_global_no_action")

    def test_build_ops_status_reports_healthy_when_artifacts_are_fresh(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_root = Path(temp_dir)
            scripts_dir = repo_root / "scripts"
            scripts_dir.mkdir(parents=True, exist_ok=True)
            (scripts_dir / "ops_daily.env").write_text(
                "\n".join(
                    [
                        'SHADOW_OUTPUT_DIR="./shadow_runs/daily_watchlist"',
                        'LIVE_PATH_REGRESSION_DIR="./mode_compare/live_path_regression_daily"',
                        'GO_LIVE_PACKAGE_DIR="./go_live_packages/daily"',
                        'RECENT_DAYS="30"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (scripts_dir / "shadow_sample.env").write_text(
                "\n".join(
                    [
                        'OUTPUT_DIR="./shadow_runs/daily_watchlist"',
                        'RECENT_DAYS="30"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            for name in (
                "shadow_capture_cron.sh",
                "shadow_measure_cron.sh",
                "compare_live_paths_daily.sh",
                "go_live_pack_daily.sh",
            ):
                (scripts_dir / name).write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            current_time_utc = datetime(2026, 3, 30, 14, 0, 0, tzinfo=timezone.utc)
            shadow_dir = repo_root / "shadow_runs" / "daily_watchlist"
            mode_dir = repo_root / "mode_compare" / "live_path_regression_daily"
            package_dir = repo_root / "go_live_packages" / "daily"
            logs_dir = repo_root / "results" / "automation_logs"

            _touch(shadow_dir / "shadow.db", current_time_utc)
            _write_json(
                shadow_dir / "shadow_summary_recent_30d.json",
                {
                    "proposal_count": 8,
                    "drift_count": 8,
                    "latest_generated_at": "2026-03-30T13:25:00Z",
                    "latest_measured_at": "2026-03-30T13:35:00Z",
                    "drift_summary": {"mean_adverse_drift_bps": 12.5},
                },
            )
            (shadow_dir / "shadow_cycle_journal.jsonl").write_text(
                json.dumps(
                    {
                        "recorded_at_utc": "2026-03-30T13:35:01Z",
                        "mode": "measure",
                        "status": "ok",
                        "trade_date": "2026-03-30",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            _write_json(
                mode_dir / "live_path_regression.json",
                {
                    "summary": {
                        "comparable_cases": 4,
                        "exact_rating_agreement_rate": 1.0,
                        "direction_agreement_rate": 1.0,
                        "full_errors": 0,
                        "fast_errors": 0,
                        "full_timeouts": 0,
                        "fast_timeouts": 0,
                    }
                },
            )
            _write_json(
                package_dir / "go_live_package.json",
                {
                    "overall_status": "eligible_for_small_capital_go_live",
                    "checklist_ready": True,
                    "failed_readiness_checks": [],
                    "failed_checklist_items": [],
                    "failed_reconciliation_flags": [],
                    "remediation_plan": [],
                },
            )
            (package_dir / "go_live_summary.md").write_text("# ok\n", encoding="utf-8")

            for path in (
                shadow_dir / "shadow_summary_recent_30d.json",
                shadow_dir / "shadow_cycle_journal.jsonl",
                mode_dir / "live_path_regression.json",
                package_dir / "go_live_package.json",
                package_dir / "go_live_summary.md",
            ):
                _touch(path, current_time_utc)

            for log_name in (
                "shadow_capture.log",
                "shadow_measure.log",
                "compare_live_paths.log",
                "go_live_pack.log",
            ):
                log_path = logs_dir / log_name
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text("completed\n", encoding="utf-8")
                _touch(log_path, current_time_utc)

            cron_lines = [
                "CRON_TZ=America/New_York",
                f"25 9 * * 1-5 {(repo_root / 'scripts' / 'shadow_capture_cron.sh').resolve()}",
                f"35 9 * * 1-5 {(repo_root / 'scripts' / 'shadow_measure_cron.sh').resolve()}",
                f"45 9 * * 1-5 {(repo_root / 'scripts' / 'compare_live_paths_daily.sh').resolve()}",
                f"50 9 * * 1-5 {(repo_root / 'scripts' / 'go_live_pack_daily.sh').resolve()}",
            ]

            with patch(
                "cli.paper_ops.build_learning_monitor_payload",
                return_value={"online_metrics": {"alerts": []}},
            ):
                status = build_ops_status(
                    repo_root=repo_root,
                    current_time_utc=current_time_utc,
                    cron_lines=cron_lines,
                )

        self.assertEqual(status["automation_health"], "ok")
        self.assertEqual(status["shadow"]["status"], "ok")
        self.assertTrue(status["live_path_regression"]["gate"]["passed"])
        self.assertEqual(status["go_live_status"], "eligible_for_small_capital_go_live")

    def test_build_ops_status_surfaces_missing_artifacts_and_cron_gaps(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_root = Path(temp_dir)
            scripts_dir = repo_root / "scripts"
            scripts_dir.mkdir(parents=True, exist_ok=True)
            (scripts_dir / "ops_daily.env").write_text(
                'SHADOW_OUTPUT_DIR="./shadow_runs/daily_watchlist"\n'
                'LIVE_PATH_REGRESSION_DIR="./mode_compare/live_path_regression_daily"\n'
                'GO_LIVE_PACKAGE_DIR="./go_live_packages/daily"\n',
                encoding="utf-8",
            )
            (scripts_dir / "shadow_sample.env").write_text(
                'OUTPUT_DIR="./shadow_runs/daily_watchlist"\n',
                encoding="utf-8",
            )
            (scripts_dir / "shadow_capture_cron.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            (scripts_dir / "shadow_measure_cron.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            (scripts_dir / "compare_live_paths_daily.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            (scripts_dir / "go_live_pack_daily.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            with patch(
                "cli.paper_ops.build_learning_monitor_payload",
                return_value={"online_metrics": {"alerts": []}},
            ):
                status = build_ops_status(
                    repo_root=repo_root,
                    current_time_utc=datetime(2026, 3, 30, 14, 0, 0, tzinfo=timezone.utc),
                    cron_lines=["CRON_TZ=America/New_York"],
                )

        self.assertEqual(status["automation_health"], "blocked")
        self.assertIn("missing_shadow_summary", status["blockers"])
        self.assertIn("live_path_regression::missing_live_path_regression", status["blockers"])
        self.assertIn("missing_cron::shadow_capture_cron.sh", status["blockers"])

    def test_build_ops_status_accepts_current_shadow_cycle_when_no_new_shadow_db_write(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_root = Path(temp_dir)
            scripts_dir = repo_root / "scripts"
            scripts_dir.mkdir(parents=True, exist_ok=True)
            (scripts_dir / "ops_daily.env").write_text(
                "\n".join(
                    [
                        'SHADOW_OUTPUT_DIR="./shadow_runs/daily_watchlist"',
                        'LIVE_PATH_REGRESSION_DIR="./mode_compare/live_path_regression_daily"',
                        'GO_LIVE_PACKAGE_DIR="./go_live_packages/daily"',
                        'RECENT_DAYS="30"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (scripts_dir / "shadow_sample.env").write_text(
                "\n".join(
                    [
                        'OUTPUT_DIR="./shadow_runs/daily_watchlist"',
                        'RECENT_DAYS="30"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            for name in (
                "shadow_capture_cron.sh",
                "shadow_measure_cron.sh",
                "compare_live_paths_daily.sh",
                "go_live_pack_daily.sh",
            ):
                (scripts_dir / name).write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            current_time_utc = datetime(2026, 3, 30, 14, 0, 0, tzinfo=timezone.utc)
            stale_shadow_time = datetime(2026, 3, 29, 15, 0, 0, tzinfo=timezone.utc)
            shadow_dir = repo_root / "shadow_runs" / "daily_watchlist"
            mode_dir = repo_root / "mode_compare" / "live_path_regression_daily"
            package_dir = repo_root / "go_live_packages" / "daily"
            logs_dir = repo_root / "results" / "automation_logs"

            _touch(shadow_dir / "shadow.db", stale_shadow_time)
            _write_json(
                shadow_dir / "shadow_summary_recent_30d.json",
                {
                    "proposal_count": 0,
                    "drift_count": 0,
                    "latest_generated_at": "2026-03-30T13:25:00Z",
                    "latest_measured_at": "2026-03-30T13:35:00Z",
                    "drift_summary": {"mean_adverse_drift_bps": 0.0},
                },
            )
            _touch(shadow_dir / "shadow_summary_recent_30d.json", current_time_utc)
            (shadow_dir / "shadow_cycle_journal.jsonl").write_text(
                json.dumps(
                    {
                        "recorded_at_utc": "2026-03-30T13:35:01Z",
                        "mode": "capture",
                        "status": "ok",
                        "trade_date": "2026-03-30",
                        "capture_result": {
                            "proposal_count": 0,
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            _touch(shadow_dir / "shadow_cycle_journal.jsonl", current_time_utc)
            _write_json(
                mode_dir / "live_path_regression.json",
                {
                    "summary": {
                        "comparable_cases": 4,
                        "exact_rating_agreement_rate": 1.0,
                        "direction_agreement_rate": 1.0,
                        "full_errors": 0,
                        "fast_errors": 0,
                        "full_timeouts": 0,
                        "fast_timeouts": 0,
                    }
                },
            )
            _touch(mode_dir / "live_path_regression.json", current_time_utc)
            _write_json(
                package_dir / "go_live_package.json",
                {
                    "overall_status": "eligible_for_small_capital_go_live",
                    "checklist_ready": True,
                    "failed_readiness_checks": [],
                    "failed_checklist_items": [],
                    "failed_reconciliation_flags": [],
                    "remediation_plan": [],
                },
            )
            _touch(package_dir / "go_live_package.json", current_time_utc)
            (package_dir / "go_live_summary.md").write_text("# ok\n", encoding="utf-8")
            _touch(package_dir / "go_live_summary.md", current_time_utc)

            for log_name in (
                "shadow_capture.log",
                "shadow_measure.log",
                "compare_live_paths.log",
                "go_live_pack.log",
            ):
                log_path = logs_dir / log_name
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text("completed\n", encoding="utf-8")
                _touch(log_path, current_time_utc)

            cron_lines = [
                "CRON_TZ=America/New_York",
                f"25 9 * * 1-5 {(repo_root / 'scripts' / 'shadow_capture_cron.sh').resolve()}",
                f"35 9 * * 1-5 {(repo_root / 'scripts' / 'shadow_measure_cron.sh').resolve()}",
                f"45 9 * * 1-5 {(repo_root / 'scripts' / 'compare_live_paths_daily.sh').resolve()}",
                f"50 9 * * 1-5 {(repo_root / 'scripts' / 'go_live_pack_daily.sh').resolve()}",
            ]

            with patch(
                "cli.paper_ops.build_learning_monitor_payload",
                return_value={"online_metrics": {"alerts": []}},
            ):
                status = build_ops_status(
                    repo_root=repo_root,
                    current_time_utc=current_time_utc,
                    cron_lines=cron_lines,
                )

        self.assertNotIn("missing_shadow_db", status["blockers"])
        self.assertNotEqual(status["shadow"]["status"], "blocked")

    def test_build_ops_status_does_not_block_when_components_are_not_due(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_root = Path(temp_dir)
            scripts_dir = repo_root / "scripts"
            scripts_dir.mkdir(parents=True, exist_ok=True)
            (scripts_dir / "ops_daily.env").write_text(
                'SHADOW_OUTPUT_DIR="./shadow_runs/daily_watchlist"\n'
                'LIVE_PATH_REGRESSION_DIR="./mode_compare/live_path_regression_daily"\n'
                'GO_LIVE_PACKAGE_DIR="./go_live_packages/daily"\n',
                encoding="utf-8",
            )
            (scripts_dir / "shadow_sample.env").write_text(
                'OUTPUT_DIR="./shadow_runs/daily_watchlist"\n',
                encoding="utf-8",
            )
            for name in (
                "shadow_capture_cron.sh",
                "shadow_measure_cron.sh",
                "compare_live_paths_daily.sh",
                "go_live_pack_daily.sh",
            ):
                (scripts_dir / name).write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            cron_lines = [
                "CRON_TZ=America/New_York",
                f"25 9 * * 1-5 {(repo_root / 'scripts' / 'shadow_capture_cron.sh').resolve()}",
                f"35 9 * * 1-5 {(repo_root / 'scripts' / 'shadow_measure_cron.sh').resolve()}",
                f"45 9 * * 1-5 {(repo_root / 'scripts' / 'compare_live_paths_daily.sh').resolve()}",
                f"50 9 * * 1-5 {(repo_root / 'scripts' / 'go_live_pack_daily.sh').resolve()}",
            ]

            with patch(
                "cli.paper_ops.build_learning_monitor_payload",
                return_value={"online_metrics": {"alerts": []}},
            ):
                status = build_ops_status(
                    repo_root=repo_root,
                    current_time_utc=datetime(2026, 3, 29, 17, 0, 0, tzinfo=timezone.utc),
                    cron_lines=cron_lines,
                )

        self.assertEqual(status["automation_health"], "ok")
        self.assertEqual(status["shadow"]["status"], "pending")
        self.assertEqual(status["live_path_regression"]["status"], "pending")
        self.assertEqual(status["go_live_package"]["status"], "pending")
        self.assertIn("outside_trading_day", status["notes"])

    def test_build_ops_status_blocks_on_high_severity_learning_alert(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_root = Path(temp_dir)
            (repo_root / "scripts").mkdir(parents=True, exist_ok=True)
            (repo_root / "scripts" / "ops_daily.env").write_text("", encoding="utf-8")
            (repo_root / "scripts" / "shadow_sample.env").write_text("", encoding="utf-8")
            for name in (
                "shadow_capture_cron.sh",
                "shadow_measure_cron.sh",
                "compare_live_paths_daily.sh",
                "go_live_pack_daily.sh",
            ):
                (repo_root / "scripts" / name).write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            with patch(
                "cli.paper_ops.build_learning_monitor_payload",
                return_value={
                    "online_metrics": {
                        "alerts": [
                            {"severity": "high", "key": "low_win_rate", "message": "low win rate"}
                        ]
                    }
                },
            ):
                status = build_ops_status(
                    repo_root=repo_root,
                    current_time_utc=datetime(2026, 3, 29, 17, 0, 0, tzinfo=timezone.utc),
                    cron_lines=["CRON_TZ=America/New_York"],
                )

        self.assertIn("learning::low_win_rate", status["blockers"])
        self.assertEqual(status["learning"]["status"], "blocked")

    def test_build_ops_status_uses_long_only_learning_scope_for_long_only_profile(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_root = Path(temp_dir)
            scripts_dir = repo_root / "scripts"
            scripts_dir.mkdir(parents=True, exist_ok=True)
            profile_path = repo_root / "profiles" / "product_profile.json"
            profile_path.parent.mkdir(parents=True, exist_ok=True)
            profile_path.write_text(
                json.dumps(
                    {
                        "name": "product_long_only",
                        "selected_analysts": ["market", "news", "fundamentals"],
                        "graph_mode": "minimal",
                        "total_long_exposure": 0.5,
                        "total_short_exposure": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            (scripts_dir / "ops_daily.env").write_text(
                f'TRADINGAGENTS_STRATEGY_PROFILE_PATH="{profile_path}"\n',
                encoding="utf-8",
            )
            (scripts_dir / "shadow_sample.env").write_text("", encoding="utf-8")
            for name in (
                "shadow_capture_cron.sh",
                "shadow_measure_cron.sh",
                "compare_live_paths_daily.sh",
                "go_live_pack_daily.sh",
            ):
                (scripts_dir / name).write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            with patch(
                "cli.paper_ops.build_learning_monitor_payload",
                return_value={"online_metrics": {"alerts": []}},
            ) as mock_monitor:
                status = build_ops_status(
                    repo_root=repo_root,
                    current_time_utc=datetime(2026, 3, 29, 17, 0, 0, tzinfo=timezone.utc),
                    cron_lines=["CRON_TZ=America/New_York"],
                )

        self.assertEqual(mock_monitor.call_args.kwargs["action_scope"], "long_only")
        self.assertEqual(status["learning"]["action_scope"], "long_only")

    def test_build_ops_status_blocks_on_persistent_suppressor_pressure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_root = Path(temp_dir)
            (repo_root / "scripts").mkdir(parents=True, exist_ok=True)
            (repo_root / "scripts" / "ops_daily.env").write_text("", encoding="utf-8")
            (repo_root / "scripts" / "shadow_sample.env").write_text("", encoding="utf-8")
            for name in (
                "shadow_capture_cron.sh",
                "shadow_measure_cron.sh",
                "compare_live_paths_daily.sh",
                "go_live_pack_daily.sh",
            ):
                (repo_root / "scripts" / name).write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            history_path = repo_root / "results" / "learning" / "learning_metrics_history.jsonl"
            history_path.parent.mkdir(parents=True, exist_ok=True)
            history_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "trade_date": "2026-03-26",
                                "runtime_suppressor_summary": {
                                    "overlay_applied_count": 4,
                                    "suppressed_count": 3,
                                    "suppressed_ratio": 0.75,
                                },
                            },
                            sort_keys=True,
                        ),
                        json.dumps(
                            {
                                "trade_date": "2026-03-27",
                                "runtime_suppressor_summary": {
                                    "overlay_applied_count": 4,
                                    "suppressed_count": 3,
                                    "suppressed_ratio": 0.75,
                                },
                            },
                            sort_keys=True,
                        ),
                        json.dumps(
                            {
                                "trade_date": "2026-03-28",
                                "runtime_suppressor_summary": {
                                    "overlay_applied_count": 4,
                                    "suppressed_count": 3,
                                    "suppressed_ratio": 0.75,
                                },
                            },
                            sort_keys=True,
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            with patch(
                "cli.paper_ops.build_learning_monitor_payload",
                return_value={"online_metrics": {"alerts": []}},
            ):
                status = build_ops_status(
                    repo_root=repo_root,
                    current_time_utc=datetime(2026, 3, 29, 17, 0, 0, tzinfo=timezone.utc),
                    cron_lines=["CRON_TZ=America/New_York"],
                )

        self.assertIn("learning::persistent_suppressor_pressure", status["blockers"])
        self.assertEqual(status["learning"]["status"], "blocked")
        self.assertEqual(status["learning"]["suppressor_history_summary"]["consecutive_heavy_days"], 3)

    def test_build_ops_status_surfaces_live_approval_recovery_summary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_root = Path(temp_dir)
            (repo_root / "scripts").mkdir(parents=True, exist_ok=True)
            (repo_root / "scripts" / "ops_daily.env").write_text("", encoding="utf-8")
            (repo_root / "scripts" / "shadow_sample.env").write_text("", encoding="utf-8")
            for name in (
                "shadow_capture_cron.sh",
                "shadow_measure_cron.sh",
                "compare_live_paths_daily.sh",
                "go_live_pack_daily.sh",
            ):
                (repo_root / "scripts" / name).write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            logs_dir = repo_root / "results" / "automation_logs"
            recovery_path = logs_dir / "live_approval_recovery.jsonl"
            recovery_path.parent.mkdir(parents=True, exist_ok=True)
            recovery_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "recorded_at_utc": "2026-03-29T15:00:00Z",
                                "action": "confirm_submission_failed",
                                "request_id": "req-1",
                            },
                            sort_keys=True,
                        ),
                        json.dumps(
                            {
                                "recorded_at_utc": "2026-03-29T15:05:00Z",
                                "action": "reopen_submission_failed",
                                "request_id": "req-2",
                                "retry_tickers": ["AAPL"],
                            },
                            sort_keys=True,
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            _touch(recovery_path, datetime(2026, 3, 29, 15, 5, 0, tzinfo=timezone.utc))
            (logs_dir / "live_approval_recovery.log").write_text("ok\n", encoding="utf-8")
            _touch(logs_dir / "live_approval_recovery.log", datetime(2026, 3, 29, 15, 5, 0, tzinfo=timezone.utc))

            with patch(
                "cli.paper_ops.build_learning_monitor_payload",
                return_value={"online_metrics": {"alerts": []}},
            ):
                status = build_ops_status(
                    repo_root=repo_root,
                    current_time_utc=datetime(2026, 3, 29, 17, 0, 0, tzinfo=timezone.utc),
                    cron_lines=["CRON_TZ=America/New_York"],
                )

        recovery = status["live_approval_recovery"]
        self.assertEqual(recovery["status"], "degraded")
        self.assertEqual(recovery["recent_confirm_count"], 1)
        self.assertEqual(recovery["recent_reopen_count"], 1)
        self.assertEqual(recovery["latest_entry"]["action"], "reopen_submission_failed")
        self.assertIn("live_approval_recovery::recent_reopen", status["warnings"])
        self.assertIn("live_approval_recovery.log", status["logs"])


if __name__ == "__main__":
    unittest.main()
