import tempfile
import unittest
from pathlib import Path
import json
from unittest.mock import patch

from datetime import datetime, timezone

from cli.paper_ops import (
    build_go_live_package,
    build_live_readiness_report_from_artifacts,
    build_risk_calibration_report,
)
from tradingagents.live import DriftRecord, LiveReadinessReport, evaluate_live_readiness, summarize_drift
from tradingagents.live import LiveTradingChecklist
from tradingagents.signals import OrderSide


class LiveReadinessTests(unittest.TestCase):
    def test_evaluate_live_readiness_passes_when_metrics_clear_thresholds(self):
        batch_summary = {
            "completed_count": 30,
            "performance": {
                "total_return": 0.12,
                "sharpe": 1.3,
                "max_drawdown": -0.08,
            },
            "after_cost_performance": {
                "total_return": 0.12,
                "excess_total_return": 0.05,
                "sharpe": 1.3,
                "max_drawdown": -0.08,
            },
            "turnover_summary": {
                "avg_daily_turnover_ratio": 0.12,
            },
            "trade_activity": {
                "days_with_trade_evidence": 12,
                "days_with_executions": 6,
                "trade_evidence_day_ratio": 0.4,
                "avg_gross_exposure_ratio": 0.32,
            },
            "cost_stress_summary": {
                "performance": {
                    "excess_total_return": 0.02,
                }
            },
            "total_primary_signal_count": 80,
            "total_fallback_signal_count": 10,
        }
        drift_summary = summarize_drift(
            [
                DriftRecord(
                    ticker="NVDA",
                    side=OrderSide.BUY,
                    measured_at="2026-03-27T09:31:00Z",
                    expected_price=100.0,
                    observed_price=100.1,
                    raw_drift_bps=10.0,
                    adverse_drift_bps=10.0,
                )
            ]
        )

        report = evaluate_live_readiness(
            batch_summary=batch_summary,
            drift_summary=drift_summary,
        )

        self.assertTrue(report.passed)

    def test_evaluate_live_readiness_fails_on_cash_like_validation_windows(self):
        batch_summary = {
            "completed_count": 30,
            "performance": {
                "total_return": 0.04,
                "sharpe": 1.1,
                "max_drawdown": -0.04,
            },
            "after_cost_performance": {
                "total_return": 0.04,
                "excess_total_return": 0.01,
                "sharpe": 1.1,
                "max_drawdown": -0.04,
            },
            "turnover_summary": {
                "avg_daily_turnover_ratio": 0.05,
            },
            "trade_activity": {
                "days_with_trade_evidence": 1,
                "days_with_executions": 0,
                "trade_evidence_day_ratio": 0.03,
                "avg_gross_exposure_ratio": 0.01,
            },
            "cost_stress_summary": {
                "performance": {
                    "excess_total_return": 0.005,
                }
            },
            "total_primary_signal_count": 50,
            "total_fallback_signal_count": 5,
        }
        drift_summary = summarize_drift(
            [
                DriftRecord(
                    ticker="NVDA",
                    side=OrderSide.BUY,
                    measured_at="2026-03-27T09:31:00Z",
                    expected_price=100.0,
                    observed_price=100.1,
                    raw_drift_bps=10.0,
                    adverse_drift_bps=10.0,
                )
            ]
        )

        report = evaluate_live_readiness(
            batch_summary=batch_summary,
            drift_summary=drift_summary,
        )

        self.assertFalse(report.passed)
        failed = {check.name for check in report.checks if not check.passed}
        self.assertIn("days_with_trade_evidence", failed)
        self.assertIn("avg_gross_exposure_ratio", failed)

    def test_evaluate_live_readiness_accepts_low_but_meaningful_exposure(self):
        batch_summary = {
            "completed_count": 30,
            "performance": {
                "total_return": 0.04,
                "sharpe": 1.1,
                "max_drawdown": -0.04,
            },
            "after_cost_performance": {
                "total_return": 0.04,
                "excess_total_return": 0.01,
                "sharpe": 1.1,
                "max_drawdown": -0.04,
            },
            "turnover_summary": {
                "avg_daily_turnover_ratio": 0.05,
            },
            "trade_activity": {
                "days_with_trade_evidence": 10,
                "days_with_executions": 4,
                "trade_evidence_day_ratio": 0.33,
                "avg_gross_exposure_ratio": 0.053,
            },
            "cost_stress_summary": {
                "performance": {
                    "excess_total_return": 0.005,
                }
            },
            "total_primary_signal_count": 50,
            "total_fallback_signal_count": 5,
        }
        drift_summary = summarize_drift(
            [
                DriftRecord(
                    ticker="NVDA",
                    side=OrderSide.BUY,
                    measured_at="2026-03-27T09:31:00Z",
                    expected_price=100.0,
                    observed_price=100.1,
                    raw_drift_bps=10.0,
                    adverse_drift_bps=10.0,
                )
            ]
        )

        report = evaluate_live_readiness(
            batch_summary=batch_summary,
            drift_summary=drift_summary,
        )

        exposure_check = next(check for check in report.checks if check.name == "avg_gross_exposure_ratio")
        self.assertTrue(exposure_check.passed)

    def test_evaluate_live_readiness_fails_on_missing_shadow_drift(self):
        batch_summary = {
            "completed_count": 30,
            "performance": {
                "total_return": 0.12,
                "sharpe": 1.3,
                "max_drawdown": -0.08,
            },
            "total_primary_signal_count": 80,
            "total_fallback_signal_count": 10,
        }

        report = evaluate_live_readiness(
            batch_summary=batch_summary,
            drift_summary=None,
        )

        self.assertFalse(report.passed)
        self.assertFalse(next(check for check in report.checks if check.name == "shadow_drift").passed)

    def test_evaluate_live_readiness_fails_when_after_cost_or_turnover_metrics_are_missing(self):
        batch_summary = {
            "completed_count": 30,
            "performance": {
                "total_return": 0.12,
                "sharpe": 1.3,
                "max_drawdown": -0.08,
            },
            "total_primary_signal_count": 80,
            "total_fallback_signal_count": 10,
        }
        drift_summary = summarize_drift(
            [
                DriftRecord(
                    ticker="NVDA",
                    side=OrderSide.BUY,
                    measured_at="2026-03-27T09:31:00Z",
                    expected_price=100.0,
                    observed_price=100.1,
                    raw_drift_bps=10.0,
                    adverse_drift_bps=10.0,
                )
            ]
        )

        report = evaluate_live_readiness(
            batch_summary=batch_summary,
            drift_summary=drift_summary,
        )

        self.assertFalse(report.passed)
        failed = {check.name for check in report.checks if not check.passed}
        self.assertIn("after_cost_excess_return", failed)
        self.assertIn("avg_daily_turnover_ratio", failed)
        self.assertIn("stressed_after_cost_excess_return", failed)

    def test_live_readiness_report_round_trip_json(self):
        batch_summary = {
            "completed_count": 30,
            "performance": {
                "total_return": 0.12,
                "sharpe": 1.3,
                "max_drawdown": -0.08,
            },
            "total_primary_signal_count": 80,
            "total_fallback_signal_count": 10,
        }
        report = evaluate_live_readiness(batch_summary=batch_summary, drift_summary=None)

        with tempfile.TemporaryDirectory() as temp_dir:
            path = __import__("os").path.join(temp_dir, "readiness.json")
            report.write_json(path)
            loaded = LiveReadinessReport.read_json(path)

        self.assertEqual(loaded.passed, report.passed)
        self.assertEqual(len(loaded.checks), len(report.checks))

    def test_build_go_live_package_writes_standard_handoff_artifacts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            batch_summary_path = root / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "completed_count": 30,
                        "error_count": 0,
                        "performance": {"total_return": 0.12, "sharpe": 1.3, "max_drawdown": -0.08},
                    }
                ),
                encoding="utf-8",
            )

            readiness = LiveReadinessReport(
                passed=True,
                checks=[],
            )
            readiness_path = root / "readiness.json"
            readiness.write_json(str(readiness_path))

            checklist = LiveTradingChecklist.default()
            for item in checklist.items:
                checklist.mark(item.key, completed=True, notes="ok")
            checklist_path = root / "checklist.json"
            checklist.write_json(str(checklist_path))

            live_smoke_result_path = root / "live_smoke_result.json"
            live_smoke_result_path.write_text(
                json.dumps(
                    {
                        "trade_date": "2026-03-29",
                        "approval_status": "submitted",
                        "watchlist_summary": {"ticker_count": 2, "rating_counts": {"HOLD": 2}},
                        "watchlist_artifact_paths": {"watchlist_summary_json": "a.json"},
                        "reconciliation_summary": {
                            "status": "matched",
                            "anomaly_flags": [],
                            "projected_target_difference": {"status": "needs_rebalance"},
                        },
                        "reconciliation_artifact_paths": {"reconciliation_report_json": "c.json"},
                        "operator_artifact_paths": {"operator_packet_json": "b.json"},
                        "signal_runtime": {"signal_generation_duration_seconds": 1.2},
                    }
                ),
                encoding="utf-8",
            )
            (root / "live_path_regression.json").write_text(
                json.dumps(
                    {
                        "summary": {
                            "comparable_cases": 1,
                            "exact_rating_agreement_rate": 1.0,
                            "direction_agreement_rate": 1.0,
                            "full_errors": 0,
                            "fast_errors": 0,
                            "full_timeouts": 0,
                            "fast_timeouts": 0,
                        }
                    }
                ),
                encoding="utf-8",
            )

            mainline_state_path = root / "mainline_state.json"
            mainline_state_path.write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "current_phase": "shadow_ready",
                        "selected_candidate_label": "v4_clean",
                        "selected_candidate_comparison_mainline_ready": True,
                        "mainline_ready_candidate_labels": ["v4_clean", "v3_safe"],
                    }
                ),
                encoding="utf-8",
            )

            with patch("cli.paper_ops._repo_root", return_value=root):
                result = build_go_live_package(
                    output_dir=root / "package",
                    batch_summary_path=batch_summary_path,
                    readiness_report_path=readiness_path,
                    compare_live_regression_path=root / "live_path_regression.json",
                    live_smoke_result_path=live_smoke_result_path,
                    checklist_path=checklist_path,
                    mainline_state_path=mainline_state_path,
                )

            self.assertEqual(result["overall_status"], "eligible_for_small_capital_go_live")
            self.assertTrue(Path(result["go_live_package_json"]).exists())
            self.assertTrue(Path(result["go_live_summary_md"]).exists())
            package_payload = json.loads(Path(result["go_live_package_json"]).read_text(encoding="utf-8"))
            self.assertEqual(package_payload["live_smoke_excerpt"]["reconciliation_summary"]["status"], "matched")
            self.assertEqual(package_payload["mainline_status"]["selected_candidate_label"], "v4_clean")
            self.assertEqual(package_payload["mainline_status"]["mainline_ready_candidate_labels"], ["v4_clean", "v3_safe"])
            self.assertEqual(
                package_payload["live_smoke_excerpt"]["reconciliation_summary"]["projected_target_difference"]["status"],
                "needs_rebalance",
            )
            self.assertEqual(
                package_payload["live_smoke_excerpt"]["projected_target_difference"]["status"],
                "needs_rebalance",
            )
            self.assertIn(
                "projected_target_difference",
                Path(result["go_live_summary_md"]).read_text(encoding="utf-8"),
            )

    def test_build_go_live_package_includes_live_approval_recovery_summary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            batch_summary_path = root / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "completed_count": 30,
                        "error_count": 0,
                        "performance": {"total_return": 0.12, "sharpe": 1.3, "max_drawdown": -0.08},
                    }
                ),
                encoding="utf-8",
            )

            readiness = LiveReadinessReport(passed=True, checks=[])
            readiness_path = root / "readiness.json"
            readiness.write_json(str(readiness_path))

            checklist = LiveTradingChecklist.default()
            for item in checklist.items:
                checklist.mark(item.key, completed=True, notes="ok")
            checklist_path = root / "checklist.json"
            checklist.write_json(str(checklist_path))

            live_smoke_result_path = root / "live_smoke_result.json"
            live_smoke_result_path.write_text(
                json.dumps(
                    {
                        "trade_date": "2026-03-29",
                        "approval_status": "submission_failed",
                        "watchlist_summary": {"ticker_count": 1, "rating_counts": {"BUY": 1}},
                        "reconciliation_summary": {"status": "matched", "anomaly_flags": []},
                    }
                ),
                encoding="utf-8",
            )
            (root / "live_path_regression.json").write_text(
                json.dumps(
                    {
                        "summary": {
                            "comparable_cases": 1,
                            "exact_rating_agreement_rate": 1.0,
                            "direction_agreement_rate": 1.0,
                            "full_errors": 0,
                            "fast_errors": 0,
                            "full_timeouts": 0,
                            "fast_timeouts": 0,
                        }
                    }
                ),
                encoding="utf-8",
            )
            recovery_history_path = root / "results" / "automation_logs" / "live_approval_recovery.jsonl"
            recovery_history_path.parent.mkdir(parents=True, exist_ok=True)
            recovery_history_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "recorded_at_utc": "2026-03-29T13:45:00Z",
                                "action": "confirm_submission_failed",
                                "request_id": "req-1",
                                "status": "submitted",
                                "notes": "operator verified broker execution",
                            }
                        ),
                        json.dumps(
                            {
                                "recorded_at_utc": "2026-03-29T14:00:00Z",
                                "action": "reopen_submission_failed",
                                "request_id": "req-1",
                                "status": "approved",
                                "notes": "retry remaining ticker",
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            class FixedDateTime(datetime):
                @classmethod
                def now(cls, tz=None):
                    current = cls(2026, 3, 29, 15, 0, 0, tzinfo=timezone.utc)
                    return current if tz is None else current.astimezone(tz)

            with patch("cli.paper_ops._repo_root", return_value=root), patch(
                "cli.paper_ops.dt.datetime", FixedDateTime
            ):
                result = build_go_live_package(
                    output_dir=root / "package",
                    batch_summary_path=batch_summary_path,
                    readiness_report_path=readiness_path,
                    compare_live_regression_path=root / "live_path_regression.json",
                    live_smoke_result_path=live_smoke_result_path,
                    checklist_path=checklist_path,
                )

            package_payload = json.loads(Path(result["go_live_package_json"]).read_text(encoding="utf-8"))
            self.assertEqual(
                package_payload["live_approval_recovery_history_path"],
                str(recovery_history_path.resolve()),
            )
            self.assertEqual(package_payload["live_approval_recovery_summary"]["status"], "degraded")
            self.assertEqual(package_payload["live_approval_recovery_summary"]["recent_confirm_count"], 1)
            self.assertEqual(package_payload["live_approval_recovery_summary"]["recent_reopen_count"], 1)
            self.assertEqual(package_payload["live_approval_recovery_summary"]["repeated_request_ids"], ["req-1"])
            summary_md = Path(result["go_live_summary_md"]).read_text(encoding="utf-8")
            self.assertIn("## Live Approval Recovery", summary_md)
            self.assertIn("recent_reopen_count: 1", summary_md)
            self.assertIn("repeated_request_ids: ['req-1']", summary_md)

    def test_build_go_live_package_includes_remediation_plan_for_failed_gates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            batch_summary_path = root / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "completed_count": 5,
                        "error_count": 0,
                        "performance": {"total_return": -0.1, "sharpe": 0.2, "max_drawdown": -0.08},
                    }
                ),
                encoding="utf-8",
            )

            with patch("cli.paper_ops._repo_root", return_value=root):
                result = build_go_live_package(
                    output_dir=root / "package",
                    batch_summary_path=batch_summary_path,
                    readiness_report_path=None,
                    live_smoke_result_path=None,
                    checklist_path=None,
                )

            package_payload = json.loads(Path(result["go_live_package_json"]).read_text(encoding="utf-8"))
            remediation_keys = [item["key"] for item in package_payload["remediation_plan"]]
            self.assertIn("completed_days", remediation_keys)
            self.assertIn("total_return", remediation_keys)

    def test_build_go_live_package_blocks_on_reconciliation_anomalies(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            batch_summary_path = root / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "completed_count": 30,
                        "error_count": 0,
                        "performance": {"total_return": 0.12, "sharpe": 1.3, "max_drawdown": -0.08},
                    }
                ),
                encoding="utf-8",
            )

            readiness = LiveReadinessReport(passed=True, checks=[])
            readiness_path = root / "readiness.json"
            readiness.write_json(str(readiness_path))

            checklist = LiveTradingChecklist.default()
            for item in checklist.items:
                checklist.mark(item.key, completed=True, notes="ok")
            checklist_path = root / "checklist.json"
            checklist.write_json(str(checklist_path))

            live_smoke_result_path = root / "live_smoke_result.json"
            live_smoke_result_path.write_text(
                json.dumps(
                    {
                        "trade_date": "2026-03-29",
                        "approval_status": "submitted",
                        "watchlist_summary": {"ticker_count": 1, "rating_counts": {"HOLD": 1}},
                        "reconciliation_summary": {"status": "needs_review", "anomaly_flags": ["nav_mismatch"]},
                        "reconciliation_artifact_paths": {"reconciliation_report_json": "c.json"},
                    }
                ),
                encoding="utf-8",
            )
            (root / "live_path_regression.json").write_text(
                json.dumps(
                    {
                        "summary": {
                            "comparable_cases": 1,
                            "exact_rating_agreement_rate": 1.0,
                            "direction_agreement_rate": 1.0,
                            "full_errors": 0,
                            "fast_errors": 0,
                            "full_timeouts": 0,
                            "fast_timeouts": 0,
                        }
                    }
                ),
                encoding="utf-8",
            )

            with patch("cli.paper_ops._repo_root", return_value=root):
                result = build_go_live_package(
                    output_dir=root / "package",
                    batch_summary_path=batch_summary_path,
                    readiness_report_path=readiness_path,
                    compare_live_regression_path=root / "live_path_regression.json",
                    live_smoke_result_path=live_smoke_result_path,
                    checklist_path=checklist_path,
                )

            package_payload = json.loads(Path(result["go_live_package_json"]).read_text(encoding="utf-8"))
            self.assertEqual(result["overall_status"], "not_ready")
            self.assertIn("nav_mismatch", package_payload["failed_reconciliation_flags"])

    def test_build_go_live_package_applies_readiness_gate_to_checklist(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            batch_summary_path = root / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "completed_count": 30,
                        "error_count": 0,
                        "performance": {"total_return": 0.12, "sharpe": 1.3, "max_drawdown": -0.08},
                    }
                ),
                encoding="utf-8",
            )

            readiness = LiveReadinessReport(
                passed=True,
                checks=[
                    type("_Check", (), {
                        "name": "shadow_drift",
                        "passed": True,
                        "observed": 0.0,
                        "threshold": 25.0,
                        "comparator": "<=",
                        "message": "ok",
                        "to_dict": lambda self: {
                            "name": "shadow_drift",
                            "passed": True,
                            "observed": 0.0,
                            "threshold": 25.0,
                            "comparator": "<=",
                            "message": "ok",
                        },
                    })(),
                ],
            )
            readiness_path = root / "readiness.json"
            readiness.write_json(str(readiness_path))

            checklist = LiveTradingChecklist.default()
            checklist.mark("paper_validation", completed=False, notes="stale")
            checklist.mark("shadow_validation", completed=False, notes="stale")
            checklist_path = root / "checklist.json"
            checklist.write_json(str(checklist_path))

            live_smoke_result_path = root / "live_smoke_result.json"
            live_smoke_result_path.write_text(
                json.dumps(
                    {
                        "trade_date": "2026-03-29",
                        "approval_status": "pending",
                        "watchlist_summary": {"ticker_count": 1, "rating_counts": {"HOLD": 1}},
                        "reconciliation_summary": {"status": "matched", "anomaly_flags": []},
                    }
                ),
                encoding="utf-8",
            )
            (root / "live_path_regression.json").write_text(
                json.dumps(
                    {
                        "summary": {
                            "comparable_cases": 1,
                            "exact_rating_agreement_rate": 1.0,
                            "direction_agreement_rate": 1.0,
                            "full_errors": 0,
                            "fast_errors": 0,
                            "full_timeouts": 0,
                            "fast_timeouts": 0,
                        }
                    }
                ),
                encoding="utf-8",
            )

            with patch("cli.paper_ops._repo_root", return_value=root):
                result = build_go_live_package(
                    output_dir=root / "package",
                    batch_summary_path=batch_summary_path,
                    readiness_report_path=readiness_path,
                    compare_live_regression_path=root / "live_path_regression.json",
                    live_smoke_result_path=live_smoke_result_path,
                    checklist_path=checklist_path,
                )

            package_payload = json.loads(Path(result["go_live_package_json"]).read_text(encoding="utf-8"))
            shadow_item = next(item for item in package_payload["checklist"]["items"] if item["key"] == "shadow_validation")
            paper_item = next(item for item in package_payload["checklist"]["items"] if item["key"] == "paper_validation")
            self.assertTrue(shadow_item["completed"])
            self.assertTrue(paper_item["completed"])
            persisted = json.loads(checklist_path.read_text(encoding="utf-8"))
            persisted_shadow = next(item for item in persisted["items"] if item["key"] == "shadow_validation")
            self.assertTrue(persisted_shadow["completed"])
            self.assertTrue(package_payload["readiness_gate"]["shadow_passed"])

    def test_build_go_live_package_includes_learning_remediation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            batch_summary_path = root / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "completed_count": 30,
                        "error_count": 0,
                        "performance": {"total_return": 0.12, "sharpe": 1.3, "max_drawdown": -0.08},
                    }
                ),
                encoding="utf-8",
            )

            readiness = LiveReadinessReport(passed=True, checks=[])
            readiness_path = root / "readiness.json"
            readiness.write_json(str(readiness_path))

            checklist = LiveTradingChecklist.default()
            for item in checklist.items:
                checklist.mark(item.key, completed=True, notes="ok")
            checklist_path = root / "checklist.json"
            checklist.write_json(str(checklist_path))

            live_smoke_result_path = root / "live_smoke_result.json"
            live_smoke_result_path.write_text(
                json.dumps(
                    {
                        "trade_date": "2026-03-29",
                        "approval_status": "submitted",
                        "watchlist_summary": {"ticker_count": 1, "rating_counts": {"HOLD": 1}},
                        "reconciliation_summary": {"status": "matched", "anomaly_flags": []},
                        "learning_control_state": {
                            "hard_block_learning_alerts": [
                                {"severity": "high", "key": "low_win_rate"}
                            ]
                        },
                        "kill_switch_state": {"active": True},
                    }
                ),
                encoding="utf-8",
            )
            (root / "live_path_regression.json").write_text(
                json.dumps(
                    {
                        "summary": {
                            "comparable_cases": 1,
                            "exact_rating_agreement_rate": 1.0,
                            "direction_agreement_rate": 1.0,
                            "full_errors": 0,
                            "fast_errors": 0,
                            "full_timeouts": 0,
                            "fast_timeouts": 0,
                        }
                    }
                ),
                encoding="utf-8",
            )

            with patch("cli.paper_ops._repo_root", return_value=root):
                result = build_go_live_package(
                    output_dir=root / "package",
                    batch_summary_path=batch_summary_path,
                    readiness_report_path=readiness_path,
                    compare_live_regression_path=root / "live_path_regression.json",
                    live_smoke_result_path=live_smoke_result_path,
                    checklist_path=checklist_path,
                )

            package_payload = json.loads(Path(result["go_live_package_json"]).read_text(encoding="utf-8"))
            self.assertIn("learning_alerts", package_payload["failed_learning_checks"])
            self.assertIn("learning_kill_switch", package_payload["failed_learning_checks"])
            remediation_keys = [item["key"] for item in package_payload["remediation_plan"]]
            self.assertIn("learning_alerts", remediation_keys)
            self.assertIn("learning_kill_switch", remediation_keys)

    def test_build_go_live_package_requires_live_path_regression(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            batch_summary_path = root / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "completed_count": 30,
                        "error_count": 0,
                        "performance": {"total_return": 0.12, "sharpe": 1.3, "max_drawdown": -0.08},
                    }
                ),
                encoding="utf-8",
            )
            readiness = LiveReadinessReport(passed=True, checks=[])
            readiness_path = root / "readiness.json"
            readiness.write_json(str(readiness_path))
            checklist = LiveTradingChecklist.default()
            for item in checklist.items:
                checklist.mark(item.key, completed=True, notes="ok")
            checklist_path = root / "checklist.json"
            checklist.write_json(str(checklist_path))
            live_smoke_result_path = root / "live_smoke_result.json"
            live_smoke_result_path.write_text(
                json.dumps(
                    {
                        "trade_date": "2026-03-29",
                        "approval_status": "submitted",
                        "watchlist_summary": {"ticker_count": 1, "rating_counts": {"HOLD": 1}},
                        "reconciliation_summary": {"status": "matched", "anomaly_flags": []},
                    }
                ),
                encoding="utf-8",
            )

            with patch("cli.paper_ops._repo_root", return_value=root):
                result = build_go_live_package(
                    output_dir=root / "package",
                    batch_summary_path=batch_summary_path,
                    readiness_report_path=readiness_path,
                    compare_live_regression_path=None,
                    live_smoke_result_path=live_smoke_result_path,
                    checklist_path=checklist_path,
                )

            package_payload = json.loads(Path(result["go_live_package_json"]).read_text(encoding="utf-8"))
            self.assertEqual(result["overall_status"], "not_ready")
            self.assertIn("missing_live_path_regression", package_payload["live_path_regression"]["failed_checks"])

    def test_build_live_readiness_report_from_artifacts_can_filter_recent_shadow_days(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            batch_summary_path = root / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "completed_count": 30,
                        "performance": {"total_return": 0.12, "sharpe": 1.3, "max_drawdown": -0.08},
                        "total_primary_signal_count": 80,
                        "total_fallback_signal_count": 10,
                    }
                ),
                encoding="utf-8",
            )
            shadow_db_path = root / "shadow.db"

            from tradingagents.storage import ShadowStore

            store = ShadowStore(str(shadow_db_path))
            store.write_drifts(
                [
                    DriftRecord(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        measured_at="2026-03-01T09:31:00Z",
                        expected_price=100.0,
                        observed_price=100.1,
                        raw_drift_bps=10.0,
                        adverse_drift_bps=10.0,
                        generated_at="2026-03-01T09:00:00Z",
                    ),
                    DriftRecord(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        measured_at="2026-03-29T09:31:00Z",
                        expected_price=100.0,
                        observed_price=100.2,
                        raw_drift_bps=20.0,
                        adverse_drift_bps=20.0,
                        generated_at="2026-03-29T09:00:00Z",
                    ),
                ]
            )

            _summary, report = build_live_readiness_report_from_artifacts(
                batch_summary_path=batch_summary_path,
                shadow_db_path=shadow_db_path,
                shadow_recent_days=7,
                reference_time_utc=datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc),
            )

        shadow_check = next(check for check in report.checks if check.name == "shadow_drift")
        self.assertEqual(shadow_check.observed, 20.0)

    def test_build_live_readiness_ignores_cross_trade_date_shadow_remeasurements(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            batch_summary_path = root / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "completed_count": 30,
                        "performance": {"total_return": 0.12, "sharpe": 1.3, "max_drawdown": -0.08},
                        "trade_activity": {
                            "days_with_trade_evidence": 12,
                            "days_with_executions": 6,
                            "trade_evidence_day_ratio": 0.4,
                            "avg_gross_exposure_ratio": 0.32,
                        },
                        "total_primary_signal_count": 80,
                        "total_fallback_signal_count": 10,
                    }
                ),
                encoding="utf-8",
            )
            shadow_db_path = root / "shadow.db"

            from tradingagents.storage import ShadowStore
            from tradingagents.live.shadow import ShadowOrderProposal
            from tradingagents.signals import EntryTiming

            store = ShadowStore(str(shadow_db_path))
            store.write_proposals(
                [
                    ShadowOrderProposal(
                        ticker="SH",
                        side=OrderSide.BUY,
                        quantity_hint=1.0,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        generated_at="2026-04-02T09:00:00Z",
                        expected_price=37.7,
                        signal_metadata={},
                    )
                ]
            )
            store.write_drifts(
                [
                    DriftRecord(
                        ticker="SH",
                        side=OrderSide.BUY,
                        measured_at="2026-04-02T10:00:00Z",
                        expected_price=37.7,
                        observed_price=37.7,
                        raw_drift_bps=0.0,
                        adverse_drift_bps=0.0,
                        generated_at="2026-04-02T09:00:00Z",
                    ),
                    DriftRecord(
                        ticker="SH",
                        side=OrderSide.BUY,
                        measured_at="2026-04-04T02:01:33Z",
                        expected_price=37.7,
                        observed_price=38.16,
                        raw_drift_bps=122.015915,
                        adverse_drift_bps=122.015915,
                        generated_at="2026-04-02T09:00:00Z",
                    ),
                ]
            )

            _summary, report = build_live_readiness_report_from_artifacts(
                batch_summary_path=batch_summary_path,
                shadow_db_path=shadow_db_path,
                shadow_recent_days=30,
                reference_time_utc=datetime(2026, 4, 4, 3, 0, 0, tzinfo=timezone.utc),
            )

        shadow_check = next(check for check in report.checks if check.name == "shadow_drift")
        self.assertEqual(shadow_check.observed, 0.0)

    def test_build_live_readiness_accepts_successful_no_proposal_shadow_measure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            batch_summary_path = root / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "completed_count": 30,
                        "performance": {"total_return": 0.12, "sharpe": 1.3, "max_drawdown": -0.08},
                        "after_cost_performance": {
                            "total_return": 0.12,
                            "excess_total_return": 0.05,
                            "sharpe": 1.3,
                            "max_drawdown": -0.08,
                        },
                        "turnover_summary": {"avg_daily_turnover_ratio": 0.12},
                        "trade_activity": {
                            "days_with_trade_evidence": 12,
                            "days_with_executions": 6,
                            "trade_evidence_day_ratio": 0.4,
                            "avg_gross_exposure_ratio": 0.32,
                        },
                        "cost_stress_summary": {"performance": {"excess_total_return": 0.02}},
                        "total_primary_signal_count": 80,
                        "total_fallback_signal_count": 10,
                    }
                ),
                encoding="utf-8",
            )
            shadow_db_path = root / "shadow.db"
            shadow_db_path.touch()
            (root / "shadow_cycle_journal.jsonl").write_text(
                json.dumps(
                    {
                        "mode": "measure",
                        "status": "ok",
                        "measured_at": "2026-04-10T12:31:41Z",
                        "measure_result": {
                            "status": "ok",
                            "no_proposal_batch": True,
                            "proposal_count": 0,
                            "drift_count": 0,
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            _summary, report = build_live_readiness_report_from_artifacts(
                batch_summary_path=batch_summary_path,
                shadow_db_path=shadow_db_path,
                shadow_recent_days=30,
                reference_time_utc=datetime(2026, 4, 10, 13, 0, 0, tzinfo=timezone.utc),
            )

        shadow_check = next(check for check in report.checks if check.name == "shadow_drift")
        self.assertTrue(shadow_check.passed)
        self.assertEqual(shadow_check.observed, 0.0)
        self.assertTrue(report.passed)

    def test_build_risk_calibration_report_can_recommend_hedge_and_beta_changes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            batch_summary_path = root / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "completed_count": 20,
                        "after_cost_performance": {
                            "excess_total_return": -0.01,
                            "max_drawdown": -0.09,
                        },
                        "beta_hedge_summary": {
                            "beta_cap_triggered_ratio": 0.4,
                            "avg_abs_projected_portfolio_beta": 0.28,
                            "max_projected_portfolio_beta": 0.61,
                            "hedge_day_ratio": 0.35,
                            "max_hedge_target_weight": 0.12,
                        },
                    }
                ),
                encoding="utf-8",
            )
            live_smoke_result_path = root / "live_smoke_result.json"
            live_smoke_result_path.write_text(
                json.dumps(
                    {
                        "risk_runtime": {"projected_portfolio_beta": 0.62},
                        "watchlist_summary": {
                            "hedge_summary": {"signal_count": 1, "target_weight_hint_sum": 0.12}
                        },
                    }
                ),
                encoding="utf-8",
            )
            shadow_summary_path = root / "shadow_summary.json"
            shadow_summary_path.write_text(
                json.dumps(
                    {
                        "drift_count": 5,
                        "drift_summary": {"mean_adverse_drift_bps": 10.0},
                    }
                ),
                encoding="utf-8",
            )
            output_path = root / "risk_calibration_report.json"

            report = build_risk_calibration_report(
                batch_summary_path=batch_summary_path,
                live_smoke_result_path=live_smoke_result_path,
                shadow_summary_path=shadow_summary_path,
                current_max_portfolio_beta=0.65,
                current_max_inverse_hedge_weight=0.12,
                output_path=output_path,
            )
            self.assertTrue(output_path.exists())
            self.assertEqual(report["recommendations"]["max_portfolio_beta"]["action"], "tighten")
            self.assertEqual(report["recommendations"]["max_inverse_hedge_weight"]["action"], "loosen")
            self.assertLess(report["suggested_parameter_overrides"]["max_portfolio_beta"], 0.65)
            self.assertGreaterEqual(report["suggested_parameter_overrides"]["max_inverse_hedge_weight"], 0.12)


if __name__ == "__main__":
    unittest.main()
