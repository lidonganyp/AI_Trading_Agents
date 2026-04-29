import json
import time
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tradingagents.reporting import build_user_dashboard
from tradingagents.reporting.user_dashboard import (
    build_ticker_detail_payload,
    build_user_dashboard_payload,
    _safe_dashboard_payload,
)


class UserDashboardTests(unittest.TestCase):
    def test_build_user_dashboard_writes_html_and_data(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            live_smoke_path = root / "live_smoke_result.json"
            batch_summary_path = root / "batch_summary.json"
            go_live_package_path = root / "go_live_package.json"
            ops_status_path = root / "ops_status.json"
            regression_path = root / "live_path_regression.json"
            watchlist_summary_path = root / "watchlist_summary.json"
            queue_path = root / "approval_queue.json"

            watchlist_summary_path.write_text(
                json.dumps(
                    {
                        "ticker_count": 2,
                        "actionable_tickers": ["NVDA"],
                        "no_action_tickers": ["MSFT"],
                        "rating_counts": {"BUY": 1, "HOLD": 1},
                        "rows": [
                            {
                                "ticker": "NVDA",
                                "rating": "BUY",
                                "confidence": 0.8,
                                "entry_timing": "next_open",
                                "source": "portfolio_manager",
                                "target_weight_hint": 0.1,
                                "order_side": "BUY",
                                "order_quantity_hint": 5,
                            },
                            {
                                "ticker": "MSFT",
                                "rating": "HOLD",
                                "confidence": 0.6,
                                "entry_timing": "no_action",
                                "source": "portfolio_manager",
                                "target_weight_hint": None,
                                "order_side": None,
                                "order_quantity_hint": None,
                            },
                        ],
                        "top_conviction": [{"ticker": "NVDA", "rating": "BUY", "confidence": 0.8}],
                    }
                ),
                encoding="utf-8",
            )
            queue_path.write_text(
                json.dumps(
                    [
                        {
                            "request_id": "req-1",
                            "trade_date": "2026-03-29",
                            "created_at_utc": "2026-03-29T00:00:00Z",
                            "status": "approved",
                            "orders": [],
                            "notes": "manual approval completed",
                            "submission_records": [],
                            "last_error": None,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            live_smoke_path.write_text(
                json.dumps(
                    {
                        "trade_date": "2026-03-29",
                        "approval_status": "pending",
                        "approval_queue_path": str(queue_path),
                        "approval_request_id": "req-1",
                        "order_count": 1,
                        "effective_tickers": ["NVDA", "MSFT"],
                        "quotes": {
                            "NVDA": {"price": 110.0, "previous_close": 100.0},
                            "MSFT": {"price": 200.0, "previous_close": 200.0},
                        },
                        "account_state": {"cash": 100000.0, "nav": 100500.0},
                        "account_sync": {"nav_diff": 0.0},
                        "reconciliation_summary": {
                            "status": "matched",
                            "projected_target_difference": {"status": "needs_rebalance"},
                        },
                        "broker_snapshot": {"cash": 100000.0, "buying_power": 200000.0, "trading_blocked": False},
                        "runtime_contract": {"mode": {"name": "live_smoke"}},
                        "watchlist_artifact_paths": {"watchlist_summary_json": str(watchlist_summary_path)},
                    }
                ),
                encoding="utf-8",
            )
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "completed_count": 20,
                        "total_primary_signal_count": 20,
                        "total_fallback_signal_count": 2,
                        "native_long_quality_summary": {
                            "enabled_days": 5,
                            "days_with_buyish_quality": 3,
                            "avg_buyish_count": 1.2,
                            "tier_counts": {"strong": 3, "neutral": 2},
                        },
                        "performance": {
                            "total_return": 0.12,
                            "excess_total_return": 0.05,
                            "sharpe": 1.4,
                            "max_drawdown": -0.08,
                            "annualized_volatility": 0.2,
                        },
                        "runtime_contract": {"mode": {"name": "paper"}},
                    }
                ),
                encoding="utf-8",
            )
            go_live_package_path.write_text(
                json.dumps(
                    {
                        "overall_status": "not_ready",
                        "checklist_ready": True,
                        "failed_readiness_checks": ["shadow_drift"],
                        "failed_reconciliation_flags": [],
                        "readiness_report": {
                            "checks": [
                                {
                                    "name": "shadow_drift",
                                    "passed": False,
                                    "observed": None,
                                    "threshold": 25.0,
                                    "comparator": "<=",
                                    "message": "missing shadow drift",
                                }
                            ]
                        },
                        "remediation_plan": [
                            {
                                "priority": "high",
                                "action": "Collect more shadow drift data.",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            ops_status_path.write_text(
                json.dumps(
                    {
                        "trade_date_et": "2026-03-29",
                        "automation_health": "ok",
                        "go_live_status": "not_ready",
                        "shadow": {"status": "pending"},
                        "live_path_regression": {"status": "ok"},
                        "go_live_package": {"status": "ok"},
                        "mainline": {
                            "status": "ok",
                            "current_phase": "shadow_ready",
                            "selected_candidate_label": "v4_clean",
                            "selected_candidate_comparison_mainline_ready": True,
                            "mainline_ready_candidate_labels": ["v4_clean", "v3_safe"],
                        },
                        "blockers": [],
                        "warnings": [],
                        "notes": ["outside_trading_day"],
                    }
                ),
                encoding="utf-8",
            )
            regression_path.write_text(
                json.dumps(
                    {
                        "summary": {
                            "comparable_cases": 4,
                            "exact_rating_agreement_rate": 1.0,
                            "direction_agreement_rate": 1.0,
                        }
                    }
                ),
                encoding="utf-8",
            )

            result = build_user_dashboard(
                output_dir=root / "dashboard",
                live_smoke_result_path=live_smoke_path,
                batch_summary_path=batch_summary_path,
                go_live_package_path=go_live_package_path,
                ops_status_path=ops_status_path,
                live_path_regression_path=regression_path,
            )

            html_path = Path(result["html_path"])
            data_path = Path(result["data_path"])
            self.assertTrue(html_path.exists())
            self.assertTrue(data_path.exists())
            html_text = html_path.read_text(encoding="utf-8")
            self.assertIn("TradingAgents 动态看盘面板", html_text)
            self.assertIn("NVDA", html_text)
            self.assertIn("纸面收益", html_text)
            self.assertIn("学习引擎状态", html_text)
            self.assertIn("目标对账", html_text)
            payload = json.loads(data_path.read_text(encoding="utf-8"))
            self.assertEqual(
                payload["native_long_quality_summary"]["tier_counts"]["strong"],
                3,
            )
            self.assertEqual(payload["runtime_contract"]["paper"]["mode"]["name"], "paper")
            self.assertEqual(payload["runtime_contract"]["live"]["mode"]["name"], "live_smoke")
            self.assertEqual(
                payload["live_smoke"]["reconciliation_summary"]["projected_target_difference"]["status"],
                "needs_rebalance",
            )
            self.assertEqual(payload["approval_status"], "approved")
            self.assertEqual(payload["mainline_status"]["selected_candidate_label"], "v4_clean")
            self.assertTrue(payload["mainline_status"]["selected_candidate_comparison_mainline_ready"])
            self.assertEqual(
                payload["mainline_status"]["mainline_ready_candidate_labels"],
                ["v4_clean", "v3_safe"],
            )
            self.assertIn("主线状态", html_text)
            self.assertEqual(payload["live_smoke"]["approval_status"], "approved")
            self.assertEqual(
                payload["live_smoke"]["projected_target_difference"]["status"],
                "needs_rebalance",
            )

    def test_build_user_dashboard_payload_prefers_latest_live_and_batch_artifacts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_root = Path(temp_dir)
            (repo_root / "scripts").mkdir(parents=True, exist_ok=True)
            (repo_root / "scripts" / "ops_daily.env").write_text(
                "\n".join(
                    [
                        'LIVE_SMOKE_RESULT_PATH="./live_runs/fixed/live_smoke_result.json"',
                        'BATCH_SUMMARY_PATH="./paper_runs/fixed/batch_summary.json"',
                        'TRADINGAGENTS_EXPERIENCE_DB_PATH="./results/learning/fixed/experience.db"',
                        'TRADINGAGENTS_META_MODEL_PATH="./results/learning/fixed/meta_model.json"',
                        'TRADINGAGENTS_CHALLENGER_META_MODEL_PATH="./results/learning/fixed/meta_model_challenger.json"',
                        'GO_LIVE_PACKAGE_DIR="./go_live_packages/daily"',
                        'LIVE_PATH_REGRESSION_DIR="./mode_compare/live_path_regression_daily"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            fixed_live = repo_root / "live_runs" / "fixed" / "live_smoke_result.json"
            fixed_live.parent.mkdir(parents=True, exist_ok=True)
            fixed_live.write_text(json.dumps({"trade_date": "2026-03-28"}), encoding="utf-8")
            latest_live = repo_root / "live_runs" / "latest_real" / "live_smoke_result.json"
            latest_live.parent.mkdir(parents=True, exist_ok=True)
            time.sleep(0.02)
            latest_live.write_text(
                json.dumps({"trade_date": "2026-03-30", "watchlist_artifact_paths": {}}),
                encoding="utf-8",
            )

            fixed_batch = repo_root / "paper_runs" / "fixed" / "batch_summary.json"
            fixed_batch.parent.mkdir(parents=True, exist_ok=True)
            fixed_batch.write_text(json.dumps({"completed_count": 5, "performance": {}}), encoding="utf-8")
            latest_batch = repo_root / "paper_runs" / "latest_real" / "batch_summary.json"
            latest_batch.parent.mkdir(parents=True, exist_ok=True)
            time.sleep(0.02)
            latest_batch.write_text(json.dumps({"completed_count": 33, "performance": {}}), encoding="utf-8")

            go_live = repo_root / "go_live_packages" / "daily" / "go_live_package.json"
            go_live.parent.mkdir(parents=True, exist_ok=True)
            go_live.write_text(json.dumps({"overall_status": "not_ready", "readiness_report": {"checks": []}}), encoding="utf-8")
            ops_status = repo_root / "results" / "automation_logs" / "ops_status.json"
            ops_status.parent.mkdir(parents=True, exist_ok=True)
            ops_status.write_text(json.dumps({"automation_health": "ok", "trade_date_et": "2026-03-30"}), encoding="utf-8")
            regression = repo_root / "mode_compare" / "live_path_regression_daily" / "live_path_regression.json"
            regression.parent.mkdir(parents=True, exist_ok=True)
            regression.write_text(json.dumps({"summary": {}}), encoding="utf-8")

            with patch("tradingagents.reporting.user_dashboard._repo_root", return_value=repo_root):
                with patch(
                    "tradingagents.learning.build_learning_monitor_payload",
                    return_value={"online_metrics": {}},
                ):
                    payload = build_user_dashboard_payload()

        self.assertEqual(payload["trade_date"], "2026-03-28")
        self.assertEqual(payload["paper_completed_count"], 5)
        self.assertTrue(payload["artifact_paths"]["live_smoke_result_path"].endswith("fixed/live_smoke_result.json"))
        self.assertTrue(payload["artifact_paths"]["batch_summary_path"].endswith("fixed/batch_summary.json"))
        self.assertTrue(payload["artifact_paths"]["experience_db_path"].endswith("results/learning/fixed/experience.db"))
        self.assertTrue(payload["artifact_paths"]["meta_model_path"].endswith("results/learning/fixed/meta_model.json"))
        self.assertTrue(
            payload["artifact_paths"]["challenger_meta_model_path"].endswith(
                "results/learning/fixed/meta_model_challenger.json"
            )
        )

    def test_build_user_dashboard_payload_prefers_live_learning_source_artifacts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_root = Path(temp_dir)
            (repo_root / "scripts").mkdir(parents=True, exist_ok=True)
            (repo_root / "scripts" / "ops_daily.env").write_text(
                "\n".join(
                    [
                        'LIVE_SMOKE_RESULT_PATH="./live_runs/fixed/live_smoke_result.json"',
                        'BATCH_SUMMARY_PATH="./paper_runs/fixed/batch_summary.json"',
                        'TRADINGAGENTS_EXPERIENCE_DB_PATH="./results/learning/env/experience.db"',
                        'TRADINGAGENTS_META_MODEL_PATH="./results/learning/env/meta_model.json"',
                        'TRADINGAGENTS_CHALLENGER_META_MODEL_PATH="./results/learning/env/meta_model_challenger.json"',
                        'GO_LIVE_PACKAGE_DIR="./go_live_packages/daily"',
                        'LIVE_PATH_REGRESSION_DIR="./mode_compare/live_path_regression_daily"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            live_learning_dir = repo_root / "live_runs" / "daily"
            live_learning_dir.mkdir(parents=True, exist_ok=True)
            history_path = live_learning_dir / "learning_metrics_history.jsonl"
            history_path.write_text(json.dumps({"trade_date": "2026-03-28"}) + "\n", encoding="utf-8")

            fixed_live = repo_root / "live_runs" / "fixed" / "live_smoke_result.json"
            fixed_live.parent.mkdir(parents=True, exist_ok=True)
            fixed_live.write_text(
                json.dumps(
                    {
                        "trade_date": "2026-03-28",
                        "learning_source_artifact_paths": {
                            "experience_db_path": str(live_learning_dir / "experience.db"),
                            "meta_model_path": str(live_learning_dir / "meta_model.json"),
                            "challenger_meta_model_path": str(live_learning_dir / "meta_model_challenger.json"),
                        },
                        "learning_artifact_paths": {
                            "learning_metrics_history_jsonl": str(history_path),
                        },
                    }
                ),
                encoding="utf-8",
            )
            fixed_batch = repo_root / "paper_runs" / "fixed" / "batch_summary.json"
            fixed_batch.parent.mkdir(parents=True, exist_ok=True)
            fixed_batch.write_text(json.dumps({"completed_count": 5, "performance": {}}), encoding="utf-8")
            go_live = repo_root / "go_live_packages" / "daily" / "go_live_package.json"
            go_live.parent.mkdir(parents=True, exist_ok=True)
            go_live.write_text(json.dumps({"overall_status": "not_ready", "readiness_report": {"checks": []}}), encoding="utf-8")
            ops_status = repo_root / "results" / "automation_logs" / "ops_status.json"
            ops_status.parent.mkdir(parents=True, exist_ok=True)
            ops_status.write_text(json.dumps({"automation_health": "ok", "trade_date_et": "2026-03-28"}), encoding="utf-8")
            regression = repo_root / "mode_compare" / "live_path_regression_daily" / "live_path_regression.json"
            regression.parent.mkdir(parents=True, exist_ok=True)
            regression.write_text(json.dumps({"summary": {}}), encoding="utf-8")

            with patch("tradingagents.reporting.user_dashboard._repo_root", return_value=repo_root):
                with patch(
                    "tradingagents.learning.build_learning_monitor_payload",
                    return_value={"online_metrics": {}},
                ) as mock_monitor:
                    payload = build_user_dashboard_payload()

        self.assertEqual(
            mock_monitor.call_args.kwargs["experience_db_path"],
            (repo_root / "live_runs" / "daily" / "experience.db").resolve(),
        )
        self.assertEqual(
            mock_monitor.call_args.kwargs["meta_model_path"],
            (repo_root / "live_runs" / "daily" / "meta_model.json").resolve(),
        )
        self.assertEqual(
            mock_monitor.call_args.kwargs["challenger_model_path"],
            (repo_root / "live_runs" / "daily" / "meta_model_challenger.json").resolve(),
        )
        self.assertTrue(payload["artifact_paths"]["experience_db_path"].endswith("live_runs/daily/experience.db"))
        self.assertTrue(payload["artifact_paths"]["meta_model_path"].endswith("live_runs/daily/meta_model.json"))
        self.assertTrue(
            payload["artifact_paths"]["challenger_meta_model_path"].endswith(
                "live_runs/daily/meta_model_challenger.json"
            )
        )
        self.assertTrue(
            payload["artifact_paths"]["learning_metrics_history_path"].endswith(
                "live_runs/daily/learning_metrics_history.jsonl"
            )
        )

    def test_safe_dashboard_payload_falls_back_when_builder_raises(self):
        fallback = {"trade_date": "2026-03-29", "dashboard_service_error": None}
        payload = _safe_dashboard_payload(
            lambda: (_ for _ in ()).throw(RuntimeError("broken source")),
            previous_payload=fallback,
        )
        self.assertEqual(payload["trade_date"], "2026-03-29")
        self.assertEqual(payload["dashboard_service_error"], "broken source")

    def test_build_user_dashboard_payload_handles_broken_snapshot_db(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            live_smoke_path = root / "live_smoke_result.json"
            batch_summary_path = root / "batch_summary.json"
            go_live_package_path = root / "go_live_package.json"
            ops_status_path = root / "ops_status.json"
            regression_path = root / "live_path_regression.json"

            live_smoke_path.write_text(json.dumps({"trade_date": "2026-03-29"}), encoding="utf-8")
            batch_summary_path.write_text(json.dumps({"completed_count": 9, "performance": {}}), encoding="utf-8")
            (root / "paper_snapshots.db").write_text("not-a-sqlite-db", encoding="utf-8")
            go_live_package_path.write_text(json.dumps({"overall_status": "not_ready", "readiness_report": {"checks": []}}), encoding="utf-8")
            ops_status_path.write_text(json.dumps({"automation_health": "ok", "trade_date_et": "2026-03-29"}), encoding="utf-8")
            regression_path.write_text(json.dumps({"summary": {}}), encoding="utf-8")

            payload = build_user_dashboard_payload(
                live_smoke_result_path=live_smoke_path,
                batch_summary_path=batch_summary_path,
                go_live_package_path=go_live_package_path,
                ops_status_path=ops_status_path,
                live_path_regression_path=regression_path,
            )

        self.assertEqual(payload["nav_curve"], [])
        self.assertEqual(payload["paper_completed_count"], 9)
        self.assertIn("learning_monitor", payload)
        self.assertIn("online_metrics", payload["learning_monitor"])
        self.assertIn("learning_history", payload)

    def test_build_ticker_detail_payload_uses_base_payload_and_trend_loader(self):
        base_payload = {
            "trade_date": "2026-03-29",
            "ticker_insights": [
                {
                    "ticker": "NVDA",
                    "rating": "HOLD",
                    "confidence": 0.7,
                    "entry_timing": "no_action",
                    "source": "portfolio_manager",
                    "price": 110.0,
                    "previous_close": 100.0,
                    "change_pct": 0.1,
                    "rationale": ["research short circuit"],
                    "optimized_reference": {
                        "optimized": {"thesis": "optimized thesis"},
                        "reference": {"thesis": "reference thesis"},
                    },
                    "metadata": {
                        "execution_profile": {"total_duration_seconds": 0.2},
                    },
                }
            ],
        }
        trend_points = [
            {"date": "2026-03-20", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 10},
            {"date": "2026-03-21", "open": 101.0, "high": 102.0, "low": 100.0, "close": 101.0, "volume": 10},
            {"date": "2026-03-24", "open": 102.0, "high": 103.0, "low": 101.0, "close": 102.0, "volume": 10},
            {"date": "2026-03-25", "open": 103.0, "high": 104.0, "low": 102.0, "close": 103.0, "volume": 10},
            {"date": "2026-03-26", "open": 104.0, "high": 105.0, "low": 103.0, "close": 104.0, "volume": 10},
            {"date": "2026-03-27", "open": 105.0, "high": 106.0, "low": 104.0, "close": 105.0, "volume": 10},
        ]

        with patch(
            "tradingagents.reporting.user_dashboard._load_recent_ticker_trend",
            return_value=(trend_points, None),
        ):
            payload = build_ticker_detail_payload(
                base_payload=base_payload,
                ticker="NVDA",
            )

        self.assertTrue(payload["found"])
        self.assertEqual(payload["ticker"], "NVDA")
        self.assertEqual(payload["market"]["latest_close"], 105.0)
        self.assertEqual(payload["market"]["twenty_day_high"], 106.0)
        self.assertEqual(payload["optimized_reference"]["optimized"]["thesis"], "optimized thesis")
        self.assertIsNone(payload["trend_error"])

    def test_build_ticker_detail_payload_exposes_trend_error(self):
        base_payload = {
            "trade_date": "2026-03-29",
            "ticker_insights": [
                {
                    "ticker": "NVDA",
                    "rating": "HOLD",
                    "confidence": 0.7,
                    "entry_timing": "no_action",
                    "source": "portfolio_manager",
                    "price": 110.0,
                    "previous_close": 100.0,
                    "change_pct": 0.1,
                    "rationale": [],
                    "optimized_reference": {},
                    "metadata": {},
                }
            ],
        }
        with patch(
            "tradingagents.reporting.user_dashboard._load_recent_ticker_trend",
            return_value=([], "data_source_error"),
        ):
            payload = build_ticker_detail_payload(
                base_payload=base_payload,
                ticker="NVDA",
            )

        self.assertEqual(payload["trend_points"], [])
        self.assertEqual(payload["trend_error"], "data_source_error")


if __name__ == "__main__":
    unittest.main()
