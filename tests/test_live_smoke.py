import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import json

from cli.paper_ops import (
    _apply_learning_portfolio_constraints_to_signals,
    _build_learning_control_state,
    _build_learning_kill_switch_state,
    build_reconciliation_summary,
    run_live_smoke,
    write_live_operator_artifacts,
)
from tradingagents.signals import EntryTiming, Signal, SignalRating


class _FakeBroker:
    def __init__(self, *args, **kwargs):
        pass

    def get_account_snapshot(self):
        return {
            "account_number": "ABC123",
            "status": "ACTIVE",
            "cash": 10_000.0,
            "market_value": 0.0,
            "nav": 10_000.0,
        }

    def get_positions(self):
        return []


class _FakeFeed:
    def __init__(self, *args, **kwargs):
        pass

    def get_quotes(self, tickers):
        return {
            ticker: {"symbol": ticker, "price": 100.0, "open": 99.0, "previous_close": 98.0}
            for ticker in tickers
        }


class _FakePrimaryProvider:
    def __init__(self, *args, **kwargs):
        pass


class _FakeFallbackProvider:
    def __init__(self, *args, **kwargs):
        pass


class _FakeHistoricalProvider:
    def __init__(self, *args, **kwargs):
        pass


class _FakeBatch:
    def __init__(self):
        self.signals = [
            Signal(
                ticker="NVDA",
                rating=SignalRating.BUY,
                confidence=0.9,
                target_weight_hint=0.1,
                metadata={"source": "primary_graph"},
            )
        ]
        self.errors = {}
        self.signal_generation_duration_seconds = 0.25
        self.primary_signal_count = 1
        self.fallback_signal_count = 0
        self.snapshot_cache_status_counts = {"hit": 3}
        self.signal_metadata_by_ticker = {"NVDA": {"source": "primary_graph"}}


class _FakeHybridProvider:
    def __init__(self, *args, **kwargs):
        pass

    def signals_for_date(self, trade_date):
        return _FakeBatch()


class _FakeWatchlistBatch:
    def __init__(self):
        self.signals = [
            Signal(
                ticker="NVDA",
                rating=SignalRating.BUY,
                confidence=0.91,
                target_weight_hint=0.1,
                metadata={"source": "primary_graph"},
            ),
            Signal(
                ticker="MSFT",
                rating=SignalRating.HOLD,
                confidence=0.63,
                entry_timing=EntryTiming.NO_ACTION,
                metadata={"source": "primary_graph"},
            ),
        ]
        self.errors = {}
        self.signal_generation_duration_seconds = 0.4
        self.primary_signal_count = 2
        self.fallback_signal_count = 0
        self.snapshot_cache_status_counts = {"hit": 6}
        self.signal_metadata_by_ticker = {
            "NVDA": {"source": "primary_graph", "execution_profile": {"total_duration_seconds": 0.2}},
            "MSFT": {"source": "primary_graph", "execution_profile": {"total_duration_seconds": 0.1}},
        }


class _FakeWatchlistProvider:
    def __init__(self, *args, **kwargs):
        pass

    def signals_for_date(self, trade_date):
        return _FakeWatchlistBatch()


class LiveSmokeTests(unittest.TestCase):
    def test_build_learning_control_state_blocks_on_persistent_suppressor_pressure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            history_path = Path(temp_dir) / "learning_metrics_history.jsonl"
            history_rows = [
                {
                    "trade_date": "2026-03-26",
                    "runtime_suppressor_summary": {
                        "overlay_applied_count": 4,
                        "suppressed_count": 3,
                        "suppressed_ratio": 0.75,
                    },
                },
                {
                    "trade_date": "2026-03-27",
                    "runtime_suppressor_summary": {
                        "overlay_applied_count": 4,
                        "suppressed_count": 3,
                        "suppressed_ratio": 0.75,
                    },
                },
                {
                    "trade_date": "2026-03-28",
                    "runtime_suppressor_summary": {
                        "overlay_applied_count": 4,
                        "suppressed_count": 4,
                        "suppressed_ratio": 1.0,
                    },
                },
            ]
            history_path.write_text(
                "\n".join(json.dumps(item, sort_keys=True) for item in history_rows) + "\n",
                encoding="utf-8",
            )

            with patch(
                "cli.paper_ops.build_learning_status",
                return_value={"online_metrics": {"recent_30d": {}, "alerts": []}},
            ), patch(
                "tradingagents.learning.infer_market_regime",
                return_value={"regime_key": "bull", "trend": "up", "high_volatility": False},
            ), patch(
                "cli.paper_ops._default_learning_history_path",
                return_value=history_path,
            ):
                control_state = _build_learning_control_state(
                    provider=object(),
                    trade_date="2026-03-29",
                )

        self.assertAlmostEqual(control_state["risk_scale"], 0.51)
        self.assertIn("recent_suppressor_pressure", control_state["reasons"])
        self.assertIn("persistent_suppressor_pressure", control_state["reasons"])
        self.assertEqual(control_state["suppressor_history_summary"]["consecutive_heavy_days"], 3)
        self.assertEqual(control_state["hard_block_learning_alerts"][0]["key"], "persistent_suppressor_pressure")

    def test_build_learning_control_state_uses_current_regime_suppressor_history(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            history_path = Path(temp_dir) / "learning_metrics_history.jsonl"
            history_rows = [
                {
                    "trade_date": "2026-03-24",
                    "market_regime_key": "bull",
                    "runtime_suppressor_summary": {
                        "overlay_applied_count": 4,
                        "suppressed_count": 3,
                        "suppressed_ratio": 0.75,
                    },
                },
                {
                    "trade_date": "2026-03-25",
                    "market_regime_key": "bull",
                    "runtime_suppressor_summary": {
                        "overlay_applied_count": 4,
                        "suppressed_count": 3,
                        "suppressed_ratio": 0.75,
                    },
                },
                {
                    "trade_date": "2026-03-26",
                    "market_regime_key": "bull",
                    "runtime_suppressor_summary": {
                        "overlay_applied_count": 4,
                        "suppressed_count": 4,
                        "suppressed_ratio": 1.0,
                    },
                },
                {
                    "trade_date": "2026-03-28",
                    "market_regime_key": "high_volatility",
                    "runtime_suppressor_summary": {
                        "overlay_applied_count": 4,
                        "suppressed_count": 1,
                        "suppressed_ratio": 0.25,
                    },
                },
            ]
            history_path.write_text(
                "\n".join(json.dumps(item, sort_keys=True) for item in history_rows) + "\n",
                encoding="utf-8",
            )

            with patch(
                "cli.paper_ops.build_learning_status",
                return_value={"online_metrics": {"recent_30d": {}, "alerts": []}},
            ), patch(
                "tradingagents.learning.infer_market_regime",
                return_value={"regime_key": "high_volatility", "trend": "up", "high_volatility": True},
            ), patch(
                "cli.paper_ops._default_learning_history_path",
                return_value=history_path,
            ):
                control_state = _build_learning_control_state(
                    provider=object(),
                    trade_date="2026-03-29",
                )

        self.assertAlmostEqual(control_state["risk_scale"], 0.65)
        self.assertNotIn("recent_suppressor_pressure", control_state["reasons"])
        self.assertNotIn("persistent_suppressor_pressure", control_state["reasons"])
        self.assertEqual(
            control_state["suppressor_history_summary"]["current_regime_summary"]["consecutive_heavy_days"],
            0,
        )
        self.assertEqual(
            control_state["suppressor_history_summary"]["regimes"]["bull"]["consecutive_heavy_days"],
            3,
        )
        self.assertEqual(control_state["hard_block_learning_alerts"], [])

    def test_build_learning_control_state_scales_on_high_vol_breakout_failure_history(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            history_path = Path(temp_dir) / "learning_metrics_history.jsonl"
            history_rows = [
                {
                    "trade_date": "2026-03-26",
                    "market_regime_key": "high_volatility",
                    "runtime_suppressor_summary": {
                        "overlay_applied_count": 4,
                        "suppressed_count": 1,
                        "suppressed_ratio": 0.25,
                        "suppressor_reason_counts": {
                            "high_volatility_breakout_suppressed": 1,
                        },
                    },
                },
                {
                    "trade_date": "2026-03-27",
                    "market_regime_key": "high_volatility",
                    "runtime_suppressor_summary": {
                        "overlay_applied_count": 4,
                        "suppressed_count": 1,
                        "suppressed_ratio": 0.25,
                        "suppressor_reason_counts": {
                            "high_volatility_breakout_suppressed": 1,
                        },
                    },
                },
            ]
            history_path.write_text(
                "\n".join(json.dumps(item, sort_keys=True) for item in history_rows) + "\n",
                encoding="utf-8",
            )

            with patch(
                "cli.paper_ops.build_learning_status",
                return_value={"online_metrics": {"recent_30d": {}, "alerts": []}},
            ), patch(
                "tradingagents.learning.infer_market_regime",
                return_value={"regime_key": "high_volatility", "trend": "up", "high_volatility": True},
            ), patch(
                "cli.paper_ops._default_learning_history_path",
                return_value=history_path,
            ):
                control_state = _build_learning_control_state(
                    provider=object(),
                    trade_date="2026-03-29",
                )

        self.assertAlmostEqual(control_state["risk_scale"], 0.52)
        self.assertIn("recent_high_vol_breakout_failures", control_state["reasons"])
        self.assertNotIn("recent_suppressor_pressure", control_state["reasons"])
        self.assertEqual(
            control_state["suppressor_history_summary"]["current_regime_summary"]["suppressor_reason_counts"][
                "high_volatility_breakout_suppressed"
            ],
            2,
        )
        self.assertEqual(control_state["hard_block_learning_alerts"], [])
        self.assertEqual(
            control_state["portfolio_constraints"]["breakout_max_target_weight_hint"],
            0.06,
        )

    def test_build_learning_control_state_ignores_online_penalties_when_actionable_sample_is_too_small(self):
        with patch(
            "cli.paper_ops.build_learning_status",
            return_value={
                "online_metrics": {
                    "recent_30d": {
                        "sample_count": 40,
                        "actionable_count": 13,
                        "win_rate": 0.0,
                        "trend_capture_rate": 0.0,
                        "avg_after_cost_directional_return": -0.03,
                    },
                    "alerts": [
                        {"severity": "high", "key": "low_win_rate", "message": "low win rate"},
                        {"severity": "medium", "key": "low_trend_capture", "message": "low capture"},
                        {"severity": "high", "key": "negative_after_cost_return", "message": "negative return"},
                    ],
                }
            },
        ), patch(
            "tradingagents.learning.infer_market_regime",
            return_value={"regime_key": "bull", "trend": "up", "high_volatility": False},
        ):
            control_state = _build_learning_control_state(
                provider=object(),
                trade_date="2026-03-29",
            )

        self.assertEqual(control_state["risk_scale"], 1.0)
        self.assertEqual(control_state["confidence_floor"], None)
        self.assertNotIn("low_win_rate", control_state["reasons"])
        self.assertNotIn("low_trend_capture", control_state["reasons"])
        self.assertNotIn("negative_after_cost_return", control_state["reasons"])

    def test_build_learning_control_state_applies_online_penalties_when_actionable_sample_is_sufficient(self):
        with patch(
            "cli.paper_ops.build_learning_status",
            return_value={
                "online_metrics": {
                    "recent_30d": {
                        "sample_count": 40,
                        "actionable_count": 25,
                        "win_rate": 0.4,
                        "trend_capture_rate": 0.35,
                        "avg_after_cost_directional_return": -0.01,
                    },
                    "alerts": [],
                }
            },
        ), patch(
            "tradingagents.learning.infer_market_regime",
            return_value={"regime_key": "bull", "trend": "up", "high_volatility": False},
        ):
            control_state = _build_learning_control_state(
                provider=object(),
                trade_date="2026-03-29",
            )

        self.assertLess(control_state["risk_scale"], 1.0)
        self.assertIn("low_win_rate", control_state["reasons"])
        self.assertIn("low_trend_capture", control_state["reasons"])
        self.assertIn("negative_after_cost_return", control_state["reasons"])

    def test_build_learning_control_state_keeps_online_performance_alerts_as_risk_only(self):
        with patch(
            "cli.paper_ops.build_learning_status",
            return_value={
                "online_metrics": {
                    "recent_30d": {
                        "sample_count": 40,
                        "actionable_count": 25,
                        "win_rate": 0.4,
                        "avg_after_cost_directional_return": -0.01,
                    },
                    "alerts": [
                        {"severity": "high", "key": "low_win_rate", "message": "low win rate"},
                        {
                            "severity": "high",
                            "key": "negative_after_cost_return",
                            "message": "negative return",
                        },
                    ],
                }
            },
        ), patch(
            "tradingagents.learning.infer_market_regime",
            return_value={"regime_key": "bull", "trend": "up", "high_volatility": False},
        ):
            control_state = _build_learning_control_state(
                provider=object(),
                trade_date="2026-03-29",
            )

        self.assertEqual(control_state["hard_block_learning_alerts"], [])
        self.assertEqual(
            [item["key"] for item in control_state["risk_only_learning_alerts"]],
            ["low_win_rate", "negative_after_cost_return"],
        )

    def test_build_learning_control_state_hard_blocks_when_control_unavailable(self):
        with patch(
            "cli.paper_ops.build_learning_status",
            side_effect=RuntimeError("learning monitor unavailable"),
        ):
            control_state = _build_learning_control_state(
                provider=object(),
                trade_date="2026-03-29",
            )

        self.assertEqual(
            control_state["hard_block_learning_alerts"][0]["key"],
            "learning_control_unavailable",
        )
        self.assertEqual(control_state["risk_only_learning_alerts"], [])

    def test_build_learning_kill_switch_state_ignores_risk_only_performance_drawdown(self):
        kill_switch_state = _build_learning_kill_switch_state(
            {
                "risk_scale": 0.35,
                "reasons": ["low_win_rate", "negative_after_cost_return"],
                "hard_block_learning_alerts": [],
                "alerts": [
                    {"severity": "high", "key": "low_win_rate", "message": "low win rate"},
                    {
                        "severity": "high",
                        "key": "negative_after_cost_return",
                        "message": "negative return",
                    },
                ],
            }
        )

        self.assertFalse(kill_switch_state["active"])
        self.assertNotIn("risk_scale_below_floor", kill_switch_state["reasons"])

    def test_apply_learning_portfolio_constraints_caps_breakout_signals(self):
        constrained = _apply_learning_portfolio_constraints_to_signals(
            [
                Signal(
                    ticker="NVDA",
                    rating=SignalRating.BUY,
                    confidence=0.9,
                    target_weight_hint=0.12,
                    thesis="Breakout continuation setup",
                    metadata={
                        "source": "primary_graph",
                        "learning_runtime_context": {
                            "feature_snapshot": {
                                "distance_from_high_20": -0.01,
                            }
                        },
                    },
                )
            ],
            {
                "reasons": ["persistent_high_vol_breakout_failures"],
            },
        )

        self.assertEqual(len(constrained), 1)
        self.assertEqual(constrained[0].target_weight_hint, 0.03)
        self.assertEqual(constrained[0].confidence, 0.68)
        self.assertTrue(constrained[0].metadata["learning_portfolio_constraints"]["applied"])
        self.assertIn(
            "breakout_weight_cap",
            constrained[0].metadata["learning_portfolio_constraints"]["notes"],
        )

    def test_run_live_smoke_passes_current_date_overrides_to_graph_factory(self):
        captured = []

        def _fake_make_graph_factory(**kwargs):
            captured.append(kwargs)
            return lambda: object()

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("tradingagents.live.AlpacaReadOnlyBroker", _FakeBroker), patch(
                "tradingagents.live.AlpacaLiveMarketDataFeed",
                _FakeFeed,
            ), patch(
                "tradingagents.signals.HybridWatchlistSignalProvider",
                _FakeHybridProvider,
            ), patch(
                "tradingagents.signals.WatchlistGraphSignalProvider",
                _FakePrimaryProvider,
            ), patch(
                "tradingagents.signals.fallback.RuleBasedSignalProvider",
                _FakeFallbackProvider,
            ), patch(
                "tradingagents.dataflows.HistoricalDataProvider",
                _FakeHistoricalProvider,
            ), patch(
                "cli.paper_ops.make_graph_factory",
                side_effect=_fake_make_graph_factory,
            ):
                run_live_smoke(
                    tickers=["NVDA"],
                    trade_date="2026-03-30",
                    output_dir=Path(temp_dir) / "live",
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

        self.assertTrue(captured)
        self.assertIn(
            {
                "historical_mode": False,
                "fast_mode": "compressed",
                "selected_analysts": ["market"],
                "config_overrides": {
                    "enable_current_date_investment_short_circuit": True,
                    "enable_current_date_risk_short_circuit": False,
                },
            },
            captured,
        )

    def test_run_live_smoke_creates_pending_request_by_default(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("tradingagents.live.AlpacaReadOnlyBroker", _FakeBroker), patch(
                "tradingagents.live.AlpacaLiveMarketDataFeed",
                _FakeFeed,
            ), patch(
                "tradingagents.signals.HybridWatchlistSignalProvider",
                _FakeHybridProvider,
            ), patch(
                "tradingagents.signals.WatchlistGraphSignalProvider",
                _FakePrimaryProvider,
            ), patch(
                "tradingagents.signals.fallback.RuleBasedSignalProvider",
                _FakeFallbackProvider,
            ), patch(
                "tradingagents.dataflows.HistoricalDataProvider",
                _FakeHistoricalProvider,
            ):
                result = run_live_smoke(
                    tickers=["NVDA"],
                    trade_date="2026-03-29",
                    output_dir=Path(temp_dir) / "live",
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )
                self.assertTrue(Path(result["result_path"]).exists())
                self.assertTrue(Path(result["watchlist_artifact_paths"]["watchlist_summary_json"]).exists())
                self.assertTrue(Path(result["watchlist_artifact_paths"]["watchlist_summary_csv"]).exists())
                self.assertTrue(Path(result["learning_artifact_paths"]["learning_metrics_snapshot_json"]).exists())
                self.assertTrue(Path(result["learning_artifact_paths"]["learning_metrics_snapshot_md"]).exists())
                self.assertTrue(Path(result["learning_artifact_paths"]["learning_metrics_history_jsonl"]).exists())
                self.assertTrue(Path(result["reconciliation_artifact_paths"]["reconciliation_report_json"]).exists())
                self.assertTrue(Path(result["reconciliation_artifact_paths"]["reconciliation_report_md"]).exists())
                self.assertTrue(Path(result["operator_artifact_paths"]["operator_packet_json"]).exists())
                self.assertTrue(Path(result["operator_artifact_paths"]["operator_summary_md"]).exists())

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["runtime_contract"]["mode"]["name"], "live_smoke")
        self.assertEqual(result["approval_status"], "pending")
        self.assertEqual(result["order_count"], 1)
        self.assertEqual(result["reconciliation_summary"]["status"], "matched")
        self.assertEqual(
            result["reconciliation_summary"]["projected_target_difference"]["status"],
            "needs_rebalance",
        )
        self.assertIsNone(result["submission"])

    def test_run_live_smoke_uses_explicit_learning_artifact_paths(self):
        expected_paths = {
            "experience_db_path": "/tmp/learning/experience.db",
            "meta_model_path": "/tmp/learning/meta_model.json",
            "challenger_meta_model_path": "/tmp/learning/meta_model_challenger.json",
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("tradingagents.live.AlpacaReadOnlyBroker", _FakeBroker), patch(
                "tradingagents.live.AlpacaLiveMarketDataFeed",
                _FakeFeed,
            ), patch(
                "tradingagents.signals.HybridWatchlistSignalProvider",
                _FakeHybridProvider,
            ), patch(
                "tradingagents.signals.WatchlistGraphSignalProvider",
                _FakePrimaryProvider,
            ), patch(
                "tradingagents.signals.fallback.RuleBasedSignalProvider",
                _FakeFallbackProvider,
            ), patch(
                "tradingagents.dataflows.HistoricalDataProvider",
                _FakeHistoricalProvider,
            ), patch(
                "cli.paper_ops._learning_artifact_paths",
                return_value=expected_paths,
            ), patch(
                "cli.paper_ops.build_learning_status",
                return_value={"online_metrics": {"recent_30d": {}, "alerts": []}},
            ) as mock_build_learning_status, patch(
                "tradingagents.learning.infer_market_regime",
                return_value={"regime_key": "bull", "trend": "up", "high_volatility": False},
            ), patch(
                "cli.paper_ops._load_live_mode_override",
                return_value={"active": False, "blockers": []},
            ):
                result = run_live_smoke(
                    tickers=["NVDA"],
                    trade_date="2026-03-29",
                    output_dir=Path(temp_dir) / "live",
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

        self.assertEqual(result["learning_source_artifact_paths"], expected_paths)
        self.assertGreaterEqual(len(mock_build_learning_status.call_args_list), 2)
        for _, kwargs in mock_build_learning_status.call_args_list:
            self.assertEqual(kwargs["experience_db_path"], expected_paths["experience_db_path"])
            self.assertEqual(kwargs["meta_model_path"], expected_paths["meta_model_path"])

    def test_run_live_smoke_can_auto_approve_and_submit_with_noop_adapter(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("tradingagents.live.AlpacaReadOnlyBroker", _FakeBroker), patch(
                "tradingagents.live.AlpacaLiveMarketDataFeed",
                _FakeFeed,
            ), patch(
                "tradingagents.signals.HybridWatchlistSignalProvider",
                _FakeHybridProvider,
            ), patch(
                "tradingagents.signals.WatchlistGraphSignalProvider",
                _FakePrimaryProvider,
            ), patch(
                "tradingagents.signals.fallback.RuleBasedSignalProvider",
                _FakeFallbackProvider,
            ), patch(
                "tradingagents.dataflows.HistoricalDataProvider",
                _FakeHistoricalProvider,
            ):
                result = run_live_smoke(
                    tickers=["NVDA"],
                    trade_date="2026-03-29",
                    output_dir=Path(temp_dir) / "live",
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                    auto_approve=True,
                    submit_approved=True,
                    mark_checklist_ready=True,
                )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["approval_status"], "submitted")
        self.assertEqual(result["submission"]["status"], "submitted")
        self.assertEqual(result["submission"]["submitted_count"], 1)

    def test_write_live_operator_artifacts_includes_mainline_status(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            artifact_paths = write_live_operator_artifacts(
                output_dir=output_dir,
                trade_date="2026-03-29",
                watchlist_summary={"ticker_count": 1, "rating_counts": {"BUY": 1}, "actionable_tickers": ["NVDA"], "no_action_tickers": [], "top_conviction": []},
                watchlist_artifact_paths={"watchlist_summary_json": "a.json", "watchlist_summary_csv": "a.csv"},
                reconciliation_summary={"status": "matched", "projected_target_difference": {"status": "needs_rebalance"}},
                reconciliation_artifact_paths={"reconciliation_report_json": "b.json", "reconciliation_report_md": "b.md"},
                readiness_gate={"passed": True},
                submission=None,
                approval_request_id="req-1",
                approval_status="pending",
                order_count=1,
                signal_runtime={},
                risk_runtime={},
                mainline_status={
                    "status": "ok",
                    "current_phase": "shadow_ready",
                    "selected_candidate_label": "v4_clean",
                    "selected_candidate_comparison_mainline_ready": True,
                    "mainline_ready_candidate_labels": ["v4_clean", "v3_safe"],
                },
            )
            packet = json.loads(Path(artifact_paths["operator_packet_json"]).read_text(encoding="utf-8"))
            summary_text = Path(artifact_paths["operator_summary_md"]).read_text(encoding="utf-8")

        self.assertEqual(packet["mainline_status"]["selected_candidate_label"], "v4_clean")
        self.assertIn("mainline_selected_candidate: v4_clean", summary_text)
        self.assertIn("mainline_ready_candidate_labels: ['v4_clean', 'v3_safe']", summary_text)

    def test_run_live_smoke_builds_watchlist_summary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("tradingagents.live.AlpacaReadOnlyBroker", _FakeBroker), patch(
                "tradingagents.live.AlpacaLiveMarketDataFeed",
                _FakeFeed,
            ), patch(
                "tradingagents.signals.HybridWatchlistSignalProvider",
                _FakeWatchlistProvider,
            ), patch(
                "tradingagents.signals.WatchlistGraphSignalProvider",
                _FakePrimaryProvider,
            ), patch(
                "tradingagents.signals.fallback.RuleBasedSignalProvider",
                _FakeFallbackProvider,
            ), patch(
                "tradingagents.dataflows.HistoricalDataProvider",
                _FakeHistoricalProvider,
            ):
                result = run_live_smoke(
                    tickers=["NVDA", "MSFT"],
                    trade_date="2026-03-29",
                    output_dir=Path(temp_dir) / "live",
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

        summary = result["watchlist_summary"]
        self.assertEqual(summary["ticker_count"], 2)
        self.assertEqual(summary["rating_counts"]["BUY"], 1)
        self.assertEqual(summary["rating_counts"]["HOLD"], 1)
        self.assertEqual(summary["actionable_tickers"], ["NVDA"])
        self.assertEqual(summary["no_action_tickers"], ["MSFT"])
        self.assertIn("watchlist_summary_json", result["watchlist_artifact_paths"])
        self.assertIn("watchlist_summary_csv", result["watchlist_artifact_paths"])
        self.assertIn("reconciliation_report_json", result["reconciliation_artifact_paths"])
        self.assertIn("reconciliation_report_md", result["reconciliation_artifact_paths"])
        self.assertIn("operator_packet_json", result["operator_artifact_paths"])
        self.assertIn("operator_summary_md", result["operator_artifact_paths"])

    def test_build_reconciliation_summary_can_surface_projected_target_difference(self):
        from tradingagents.portfolio import AccountState, Position

        broker_account = AccountState(
            cash=10_000.0,
            positions={},
        )
        projected_account = AccountState(
            cash=9_900.0,
            positions={
                "NVDA": Position(
                    ticker="NVDA",
                    quantity=1.0,
                    average_cost=100.0,
                    last_price=100.0,
                    metadata={"signal_id": "sig-1"},
                )
            },
        )

        summary = build_reconciliation_summary(
            broker_snapshot={"cash": 10_000.0, "market_value": 0.0, "nav": 10_000.0},
            broker_positions=[],
            internal_account=broker_account,
            projected_account=projected_account,
        )

        self.assertEqual(summary["status"], "matched")
        self.assertEqual(summary["projected_target_difference"]["status"], "needs_rebalance")
        self.assertIn(
            "position_quantity_mismatch",
            summary["projected_target_difference"]["anomaly_flags"],
        )

    def test_run_live_smoke_applies_readiness_gate_to_checklist(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            readiness_path = Path(temp_dir) / "readiness.json"
            readiness_path.write_text(
                json.dumps(
                    {
                        "passed": False,
                        "checks": [
                            {
                                "name": "completed_days",
                                "passed": False,
                                "observed": 5,
                                "threshold": 20,
                                "comparator": ">=",
                                "message": "insufficient days",
                            },
                            {
                                "name": "shadow_drift",
                                "passed": False,
                                "observed": None,
                                "threshold": 25.0,
                                "comparator": "<=",
                                "message": "missing drift",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with patch("tradingagents.live.AlpacaReadOnlyBroker", _FakeBroker), patch(
                "tradingagents.live.AlpacaLiveMarketDataFeed",
                _FakeFeed,
            ), patch(
                "tradingagents.signals.HybridWatchlistSignalProvider",
                _FakeHybridProvider,
            ), patch(
                "tradingagents.signals.WatchlistGraphSignalProvider",
                _FakePrimaryProvider,
            ), patch(
                "tradingagents.signals.fallback.RuleBasedSignalProvider",
                _FakeFallbackProvider,
            ), patch(
                "tradingagents.dataflows.HistoricalDataProvider",
                _FakeHistoricalProvider,
            ):
                result = run_live_smoke(
                    tickers=["NVDA"],
                    trade_date="2026-03-29",
                    output_dir=Path(temp_dir) / "live",
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                    auto_approve=True,
                    submit_approved=True,
                    mark_checklist_ready=True,
                    readiness_report_path=readiness_path,
                )

        self.assertFalse(result["readiness_gate"]["passed"])
        self.assertIn("completed_days", result["readiness_gate"]["failed_checks"])
        self.assertEqual(result["submission"]["status"], "blocked")
        self.assertEqual(result["submission"]["reason"], "checklist_not_ready")

    def test_run_live_smoke_blocks_real_orders_without_passed_readiness(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            readiness_path = Path(temp_dir) / "readiness.json"
            readiness_path.write_text(
                json.dumps(
                    {
                        "passed": False,
                        "checks": [
                            {
                                "name": "completed_days",
                                "passed": False,
                                "observed": 5,
                                "threshold": 20,
                                "comparator": ">=",
                                "message": "insufficient days",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with patch("tradingagents.live.AlpacaReadOnlyBroker", _FakeBroker), patch(
                "tradingagents.live.AlpacaLiveMarketDataFeed",
                _FakeFeed,
            ), patch(
                "tradingagents.signals.HybridWatchlistSignalProvider",
                _FakeHybridProvider,
            ), patch(
                "tradingagents.signals.WatchlistGraphSignalProvider",
                _FakePrimaryProvider,
            ), patch(
                "tradingagents.signals.fallback.RuleBasedSignalProvider",
                _FakeFallbackProvider,
            ), patch(
                "tradingagents.dataflows.HistoricalDataProvider",
                _FakeHistoricalProvider,
            ):
                result = run_live_smoke(
                    tickers=["NVDA"],
                    trade_date="2026-03-29",
                    output_dir=Path(temp_dir) / "live",
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                    readiness_report_path=readiness_path,
                    auto_approve=True,
                    submit_approved=True,
                    use_real_orders=True,
                )

        self.assertFalse(result["readiness_gate"]["real_order_submission_allowed"])
        self.assertEqual(result["submission"]["status"], "blocked")
        self.assertEqual(result["submission"]["reason"], "readiness_gate_not_passed")

    def test_run_live_smoke_keeps_paper_validation_true_when_only_shadow_check_fails(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            readiness_path = Path(temp_dir) / "readiness.json"
            readiness_path.write_text(
                json.dumps(
                    {
                        "passed": False,
                        "checks": [
                            {
                                "name": "completed_days",
                                "passed": True,
                                "observed": 25,
                                "threshold": 20,
                                "comparator": ">=",
                                "message": "ok",
                            },
                            {
                                "name": "shadow_drift",
                                "passed": False,
                                "observed": 40.0,
                                "threshold": 25.0,
                                "comparator": "<=",
                                "message": "shadow drift too high",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            output_dir = Path(temp_dir) / "live"

            with patch("tradingagents.live.AlpacaReadOnlyBroker", _FakeBroker), patch(
                "tradingagents.live.AlpacaLiveMarketDataFeed",
                _FakeFeed,
            ), patch(
                "tradingagents.signals.HybridWatchlistSignalProvider",
                _FakeHybridProvider,
            ), patch(
                "tradingagents.signals.WatchlistGraphSignalProvider",
                _FakePrimaryProvider,
            ), patch(
                "tradingagents.signals.fallback.RuleBasedSignalProvider",
                _FakeFallbackProvider,
            ), patch(
                "tradingagents.dataflows.HistoricalDataProvider",
                _FakeHistoricalProvider,
            ):
                result = run_live_smoke(
                    tickers=["NVDA"],
                    trade_date="2026-03-29",
                    output_dir=output_dir,
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                    auto_approve=True,
                    submit_approved=True,
                    mark_checklist_ready=True,
                    readiness_report_path=readiness_path,
                )

            checklist_payload = json.loads((output_dir / "live_checklist.json").read_text(encoding="utf-8"))
            checklist_map = {item["key"]: item for item in checklist_payload["items"]}

        self.assertFalse(result["readiness_gate"]["passed"])
        self.assertTrue(result["readiness_gate"]["paper_passed"])
        self.assertFalse(result["readiness_gate"]["shadow_passed"])
        self.assertTrue(checklist_map["paper_validation"]["completed"])
        self.assertFalse(checklist_map["shadow_validation"]["completed"])

    def test_run_live_smoke_blocks_real_orders_on_high_severity_learning_alert(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            readiness_path = Path(temp_dir) / "readiness.json"
            readiness_path.write_text(
                json.dumps(
                    {
                        "passed": True,
                        "checks": [
                            {
                                "name": "completed_days",
                                "passed": True,
                                "observed": 30,
                                "threshold": 20,
                                "comparator": ">=",
                                "message": "ok",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with patch("tradingagents.live.AlpacaReadOnlyBroker", _FakeBroker), patch(
                "tradingagents.live.AlpacaLiveMarketDataFeed",
                _FakeFeed,
            ), patch(
                "tradingagents.signals.HybridWatchlistSignalProvider",
                _FakeHybridProvider,
            ), patch(
                "tradingagents.signals.WatchlistGraphSignalProvider",
                _FakePrimaryProvider,
            ), patch(
                "tradingagents.signals.fallback.RuleBasedSignalProvider",
                _FakeFallbackProvider,
            ), patch(
                "tradingagents.dataflows.HistoricalDataProvider",
                _FakeHistoricalProvider,
            ), patch(
                "cli.paper_ops._build_learning_control_state",
                return_value={
                    "risk_scale": 0.6,
                    "reasons": ["low_win_rate"],
                    "hard_block_learning_alerts": [
                        {"severity": "high", "key": "low_win_rate", "message": "low win rate"}
                    ],
                    "alerts": [
                        {"severity": "high", "key": "low_win_rate", "message": "low win rate"}
                    ],
                },
            ):
                result = run_live_smoke(
                    tickers=["NVDA"],
                    trade_date="2026-03-29",
                    output_dir=Path(temp_dir) / "live",
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                    readiness_report_path=readiness_path,
                    auto_approve=True,
                    submit_approved=True,
                    use_real_orders=True,
                )

        self.assertTrue(result["readiness_gate"]["learning_alert_blocked"])
        self.assertFalse(result["readiness_gate"]["real_order_submission_allowed"])
        self.assertEqual(result["submission"]["status"], "blocked")
        self.assertEqual(result["submission"]["reason"], "readiness_gate_not_passed")
        self.assertEqual(result["learning_control_state"]["risk_scale"], 0.6)
        self.assertTrue(result["kill_switch_state"]["active"])
        self.assertIn("learning_control_state", result["watchlist_summary"])
        self.assertEqual(result["watchlist_summary"]["actionable_tickers"], [])
        self.assertTrue(result["watchlist_summary"]["global_no_action_active"])

    def test_run_live_smoke_keeps_signal_visibility_when_learning_kill_switch_is_active_but_not_submitting_real_orders(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("tradingagents.live.AlpacaReadOnlyBroker", _FakeBroker), patch(
                "tradingagents.live.AlpacaLiveMarketDataFeed",
                _FakeFeed,
            ), patch(
                "tradingagents.signals.HybridWatchlistSignalProvider",
                _FakeHybridProvider,
            ), patch(
                "tradingagents.signals.WatchlistGraphSignalProvider",
                _FakePrimaryProvider,
            ), patch(
                "tradingagents.signals.fallback.RuleBasedSignalProvider",
                _FakeFallbackProvider,
            ), patch(
                "tradingagents.dataflows.HistoricalDataProvider",
                _FakeHistoricalProvider,
            ), patch(
                "cli.paper_ops._build_learning_control_state",
                return_value={
                    "risk_scale": 0.6,
                    "reasons": ["low_win_rate"],
                    "hard_block_learning_alerts": [
                        {"severity": "high", "key": "low_win_rate", "message": "low win rate"}
                    ],
                    "alerts": [
                        {"severity": "high", "key": "low_win_rate", "message": "low win rate"}
                    ],
                },
            ):
                result = run_live_smoke(
                    tickers=["NVDA"],
                    trade_date="2026-03-29",
                    output_dir=Path(temp_dir) / "live",
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                    use_real_orders=False,
                )

        self.assertTrue(result["kill_switch_state"]["active"])
        self.assertEqual(result["watchlist_summary"]["actionable_tickers"], ["NVDA"])
        self.assertEqual(result["order_count"], 1)

    def test_run_live_smoke_scales_risk_on_current_run_suppressor_pressure(self):
        suppressed_signal = Signal(
            ticker="NVDA",
            rating=SignalRating.HOLD,
            confidence=0.42,
            entry_timing=EntryTiming.NO_ACTION,
            metadata={
                "source": "fallback_rule",
                "learning_overlay": {
                    "applied": True,
                    "failure_mode_suppressed": True,
                    "suppressor_flags": ["fallback_signal_requires_stronger_edge"],
                },
            },
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("tradingagents.live.AlpacaReadOnlyBroker", _FakeBroker), patch(
                "tradingagents.live.AlpacaLiveMarketDataFeed",
                _FakeFeed,
            ), patch(
                "tradingagents.signals.HybridWatchlistSignalProvider",
                _FakeHybridProvider,
            ), patch(
                "tradingagents.signals.WatchlistGraphSignalProvider",
                _FakePrimaryProvider,
            ), patch(
                "tradingagents.signals.fallback.RuleBasedSignalProvider",
                _FakeFallbackProvider,
            ), patch(
                "tradingagents.dataflows.HistoricalDataProvider",
                _FakeHistoricalProvider,
            ), patch(
                "cli.paper_ops._build_learning_control_state",
                return_value={
                    "risk_scale": 1.0,
                    "confidence_floor": None,
                    "reasons": [],
                    "hard_block_learning_alerts": [],
                    "alerts": [],
                },
            ), patch(
                "cli.paper_ops._apply_learning_overlay",
                return_value=(
                    [suppressed_signal],
                    {
                        "status": "ok",
                        "model_loaded": True,
                        "recorded_count": 1,
                        "prediction_count": 4,
                        "adjusted_count": 1,
                        "suppressor_summary": {
                            "overlay_applied_count": 4,
                            "suppressed_count": 3,
                            "suppressed_ratio": 0.75,
                            "fallback_suppressed_count": 3,
                            "suppressed_source_counts": {"fallback_rule": 3},
                            "suppressor_reason_counts": {
                                "fallback_signal_requires_stronger_edge": 3,
                            },
                        },
                    },
                ),
            ):
                result = run_live_smoke(
                    tickers=["NVDA"],
                    trade_date="2026-03-29",
                    output_dir=Path(temp_dir) / "live",
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

        self.assertEqual(result["learning_control_state"]["risk_scale"], 0.55)
        self.assertIn("current_run_heavily_suppressed", result["learning_control_state"]["reasons"])
        self.assertEqual(
            result["signal_runtime"]["learning_runtime"]["suppressor_summary"]["suppressed_count"],
            3,
        )
        self.assertEqual(
            result["watchlist_summary"]["suppressor_summary"]["fallback_suppressed_count"],
            3,
        )
        self.assertTrue(result["watchlist_summary"]["rows"][0]["learning_suppressed"])
        self.assertEqual(
            result["risk_runtime"]["runtime_suppressor_summary"]["suppressed_ratio"],
            0.75,
        )

    def test_run_live_smoke_applies_portfolio_constraints_to_fallback_signals(self):
        fallback_signal = Signal(
            ticker="NVDA",
            rating=SignalRating.BUY,
            confidence=0.9,
            target_weight_hint=0.1,
            metadata={"source": "fallback_rule"},
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("tradingagents.live.AlpacaReadOnlyBroker", _FakeBroker), patch(
                "tradingagents.live.AlpacaLiveMarketDataFeed",
                _FakeFeed,
            ), patch(
                "tradingagents.signals.HybridWatchlistSignalProvider",
                _FakeHybridProvider,
            ), patch(
                "tradingagents.signals.WatchlistGraphSignalProvider",
                _FakePrimaryProvider,
            ), patch(
                "tradingagents.signals.fallback.RuleBasedSignalProvider",
                _FakeFallbackProvider,
            ), patch(
                "tradingagents.dataflows.HistoricalDataProvider",
                _FakeHistoricalProvider,
            ), patch(
                "cli.paper_ops._build_learning_control_state",
                return_value={
                    "risk_scale": 1.0,
                    "confidence_floor": None,
                    "reasons": ["recent_fallback_edge_failures"],
                    "hard_block_learning_alerts": [],
                    "alerts": [],
                    "portfolio_constraints": {
                        "source_max_target_weight_hints": {"fallback_rule": 0.05},
                        "source_max_confidences": {"fallback_rule": 0.74},
                        "breakout_max_target_weight_hint": None,
                        "breakout_max_confidence": None,
                        "notes": ["fallback_rule_capped_after_edge_failures"],
                    },
                },
            ), patch(
                "cli.paper_ops._apply_learning_overlay",
                return_value=(
                    [fallback_signal],
                    {
                        "status": "ok",
                        "model_loaded": True,
                        "recorded_count": 1,
                        "prediction_count": 1,
                        "adjusted_count": 0,
                    },
                ),
            ):
                result = run_live_smoke(
                    tickers=["NVDA"],
                    trade_date="2026-03-29",
                    output_dir=Path(temp_dir) / "live",
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

        row = result["watchlist_summary"]["rows"][0]
        self.assertEqual(row["target_weight_hint"], 0.05)
        self.assertEqual(row["confidence"], 0.74)
        self.assertEqual(
            result["learning_control_state"]["portfolio_constraints"]["source_max_target_weight_hints"][
                "fallback_rule"
            ],
            0.05,
        )
        self.assertEqual(
            result["orders"][0]["signal"]["target_weight_hint"],
            0.05,
        )


if __name__ == "__main__":
    unittest.main()
