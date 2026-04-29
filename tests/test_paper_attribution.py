import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cli.paper_ops import (
    build_adaptive_override_validation_report,
    build_external_candidate_failure_report,
    build_paper_attribution_report,
)
from tradingagents.learning import ExperienceLabel, ExperienceStore, SignalExperience
from tradingagents.portfolio import AccountState, Fill
from tradingagents.signals import OrderSide, Signal, SignalRating
from tradingagents.storage import SnapshotStore


class PaperAttributionTests(unittest.TestCase):
    def test_build_paper_attribution_report_splits_stock_and_hedge_pnl(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            db_path = root / "paper_snapshots.db"
            store = SnapshotStore(str(db_path))

            account = AccountState(cash=100000.0)
            account.apply_fill(
                Fill(
                    ticker="SH",
                    side=OrderSide.BUY,
                    quantity=100,
                    price=35.0,
                    timestamp="2026-03-03T09:30:00Z",
                    metadata={
                        "signal_id": "sig_sh_20260303",
                        "source": "inverse_etf_hedge",
                        "opened_signal_rating": "BUY",
                        "is_hedge_position": True,
                    },
                )
            )
            account.mark_to_market({"SH": 36.0}, as_of="2026-03-03")
            store.write_account_snapshot("2026-03-03", account)

            account.mark_to_market({"SH": 37.0}, as_of="2026-03-04")
            store.write_account_snapshot("2026-03-04", account)

            batch_summary_path = root / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "completed_count": 2,
                        "signal_source_summary": {"fallback_rule": 8},
                        "trade_activity": {"days_with_executions": 1},
                        "beta_hedge_summary": {"hedge_tickers": ["SH"]},
                        "after_cost_performance": {"total_return": 0.001},
                        "risk_runtime_history": [
                            {
                                "trade_date": "2026-03-03",
                                "projected_portfolio_beta": -0.05,
                                "hedge_target_count": 1,
                                "hedge_target_weight": 0.035,
                                "hedge_tickers": ["SH"],
                            },
                            {
                                "trade_date": "2026-03-04",
                                "projected_portfolio_beta": -0.06,
                                "hedge_target_count": 1,
                                "hedge_target_weight": 0.036,
                                "hedge_tickers": ["SH"],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            output_path = root / "paper_attribution_report.json"

            report = build_paper_attribution_report(
                batch_summary_path=batch_summary_path,
                snapshots_db_path=db_path,
                output_path=output_path,
            )
            self.assertTrue(output_path.exists())
            self.assertAlmostEqual(report["pnl_attribution"]["hedge_leg_pnl"], 200.0)
            self.assertAlmostEqual(report["pnl_attribution"]["stock_leg_pnl"], 0.0)
            self.assertEqual(report["pnl_attribution"]["ticker_pnl"]["SH"], 200.0)
            self.assertEqual(len(report["risk_trace"]), 2)
            self.assertEqual(report["interpretation"]["primary_signal_source"], "fallback_rule")
            self.assertEqual(report["risk_trace"][0]["positions"][0]["signal_id"], "sig_sh_20260303")
            self.assertEqual(
                report["risk_trace"][0]["daily_position_changes"][0]["change_type"],
                "opened",
            )
            self.assertEqual(
                report["risk_trace"][1]["daily_unrealized_pnl_change"],
                100.0,
            )

    def test_build_paper_attribution_report_classifies_increase_reduce_and_close(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            db_path = root / "paper_snapshots.db"
            store = SnapshotStore(str(db_path))

            account = AccountState(cash=100000.0)
            account.apply_fill(
                Fill(
                    ticker="NVDA",
                    side=OrderSide.BUY,
                    quantity=10,
                    price=100.0,
                    timestamp="2026-03-03T09:30:00Z",
                    metadata={"signal_id": "sig_open", "source": "portfolio_manager"},
                )
            )
            account.mark_to_market({"NVDA": 101.0}, as_of="2026-03-03")
            store.write_account_snapshot("2026-03-03", account)

            account.apply_fill(
                Fill(
                    ticker="NVDA",
                    side=OrderSide.BUY,
                    quantity=5,
                    price=102.0,
                    timestamp="2026-03-04T09:30:00Z",
                    metadata={"signal_id": "sig_add", "source": "portfolio_manager"},
                )
            )
            account.mark_to_market({"NVDA": 103.0}, as_of="2026-03-04")
            store.write_account_snapshot("2026-03-04", account)

            account.apply_fill(
                Fill(
                    ticker="NVDA",
                    side=OrderSide.SELL,
                    quantity=5,
                    price=104.0,
                    timestamp="2026-03-05T09:30:00Z",
                    metadata={"signal_id": "sig_reduce", "source": "portfolio_manager"},
                )
            )
            account.mark_to_market({"NVDA": 104.0}, as_of="2026-03-05")
            store.write_account_snapshot("2026-03-05", account)

            account.apply_fill(
                Fill(
                    ticker="NVDA",
                    side=OrderSide.SELL,
                    quantity=10,
                    price=105.0,
                    timestamp="2026-03-06T09:30:00Z",
                    metadata={"signal_id": "sig_close", "source": "portfolio_manager"},
                )
            )
            account.mark_to_market({}, as_of="2026-03-06")
            store.write_account_snapshot("2026-03-06", account)

            batch_summary_path = root / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "completed_count": 4,
                        "signal_source_summary": {"portfolio_manager": 4},
                        "trade_activity": {"days_with_executions": 4},
                        "beta_hedge_summary": {"hedge_tickers": []},
                        "after_cost_performance": {"total_return": 0.001},
                        "risk_runtime_history": [],
                    }
                ),
                encoding="utf-8",
            )

            report = build_paper_attribution_report(
                batch_summary_path=batch_summary_path,
                snapshots_db_path=db_path,
            )

        change_types_by_date = {
            row["snapshot_date"]: [item["change_type"] for item in row["daily_position_changes"]]
            for row in report["risk_trace"]
        }
        self.assertEqual(change_types_by_date["2026-03-03"], ["opened"])
        self.assertEqual(change_types_by_date["2026-03-04"], ["increased"])
        self.assertEqual(change_types_by_date["2026-03-05"], ["reduced"])
        self.assertEqual(change_types_by_date["2026-03-06"], ["closed"])

    def test_build_adaptive_override_validation_report_summarizes_markout(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            allocation_dir = root / "allocation_diagnostics"
            allocation_dir.mkdir(parents=True, exist_ok=True)
            allocation_path = allocation_dir / "2026-03-19.json"
            allocation_path.write_text(
                json.dumps(
                    {
                        "trade_date": "2026-03-19",
                        "rows": [
                            {
                                "ticker": "INTU",
                                "signal": {
                                    "metadata": {
                                        "adaptive_external_override": {
                                            "applied": True,
                                            "adaptive_rank": 1,
                                            "adaptive_score": 0.25,
                                        }
                                    }
                                },
                                "final_intent": {
                                    "ticker": "INTU",
                                    "side": "BUY",
                                    "quantity_hint": 10.0,
                                },
                                "suppression_reasons": ["intent_generated"],
                            },
                            {
                                "ticker": "CVX",
                                "signal": {
                                    "metadata": {
                                        "adaptive_external_override": {
                                            "applied": True,
                                            "adaptive_rank": 2,
                                            "adaptive_score": 0.20,
                                        }
                                    }
                                },
                                "final_intent": None,
                                "suppression_reasons": ["underweight_signal"],
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            batch_summary_path = root / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "adaptive_external_override_summary": {"applied_count": 2},
                        "allocation_diagnostics_paths": {
                            "2026-03-19": str(allocation_path),
                        },
                    }
                ),
                encoding="utf-8",
            )

            class _FakeHistoricalProvider:
                def __init__(self, *args, **kwargs):
                    pass

                def get_next_bar_after(self, ticker, after_date, max_lookahead_days=10):
                    return {
                        "open": 100.0,
                        "close": 102.0,
                    }

            output_path = root / "adaptive_override_report.json"
            with patch(
                "tradingagents.dataflows.HistoricalDataProvider",
                _FakeHistoricalProvider,
            ):
                report = build_adaptive_override_validation_report(
                    batch_summary_path=batch_summary_path,
                    output_path=output_path,
                )

            self.assertTrue(output_path.exists())
            self.assertEqual(report["summary"]["applied_override_count"], 2)
            self.assertEqual(report["summary"]["executed_override_count"], 1)
            self.assertEqual(report["summary"]["applied_without_intent_count"], 1)
            self.assertEqual(report["summary"]["win_count"], 1)
            self.assertAlmostEqual(report["summary"]["win_rate"], 1.0)
            self.assertAlmostEqual(report["summary"]["total_markout_pnl"], 20.0)

    def test_build_external_candidate_failure_report_summarizes_selected_candidates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            signal_dir = root / "signal_diagnostics"
            signal_dir.mkdir(parents=True, exist_ok=True)
            alloc_dir = root / "allocation_diagnostics"
            alloc_dir.mkdir(parents=True, exist_ok=True)
            signal_path = signal_dir / "2026-03-24.json"
            signal_path_day2 = signal_dir / "2026-03-25.json"
            alloc_path = alloc_dir / "2026-03-24.json"
            alloc_path_day2 = alloc_dir / "2026-03-25.json"
            signal_path.write_text(
                json.dumps(
                    {
                        "rows": [
                            {
                                "ticker": "INTU",
                                "final_rating": "HOLD",
                                "adaptive_universe": {"selected_external": True, "selected_rank": 1, "score": 0.19},
                                "adaptive_candidate_context": {
                                    "selected_external": True,
                                    "selection_score": 0.18,
                                },
                                "final_trade_signal": {
                                    "ticker": "INTU",
                                    "rating": "HOLD",
                                    "confidence": 0.44,
                                    "metadata": {
                                        "cross_sectional_selection": {"promoted": False},
                                        "adaptive_candidate_context": {"selected_external": True},
                                    },
                                },
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            signal_path_day2.write_text(
                json.dumps(
                    {
                        "rows": [
                            {
                                "ticker": "INTU",
                                "final_rating": "HOLD",
                                "adaptive_universe": {"selected_external": False, "selected_rank": None, "score": None},
                                "adaptive_candidate_context": {
                                    "selected_external": False,
                                    "selection_score": None,
                                },
                                "final_trade_signal": {
                                    "ticker": "INTU",
                                    "rating": "HOLD",
                                    "confidence": 0.40,
                                    "metadata": {
                                        "cross_sectional_selection": {"promoted": False},
                                        "adaptive_candidate_context": {"selected_external": False},
                                    },
                                },
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            alloc_path.write_text(
                json.dumps(
                    {
                        "rows": [
                            {
                                "ticker": "INTU",
                                "signal": {
                                    "ticker": "INTU",
                                    "rating": "HOLD",
                                    "confidence": 0.44,
                                    "metadata": {
                                        "adaptive_candidate_context": {"selected_external": True}
                                    },
                                },
                                "final_intent": None,
                                "forced_exit_intent": None,
                                "suppression_reasons": ["hold_signal"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            alloc_path_day2.write_text(
                json.dumps(
                    {
                        "rows": [
                            {
                                "ticker": "INTU",
                                "signal": {
                                    "ticker": "INTU",
                                    "rating": "HOLD",
                                    "confidence": 0.40,
                                    "metadata": {
                                        "adaptive_candidate_context": {"selected_external": False}
                                    },
                                },
                                "final_intent": None,
                                "forced_exit_intent": {
                                    "ticker": "INTU",
                                    "side": "SELL",
                                    "quantity_hint": 5.0,
                                },
                                "suppression_reasons": ["hold_signal", "forced_exit_intent"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            batch_summary_path = root / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "signal_diagnostics_paths": {
                            "2026-03-24": str(signal_path),
                            "2026-03-25": str(signal_path_day2),
                        },
                        "allocation_diagnostics_paths": {
                            "2026-03-24": str(alloc_path),
                            "2026-03-25": str(alloc_path_day2),
                        },
                    }
                ),
                encoding="utf-8",
            )
            db_path = root / "experience.db"
            store = ExperienceStore(str(db_path))
            signal = Signal(
                ticker="INTU",
                rating=SignalRating.HOLD,
                confidence=0.44,
                metadata={"source": "portfolio_manager"},
            )
            store.write_experiences(
                [
                    SignalExperience(
                        trade_date="2026-03-24",
                        ticker="INTU",
                        channel="paper",
                        run_tag=str(root.resolve()),
                        signal_payload=signal.to_dict(),
                        adjusted_signal_payload=signal.to_dict(),
                        feature_values={},
                        context={"market_regime": "bear"},
                        prediction={
                            "directional_success_probability": 0.18,
                            "expected_return": 0.03,
                        },
                        label=ExperienceLabel(
                            horizon_days=5,
                            entry_price=100.0,
                            exit_price=101.0,
                            forward_return=0.01,
                            max_forward_return=0.02,
                            min_forward_return=-0.01,
                            directional_success=1,
                            trend_up_label=1,
                            after_cost_directional_return=0.008,
                            after_cost_directional_success=1,
                        ),
                    )
                ]
            )

            output_path = root / "external_candidate_report.json"
            report = build_external_candidate_failure_report(
                batch_summary_path=batch_summary_path,
                experience_db_path=db_path,
                output_path=output_path,
            )

            self.assertTrue(output_path.exists())
            self.assertEqual(report["summary"]["external_candidate_event_count"], 2)
            self.assertEqual(report["summary"]["failure_reason_counts"]["hold_signal"], 2)
            self.assertEqual(report["summary"]["forced_exit_count"], 1)
            self.assertEqual(report["by_ticker"]["INTU"]["event_count"], 2)
            self.assertEqual(report["by_ticker"]["INTU"]["selected_count"], 1)
            self.assertEqual(report["by_ticker"]["INTU"]["forced_exit_count"], 1)
            self.assertAlmostEqual(report["by_ticker"]["INTU"]["avg_predicted_expected_return"], 0.03)
            self.assertAlmostEqual(report["by_ticker"]["INTU"]["avg_after_cost_directional_return"], 0.008)


if __name__ == "__main__":
    unittest.main()
