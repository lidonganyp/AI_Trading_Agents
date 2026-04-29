import json
import tempfile
import unittest
from pathlib import Path

from cli.paper_ops import build_false_breakout_report
from tradingagents.learning import ExperienceLabel, ExperienceStore, SignalExperience


class FalseBreakoutReportTests(unittest.TestCase):
    def test_build_false_breakout_report_filters_recent_buyish_breakout_failures(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            db_path = root / "experience.db"
            meta_model_path = root / "meta_model.json"
            challenger_path = root / "challenger.json"
            minimal_model = {
                "version": "test",
                "trained_at_utc": "2026-04-09T00:00:00Z",
                "sample_count": 1,
                "horizon_days": 5,
                "directional_model": {
                    "feature_names": ["signal_confidence"],
                    "weights": [0.0],
                    "bias": 0.0,
                    "target_type": "classification",
                },
                "trend_up_model": {
                    "feature_names": ["signal_confidence"],
                    "weights": [0.0],
                    "bias": 0.0,
                    "target_type": "classification",
                },
                "return_model": {
                    "feature_names": ["signal_confidence"],
                    "weights": [0.0],
                    "bias": 0.0,
                    "target_type": "regression",
                },
            }
            meta_model_path.write_text(json.dumps(minimal_model), encoding="utf-8")
            challenger_path.write_text(json.dumps(minimal_model), encoding="utf-8")

            store = ExperienceStore(str(db_path))
            store.write_experiences(
                [
                    SignalExperience(
                        trade_date="2026-04-08",
                        ticker="NVDA",
                        channel="paper",
                        run_tag="run-a",
                        signal_id="sig-1",
                        signal_payload={
                            "ticker": "NVDA",
                            "rating": "BUY",
                            "confidence": 0.72,
                            "entry_timing": "next_open",
                            "thesis": "Breakout setup",
                            "metadata": {"source": "portfolio_manager"},
                        },
                        adjusted_signal_payload={
                            "ticker": "NVDA",
                            "rating": "BUY",
                            "confidence": 0.68,
                            "entry_timing": "next_open",
                            "target_weight_hint": 0.08,
                            "holding_horizon_days": 5,
                            "stop_loss_pct": 0.03,
                            "take_profit_pct": 0.08,
                            "thesis": "Breakout setup",
                            "metadata": {
                                "source": "portfolio_manager",
                                "position_action_hint": "full",
                            },
                        },
                        feature_values={
                            "return_5d": 0.06,
                            "return_20d": 0.09,
                            "ma_gap_5_20": 0.03,
                            "ma_gap_20_60": 0.04,
                            "distance_from_high_20": -0.004,
                            "volatility_20": 0.03,
                            "signal_confidence": 0.72,
                        },
                        context={"market_regime": "bull"},
                        prediction={
                            "directional_success_probability": 0.71,
                            "trend_up_probability": 0.74,
                            "expected_return": 0.022,
                            "sample_count": 42,
                        },
                        label=ExperienceLabel(
                            horizon_days=5,
                            entry_price=100.0,
                            exit_price=97.0,
                            forward_return=-0.03,
                            max_forward_return=0.01,
                            min_forward_return=-0.05,
                            directional_success=0,
                            trend_up_label=0,
                            directional_return=-0.03,
                            after_cost_directional_return=-0.032,
                            after_cost_directional_success=0,
                            max_favorable_excursion=0.01,
                            max_adverse_excursion=-0.05,
                            estimated_round_trip_cost_bps=12.0,
                        ),
                        labels_by_horizon={
                            5: ExperienceLabel(
                                horizon_days=5,
                                entry_price=100.0,
                                exit_price=97.0,
                                forward_return=-0.03,
                                max_forward_return=0.01,
                                min_forward_return=-0.05,
                                directional_success=0,
                                trend_up_label=0,
                                directional_return=-0.03,
                                after_cost_directional_return=-0.032,
                                after_cost_directional_success=0,
                                max_favorable_excursion=0.01,
                                max_adverse_excursion=-0.05,
                                estimated_round_trip_cost_bps=12.0,
                            )
                        },
                    ),
                    SignalExperience(
                        trade_date="2026-04-08",
                        ticker="MSFT",
                        channel="paper",
                        run_tag="run-a",
                        signal_id="sig-2",
                        signal_payload={
                            "ticker": "MSFT",
                            "rating": "BUY",
                            "confidence": 0.71,
                            "entry_timing": "next_open",
                            "thesis": "Mean reversion",
                            "metadata": {"source": "portfolio_manager"},
                        },
                        adjusted_signal_payload={
                            "ticker": "MSFT",
                            "rating": "BUY",
                            "confidence": 0.67,
                            "entry_timing": "next_open",
                            "target_weight_hint": 0.08,
                            "holding_horizon_days": 5,
                            "stop_loss_pct": 0.03,
                            "take_profit_pct": 0.08,
                            "thesis": "Mean reversion",
                            "metadata": {"source": "portfolio_manager"},
                        },
                        feature_values={
                            "return_5d": -0.01,
                            "return_20d": -0.02,
                            "ma_gap_5_20": -0.01,
                            "ma_gap_20_60": -0.01,
                            "distance_from_high_20": -0.15,
                            "volatility_20": 0.02,
                            "signal_confidence": 0.71,
                        },
                        context={"market_regime": "bear"},
                        prediction={
                            "directional_success_probability": 0.63,
                            "trend_up_probability": 0.61,
                            "expected_return": 0.018,
                            "sample_count": 40,
                        },
                        label=ExperienceLabel(
                            horizon_days=5,
                            entry_price=100.0,
                            exit_price=102.0,
                            forward_return=0.02,
                            max_forward_return=0.03,
                            min_forward_return=-0.01,
                            directional_success=1,
                            trend_up_label=1,
                            directional_return=0.02,
                            after_cost_directional_return=0.018,
                            after_cost_directional_success=1,
                            max_favorable_excursion=0.03,
                            max_adverse_excursion=-0.01,
                            estimated_round_trip_cost_bps=12.0,
                        ),
                        labels_by_horizon={
                            5: ExperienceLabel(
                                horizon_days=5,
                                entry_price=100.0,
                                exit_price=102.0,
                                forward_return=0.02,
                                max_forward_return=0.03,
                                min_forward_return=-0.01,
                                directional_success=1,
                                trend_up_label=1,
                                directional_return=0.02,
                                after_cost_directional_return=0.018,
                                after_cost_directional_success=1,
                                max_favorable_excursion=0.03,
                                max_adverse_excursion=-0.01,
                                estimated_round_trip_cost_bps=12.0,
                            )
                        },
                    ),
                ]
            )

            output_path = root / "false_breakout_report.json"
            report = build_false_breakout_report(
                experience_db_path=db_path,
                recent_days=30,
                horizon_days=5,
                output_path=output_path,
            )

            self.assertEqual(report["summary"]["false_breakout_count"], 1)
            self.assertEqual(report["summary"]["actionable_false_breakout_count"], 1)
            self.assertEqual(report["summary"]["ticker_count"], 1)
            self.assertEqual(report["summary"]["adjusted_rating_counts"], {"BUY": 1})
            self.assertEqual(report["events"][0]["ticker"], "NVDA")
            self.assertEqual(report["summary"]["by_source"], {"portfolio_manager": 1})
            self.assertEqual(report["by_ticker"]["NVDA"]["actionable_count"], 1)
            self.assertTrue(output_path.exists())
            self.assertTrue(output_path.with_suffix(".md").exists())

    def test_build_false_breakout_report_can_filter_to_batch_run_tag(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            db_path = root / "experience.db"
            meta_model_path = root / "meta_model.json"
            challenger_path = root / "challenger.json"
            minimal_model = {
                "version": "test",
                "trained_at_utc": "2026-04-09T00:00:00Z",
                "sample_count": 1,
                "horizon_days": 5,
                "directional_model": {
                    "feature_names": ["signal_confidence"],
                    "weights": [0.0],
                    "bias": 0.0,
                    "target_type": "classification",
                },
                "trend_up_model": {
                    "feature_names": ["signal_confidence"],
                    "weights": [0.0],
                    "bias": 0.0,
                    "target_type": "classification",
                },
                "return_model": {
                    "feature_names": ["signal_confidence"],
                    "weights": [0.0],
                    "bias": 0.0,
                    "target_type": "regression",
                },
            }
            meta_model_path.write_text(json.dumps(minimal_model), encoding="utf-8")
            challenger_path.write_text(json.dumps(minimal_model), encoding="utf-8")

            store = ExperienceStore(str(db_path))
            shared_kwargs = {
                "trade_date": "2026-04-08",
                "ticker": "NVDA",
                "channel": "paper",
                "signal_id": "sig-1",
                "signal_payload": {
                    "ticker": "NVDA",
                    "rating": "BUY",
                    "confidence": 0.72,
                    "entry_timing": "next_open",
                    "thesis": "Breakout setup",
                    "metadata": {"source": "portfolio_manager"},
                },
                "adjusted_signal_payload": {
                    "ticker": "NVDA",
                    "rating": "BUY",
                    "confidence": 0.68,
                    "entry_timing": "next_open",
                    "target_weight_hint": 0.08,
                    "holding_horizon_days": 5,
                    "stop_loss_pct": 0.03,
                    "take_profit_pct": 0.08,
                    "thesis": "Breakout setup",
                    "metadata": {"source": "portfolio_manager"},
                },
                "feature_values": {
                    "return_5d": 0.06,
                    "return_20d": 0.09,
                    "ma_gap_5_20": 0.03,
                    "ma_gap_20_60": 0.04,
                    "distance_from_high_20": -0.004,
                    "volatility_20": 0.03,
                    "signal_confidence": 0.72,
                },
                "context": {"market_regime": "bull"},
                "prediction": {
                    "directional_success_probability": 0.71,
                    "trend_up_probability": 0.74,
                    "expected_return": 0.022,
                    "sample_count": 42,
                },
                "label": ExperienceLabel(
                    horizon_days=5,
                    entry_price=100.0,
                    exit_price=97.0,
                    forward_return=-0.03,
                    max_forward_return=0.01,
                    min_forward_return=-0.05,
                    directional_success=0,
                    trend_up_label=0,
                    directional_return=-0.03,
                    after_cost_directional_return=-0.032,
                    after_cost_directional_success=0,
                    max_favorable_excursion=0.01,
                    max_adverse_excursion=-0.05,
                    estimated_round_trip_cost_bps=12.0,
                ),
                "labels_by_horizon": {
                    5: ExperienceLabel(
                        horizon_days=5,
                        entry_price=100.0,
                        exit_price=97.0,
                        forward_return=-0.03,
                        max_forward_return=0.01,
                        min_forward_return=-0.05,
                        directional_success=0,
                        trend_up_label=0,
                        directional_return=-0.03,
                        after_cost_directional_return=-0.032,
                        after_cost_directional_success=0,
                        max_favorable_excursion=0.01,
                        max_adverse_excursion=-0.05,
                        estimated_round_trip_cost_bps=12.0,
                    )
                },
            }
            batch_dir = root / "paper_runs" / "chosen_run"
            batch_dir.mkdir(parents=True, exist_ok=True)
            batch_summary_path = batch_dir / "batch_summary.json"
            batch_summary_path.write_text("{}", encoding="utf-8")
            store.write_experiences(
                [
                    SignalExperience(run_tag=str(batch_dir.resolve()), **shared_kwargs),
                    SignalExperience(run_tag=str((root / "paper_runs" / "other_run").resolve()), **shared_kwargs),
                ]
            )

            report = build_false_breakout_report(
                experience_db_path=db_path,
                recent_days=30,
                horizon_days=5,
                batch_summary_path=batch_summary_path,
                output_path=root / "filtered_false_breakout_report.json",
            )

            self.assertEqual(report["summary"]["false_breakout_count"], 1)
            self.assertEqual(report["summary"]["actionable_false_breakout_count"], 1)
            self.assertEqual(
                report["parameters"]["run_tag_filter"],
                str(batch_dir.resolve()),
            )

    def test_build_false_breakout_report_uses_signal_diagnostics_for_actionable_count(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            db_path = root / "experience.db"
            meta_model_path = root / "meta_model.json"
            challenger_path = root / "challenger.json"
            minimal_model = {
                "version": "test",
                "trained_at_utc": "2026-04-09T00:00:00Z",
                "sample_count": 1,
                "horizon_days": 5,
                "directional_model": {
                    "feature_names": ["signal_confidence"],
                    "weights": [0.0],
                    "bias": 0.0,
                    "target_type": "classification",
                },
                "trend_up_model": {
                    "feature_names": ["signal_confidence"],
                    "weights": [0.0],
                    "bias": 0.0,
                    "target_type": "classification",
                },
                "return_model": {
                    "feature_names": ["signal_confidence"],
                    "weights": [0.0],
                    "bias": 0.0,
                    "target_type": "regression",
                },
            }
            meta_model_path.write_text(json.dumps(minimal_model), encoding="utf-8")
            challenger_path.write_text(json.dumps(minimal_model), encoding="utf-8")

            store = ExperienceStore(str(db_path))
            batch_dir = root / "paper_runs" / "chosen_run"
            signal_dir = batch_dir / "signal_diagnostics"
            signal_dir.mkdir(parents=True, exist_ok=True)
            signal_path = signal_dir / "2026-04-08.json"
            signal_path.write_text(
                json.dumps(
                    {
                        "rows": [
                            {
                                "ticker": "NVDA",
                                "final_rating": "HOLD",
                                "final_trade_signal": {
                                    "ticker": "NVDA",
                                    "rating": "HOLD",
                                    "confidence": 0.5,
                                    "metadata": {
                                        "signal_id": "sig-1",
                                        "source": "portfolio_manager",
                                    },
                                },
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            batch_summary_path = batch_dir / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "signal_diagnostics_paths": {
                            "2026-04-08": str(signal_path),
                        }
                    }
                ),
                encoding="utf-8",
            )
            store.write_experiences(
                [
                    SignalExperience(
                        trade_date="2026-04-08",
                        ticker="NVDA",
                        channel="paper",
                        run_tag=str(batch_dir.resolve()),
                        signal_id="sig-1",
                        signal_payload={
                            "ticker": "NVDA",
                            "rating": "BUY",
                            "confidence": 0.72,
                            "entry_timing": "next_open",
                            "thesis": "Breakout setup",
                            "metadata": {"source": "portfolio_manager"},
                        },
                        adjusted_signal_payload={
                            "ticker": "NVDA",
                            "rating": "BUY",
                            "confidence": 0.68,
                            "entry_timing": "next_open",
                            "target_weight_hint": 0.08,
                            "holding_horizon_days": 5,
                            "stop_loss_pct": 0.03,
                            "take_profit_pct": 0.08,
                            "thesis": "Breakout setup",
                            "metadata": {"source": "portfolio_manager"},
                        },
                        feature_values={
                            "return_5d": 0.06,
                            "return_20d": 0.09,
                            "ma_gap_5_20": 0.03,
                            "ma_gap_20_60": 0.04,
                            "distance_from_high_20": -0.004,
                            "volatility_20": 0.03,
                            "signal_confidence": 0.72,
                        },
                        context={"market_regime": "bull"},
                        prediction={
                            "directional_success_probability": 0.71,
                            "trend_up_probability": 0.74,
                            "expected_return": 0.022,
                            "sample_count": 42,
                        },
                        label=ExperienceLabel(
                            horizon_days=5,
                            entry_price=100.0,
                            exit_price=97.0,
                            forward_return=-0.03,
                            max_forward_return=0.01,
                            min_forward_return=-0.05,
                            directional_success=0,
                            trend_up_label=0,
                            directional_return=-0.03,
                            after_cost_directional_return=-0.032,
                            after_cost_directional_success=0,
                            max_favorable_excursion=0.01,
                            max_adverse_excursion=-0.05,
                            estimated_round_trip_cost_bps=12.0,
                        ),
                        labels_by_horizon={
                            5: ExperienceLabel(
                                horizon_days=5,
                                entry_price=100.0,
                                exit_price=97.0,
                                forward_return=-0.03,
                                max_forward_return=0.01,
                                min_forward_return=-0.05,
                                directional_success=0,
                                trend_up_label=0,
                                directional_return=-0.03,
                                after_cost_directional_return=-0.032,
                                after_cost_directional_success=0,
                                max_favorable_excursion=0.01,
                                max_adverse_excursion=-0.05,
                                estimated_round_trip_cost_bps=12.0,
                            )
                        },
                    )
                ]
            )

            report = build_false_breakout_report(
                experience_db_path=db_path,
                recent_days=30,
                horizon_days=5,
                batch_summary_path=batch_summary_path,
                output_path=root / "diagnostic_rated_false_breakout_report.json",
            )

            self.assertEqual(report["summary"]["false_breakout_count"], 1)
            self.assertEqual(report["summary"]["actionable_false_breakout_count"], 0)
            self.assertEqual(report["summary"]["actionable_ticker_count"], 0)
            self.assertEqual(report["events"][0]["diagnostic_final_rating"], "HOLD")
            self.assertFalse(report["events"][0]["actionable_after_runtime_veto"])


if __name__ == "__main__":
    unittest.main()
