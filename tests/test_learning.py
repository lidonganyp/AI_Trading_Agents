import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from tradingagents.learning import (
    ExperienceLabel,
    ExperienceStore,
    LearningPrediction,
    SignalExperience,
    apply_meta_overlay_to_signal,
    build_learning_context,
    build_learning_monitor_payload,
    build_meta_model_from_store,
    extract_signal_features,
    label_signal_experience,
    load_meta_model,
    train_meta_model,
)
from tradingagents.signals import EntryTiming, Signal, SignalRating


class _FakeHistoricalProvider:
    def __init__(self):
        self._bars = pd.DataFrame(
            [
                {"date": pd.Timestamp("2026-03-01"), "open": 100.0, "close": 100.0, "volume": 1000},
                {"date": pd.Timestamp("2026-03-02"), "open": 101.0, "close": 102.0, "volume": 1100},
                {"date": pd.Timestamp("2026-03-03"), "open": 102.0, "close": 103.0, "volume": 1200},
                {"date": pd.Timestamp("2026-03-04"), "open": 103.0, "close": 104.0, "volume": 1300},
                {"date": pd.Timestamp("2026-03-05"), "open": 104.0, "close": 106.0, "volume": 1400},
                {"date": pd.Timestamp("2026-03-06"), "open": 106.0, "close": 107.0, "volume": 1500},
                {"date": pd.Timestamp("2026-03-07"), "open": 107.0, "close": 108.0, "volume": 1600},
                {"date": pd.Timestamp("2026-03-08"), "open": 108.0, "close": 109.0, "volume": 1700},
                {"date": pd.Timestamp("2026-03-09"), "open": 109.0, "close": 110.0, "volume": 1800},
                {"date": pd.Timestamp("2026-03-10"), "open": 110.0, "close": 111.0, "volume": 1900},
            ]
        )

    def get_bars_until(self, symbol: str, as_of_date: str, *, lookback_days: int):
        end = pd.Timestamp(as_of_date)
        return self._bars[self._bars["date"] <= end].copy().reset_index(drop=True)

    def get_daily_bars(self, symbol: str, start_date: str, end_date: str):
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        return self._bars[
            (self._bars["date"] >= start) & (self._bars["date"] <= end)
        ].copy().reset_index(drop=True)


class LearningTests(unittest.TestCase):
    def test_extract_signal_features_and_label_experience(self):
        provider = _FakeHistoricalProvider()
        signal = Signal(
            ticker="NVDA",
            rating=SignalRating.BUY,
            confidence=0.7,
            entry_timing=EntryTiming.NEXT_OPEN,
            target_weight_hint=0.12,
            holding_horizon_days=5,
            thesis="trend",
            metadata={"source": "primary_graph", "graph_execution_mode": "compressed"},
        )
        features = extract_signal_features(
            provider=provider,
            signal=signal,
            trade_date="2026-03-05",
            lookback_days=30,
        )
        self.assertIn("signal_confidence", features)
        self.assertIn("return_3d", features)
        self.assertIn("rsi_14", features)

        experience = SignalExperience(
            trade_date="2026-03-05",
            ticker="NVDA",
            channel="paper",
            run_tag="test",
            signal_payload=signal.to_dict(),
            adjusted_signal_payload=signal.to_dict(),
            feature_values=features,
            context={"graph_mode": "compressed"},
        )
        label = label_signal_experience(
            experience,
            provider=provider,
            horizon_days=3,
        )
        self.assertGreater(label.forward_return, 0.0)
        self.assertEqual(label.directional_success, 1)
        self.assertGreater(label.directional_return, 0.0)
        self.assertGreater(label.estimated_round_trip_cost_bps, 0.0)
        self.assertLess(label.after_cost_directional_return, label.directional_return)
        self.assertEqual(label.after_cost_directional_success, 1)

    def test_label_signal_experience_supports_sell_signal_edge(self):
        provider = _FakeHistoricalProvider()
        signal = Signal(
            ticker="NVDA",
            rating=SignalRating.SELL,
            confidence=0.7,
            entry_timing=EntryTiming.NEXT_OPEN,
            target_weight_hint=0.12,
            holding_horizon_days=3,
            thesis="mean reversion",
            metadata={"source": "primary_graph", "graph_execution_mode": "compressed"},
        )
        experience = SignalExperience(
            trade_date="2026-03-05",
            ticker="NVDA",
            channel="paper",
            run_tag="test-sell",
            signal_payload=signal.to_dict(),
            adjusted_signal_payload=signal.to_dict(),
            feature_values=extract_signal_features(
                provider=provider,
                signal=signal,
                trade_date="2026-03-05",
                lookback_days=30,
            ),
            context={"graph_mode": "compressed"},
        )
        label = label_signal_experience(
            experience,
            provider=provider,
            horizon_days=3,
        )
        self.assertGreater(label.forward_return, 0.0)
        self.assertLess(label.directional_return, 0.0)
        self.assertLess(label.after_cost_directional_return, 0.0)
        self.assertEqual(label.after_cost_directional_success, 0)

    def test_experience_store_round_trip_and_training(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "experience.db"
            model_path = Path(temp_dir) / "meta_model.json"
            store = ExperienceStore(str(db_path))

            experiences = []
            for index in range(30):
                confidence = 0.35 + (index / 100.0)
                success = 1 if confidence >= 0.5 else 0
                signal = Signal(
                    ticker="NVDA",
                    rating=SignalRating.BUY,
                    confidence=min(confidence, 0.95),
                    entry_timing=EntryTiming.NEXT_OPEN,
                    target_weight_hint=0.1,
                    thesis="synthetic",
                    metadata={"source": "primary_graph"},
                )
                label = ExperienceLabel(
                    horizon_days=5,
                    entry_price=100.0,
                    exit_price=102.0 if success else 98.0,
                    forward_return=0.02 if success else -0.02,
                    max_forward_return=0.03 if success else 0.0,
                    min_forward_return=-0.01 if success else -0.04,
                    directional_success=success,
                    trend_up_label=success,
                )
                experiences.append(
                    SignalExperience(
                        trade_date=f"2026-03-{(index % 9) + 1:02d}",
                        ticker="NVDA",
                        channel="paper",
                        run_tag=f"run-{index}",
                        signal_payload=signal.to_dict(),
                        adjusted_signal_payload=signal.to_dict(),
                        feature_values={
                            "signal_confidence": confidence,
                            "signal_direction": 1.0,
                            "return_5d": confidence - 0.4,
                        },
                        context={"graph_mode": "compressed"},
                        label=label,
                    )
                )

            store.write_experiences(experiences)
            summary = store.summary()
            self.assertEqual(summary["total_experiences"], 30)
            self.assertEqual(summary["labeled_experiences"], 30)

            training = build_meta_model_from_store(
                store=store,
                model_path=model_path,
                minimum_sample_count=20,
                horizon_days=5,
            )
            self.assertIn(
                training["status"],
                {"trained_and_promoted", "trained_candidate_only"},
            )
            self.assertTrue(model_path.exists())

            model = load_meta_model(model_path)
            self.assertIsNotNone(model)
            strong_signal = Signal(
                ticker="NVDA",
                rating=SignalRating.BUY,
                confidence=0.8,
                entry_timing=EntryTiming.NEXT_OPEN,
                target_weight_hint=0.1,
                thesis="strong",
                metadata={"source": "primary_graph"},
            )
            weak_signal = Signal(
                ticker="NVDA",
                rating=SignalRating.BUY,
                confidence=0.2,
                entry_timing=EntryTiming.NEXT_OPEN,
                target_weight_hint=0.1,
                thesis="weak",
                metadata={"source": "primary_graph"},
            )
            strong_prediction = model.predict(
                {"signal_confidence": 0.8, "signal_direction": 1.0, "return_5d": 0.4}
            )
            weak_prediction = model.predict(
                {"signal_confidence": 0.2, "signal_direction": 1.0, "return_5d": -0.2}
            )
            self.assertGreater(
                strong_prediction.directional_success_probability,
                weak_prediction.directional_success_probability,
            )

            adjusted_strong = apply_meta_overlay_to_signal(strong_signal, strong_prediction)
            adjusted_weak = apply_meta_overlay_to_signal(weak_signal, weak_prediction)
            self.assertIn("learning_prediction", adjusted_strong.metadata)
            self.assertIn(adjusted_weak.rating, {SignalRating.BUY, SignalRating.HOLD})

            context = build_learning_context(
                provider=_FakeHistoricalProvider(),
                ticker="NVDA",
                trade_date="2026-03-05",
                model=model,
            )
            self.assertTrue(context["available"])
            self.assertIn(context["preferred_direction"], {"long", "short", "flat"})
            self.assertIn("long_case", context)
            self.assertIn("short_case", context)

            monitor = build_learning_monitor_payload(
                experience_db_path=db_path,
                meta_model_path=model_path,
                challenger_model_path=Path(temp_dir) / "challenger.json",
            )
            self.assertIn("online_metrics", monitor)
            self.assertIn("recent_30d", monitor["online_metrics"])
            self.assertIn("alerts", monitor["online_metrics"])
            self.assertIn(
                "avg_after_cost_directional_return",
                monitor["online_metrics"]["recent_30d"],
            )
            self.assertIn(
                "avg_max_adverse_excursion",
                monitor["online_metrics"]["recent_30d"],
            )

    def test_build_learning_monitor_payload_can_filter_to_batch_run_tag(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "experience.db"
            store = ExperienceStore(str(db_path))
            model_path = Path(temp_dir) / "meta_model.json"
            challenger_path = Path(temp_dir) / "challenger.json"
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
            model_path.write_text(json.dumps(minimal_model), encoding="utf-8")
            challenger_path.write_text(json.dumps(minimal_model), encoding="utf-8")

            chosen_run = Path(temp_dir) / "paper_runs" / "chosen_run"
            chosen_run.mkdir(parents=True, exist_ok=True)
            other_run = Path(temp_dir) / "paper_runs" / "other_run"
            other_run.mkdir(parents=True, exist_ok=True)
            (chosen_run / "batch_summary.json").write_text("{}", encoding="utf-8")

            label_false = ExperienceLabel(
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
            label_good = ExperienceLabel(
                horizon_days=5,
                entry_price=100.0,
                exit_price=103.0,
                forward_return=0.03,
                max_forward_return=0.04,
                min_forward_return=-0.01,
                directional_success=1,
                trend_up_label=1,
                directional_return=0.03,
                after_cost_directional_return=0.028,
                after_cost_directional_success=1,
                max_favorable_excursion=0.04,
                max_adverse_excursion=-0.01,
                estimated_round_trip_cost_bps=12.0,
            )
            common_signal = {
                "ticker": "NVDA",
                "rating": "BUY",
                "confidence": 0.72,
                "entry_timing": "next_open",
                "target_weight_hint": 0.08,
                "holding_horizon_days": 5,
                "stop_loss_pct": 0.03,
                "take_profit_pct": 0.08,
                "thesis": "Breakout setup",
                "metadata": {"source": "portfolio_manager"},
            }
            common_features = {
                "return_5d": 0.06,
                "return_20d": 0.09,
                "ma_gap_5_20": 0.03,
                "ma_gap_20_60": 0.04,
                "distance_from_high_20": -0.004,
                "volatility_20": 0.03,
                "signal_confidence": 0.72,
            }
            common_prediction = {
                "directional_success_probability": 0.71,
                "trend_up_probability": 0.74,
                "expected_return": 0.022,
                "sample_count": 42,
            }

            store.write_experiences(
                [
                    SignalExperience(
                        trade_date="2026-04-08",
                        ticker="NVDA",
                        channel="paper",
                        run_tag=str(chosen_run.resolve()),
                        signal_payload=common_signal,
                        adjusted_signal_payload=common_signal,
                        feature_values=common_features,
                        context={"market_regime": "bear"},
                        prediction=common_prediction,
                        label=label_false,
                    ),
                    SignalExperience(
                        trade_date="2026-04-08",
                        ticker="NVDA",
                        channel="paper",
                        run_tag=str(other_run.resolve()),
                        signal_payload=common_signal,
                        adjusted_signal_payload=common_signal,
                        feature_values=common_features,
                        context={"market_regime": "bear"},
                        prediction=common_prediction,
                        label=label_good,
                    ),
                ]
            )

            monitor = build_learning_monitor_payload(
                experience_db_path=db_path,
                meta_model_path=model_path,
                challenger_model_path=challenger_path,
                batch_summary_path=chosen_run / "batch_summary.json",
            )

            self.assertEqual(monitor["run_tag_filter"], str(chosen_run.resolve()))
            self.assertEqual(monitor["experience_summary"]["labeled_experiences"], 1)
            self.assertEqual(monitor["full_experience_summary"]["labeled_experiences"], 2)
            self.assertEqual(monitor["online_metrics"]["recent_30d"]["false_breakout_rate"], 1.0)

    def test_build_learning_monitor_payload_can_filter_to_long_only_scope(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "experience.db"
            store = ExperienceStore(str(db_path))
            model_path = Path(temp_dir) / "meta_model.json"
            challenger_path = Path(temp_dir) / "challenger.json"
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
            model_path.write_text(json.dumps(minimal_model), encoding="utf-8")
            challenger_path.write_text(json.dumps(minimal_model), encoding="utf-8")

            buy_label = ExperienceLabel(
                horizon_days=5,
                entry_price=100.0,
                exit_price=103.0,
                forward_return=0.03,
                max_forward_return=0.04,
                min_forward_return=-0.01,
                directional_success=1,
                trend_up_label=1,
                directional_return=0.03,
                after_cost_directional_return=0.028,
                after_cost_directional_success=1,
                max_favorable_excursion=0.04,
                max_adverse_excursion=-0.01,
                estimated_round_trip_cost_bps=12.0,
            )
            sell_label = ExperienceLabel(
                horizon_days=5,
                entry_price=100.0,
                exit_price=103.0,
                forward_return=0.03,
                max_forward_return=0.05,
                min_forward_return=-0.01,
                directional_success=0,
                trend_up_label=1,
                directional_return=-0.03,
                after_cost_directional_return=-0.032,
                after_cost_directional_success=0,
                max_favorable_excursion=0.05,
                max_adverse_excursion=-0.01,
                estimated_round_trip_cost_bps=12.0,
            )
            buy_signal = {
                "ticker": "AMD",
                "rating": "BUY",
                "confidence": 0.72,
                "entry_timing": "next_open",
                "target_weight_hint": 0.08,
                "holding_horizon_days": 5,
                "thesis": "trend continuation",
                "metadata": {"source": "portfolio_manager"},
            }
            sell_signal = {
                "ticker": "MSFT",
                "rating": "UNDERWEIGHT",
                "confidence": 0.76,
                "entry_timing": "next_open",
                "target_weight_hint": 0.02,
                "holding_horizon_days": 5,
                "thesis": "short bias",
                "metadata": {"source": "portfolio_manager"},
            }
            common_features = {
                "return_5d": 0.02,
                "return_20d": 0.05,
                "ma_gap_5_20": 0.01,
                "ma_gap_20_60": 0.02,
                "distance_from_high_20": -0.02,
                "volatility_20": 0.02,
                "signal_confidence": 0.72,
            }
            store.write_experiences(
                [
                    SignalExperience(
                        trade_date="2026-04-08",
                        ticker="AMD",
                        channel="paper",
                        run_tag="scope-test",
                        signal_payload=buy_signal,
                        adjusted_signal_payload=buy_signal,
                        feature_values=common_features,
                        context={"market_regime": "bull"},
                        label=buy_label,
                    ),
                    SignalExperience(
                        trade_date="2026-04-08",
                        ticker="MSFT",
                        channel="paper",
                        run_tag="scope-test",
                        signal_payload=sell_signal,
                        adjusted_signal_payload=sell_signal,
                        feature_values=common_features,
                        context={"market_regime": "high_volatility"},
                        label=sell_label,
                    ),
                ]
            )

            monitor_all = build_learning_monitor_payload(
                experience_db_path=db_path,
                meta_model_path=model_path,
                challenger_model_path=challenger_path,
            )
            monitor_long = build_learning_monitor_payload(
                experience_db_path=db_path,
                meta_model_path=model_path,
                challenger_model_path=challenger_path,
                action_scope="long_only",
            )

            recent_all = monitor_all["online_metrics"]["recent_30d"]
            recent_long = monitor_long["online_metrics"]["recent_30d"]
            self.assertEqual(monitor_long["action_scope"], "long_only")
            self.assertEqual(recent_all["actionable_count"], 2)
            self.assertEqual(recent_long["actionable_count"], 1)
            self.assertEqual(recent_long["ignored_actionable_count"], 1)
            self.assertEqual(recent_long["buyish_count"], 1)
            self.assertEqual(recent_long["sellish_count"], 0)
            self.assertAlmostEqual(recent_long["avg_after_cost_directional_return"], 0.028)
            self.assertNotIn(
                "low_win_rate",
                [item["key"] for item in monitor_long["online_metrics"]["alerts"]],
            )

    def test_apply_meta_overlay_suppresses_weak_fallback_signal(self):
        signal = Signal(
            ticker="NVDA",
            rating=SignalRating.BUY,
            confidence=0.72,
            entry_timing=EntryTiming.NEXT_OPEN,
            target_weight_hint=0.12,
            thesis="fallback",
            metadata={"source": "fallback_rule"},
        )
        prediction = LearningPrediction(
            directional_success_probability=0.51,
            trend_up_probability=0.54,
            expected_return=0.006,
            sample_count=42,
        )

        adjusted = apply_meta_overlay_to_signal(
            signal,
            prediction,
            market_regime={"regime_key": "bull"},
            feature_values={"return_5d": 0.01, "volatility_20": 0.015},
        )

        self.assertEqual(adjusted.rating, SignalRating.HOLD)
        self.assertEqual(adjusted.entry_timing, EntryTiming.NO_ACTION)
        self.assertIsNone(adjusted.target_weight_hint)
        self.assertTrue(adjusted.metadata["learning_overlay"]["failure_mode_suppressed"])
        self.assertIn(
            "fallback_signal_requires_stronger_edge",
            adjusted.metadata["learning_overlay"]["suppressor_flags"],
        )

    def test_apply_meta_overlay_suppresses_high_volatility_breakout_chase(self):
        signal = Signal(
            ticker="NVDA",
            rating=SignalRating.BUY,
            confidence=0.74,
            entry_timing=EntryTiming.NEXT_OPEN,
            target_weight_hint=0.14,
            thesis="breakout",
            metadata={"source": "primary_graph"},
        )
        prediction = LearningPrediction(
            directional_success_probability=0.6,
            trend_up_probability=0.63,
            expected_return=0.01,
            sample_count=64,
        )

        adjusted = apply_meta_overlay_to_signal(
            signal,
            prediction,
            market_regime={"regime_key": "high_volatility"},
            feature_values={
                "distance_from_high_20": -0.001,
                "return_5d": 0.06,
                "return_20d": 0.08,
                "ma_gap_5_20": 0.03,
                "ma_gap_20_60": 0.04,
                "volatility_20": 0.04,
            },
        )

        self.assertEqual(adjusted.rating, SignalRating.HOLD)
        self.assertEqual(adjusted.entry_timing, EntryTiming.NO_ACTION)
        self.assertTrue(adjusted.metadata["learning_overlay"]["failure_mode_suppressed"])
        self.assertIn(
            "high_volatility_breakout_suppressed",
            adjusted.metadata["learning_overlay"]["suppressor_flags"],
        )
        self.assertIn(
            "weak_breakout_chase_suppressed",
            adjusted.metadata["learning_overlay"]["suppressor_flags"],
        )

    def test_apply_meta_overlay_preserves_confidence_for_positive_adaptive_external_long(self):
        signal = Signal(
            ticker="NOW",
            rating=SignalRating.OVERWEIGHT,
            confidence=0.68,
            entry_timing=EntryTiming.NEXT_OPEN,
            target_weight_hint=0.04,
            thesis="adaptive external long",
            metadata={
                "source": "portfolio_manager",
                "adaptive_candidate_context": {
                    "used": True,
                    "selected_external": True,
                    "score": 0.27,
                    "selection_score": 0.28,
                    "long_directional_probability": 0.14,
                    "long_expected_return": 0.044,
                    "short_directional_probability": 0.12,
                    "short_expected_return": 0.051,
                },
            },
        )
        prediction = LearningPrediction(
            directional_success_probability=0.144,
            trend_up_probability=0.84,
            expected_return=0.061,
            sample_count=56,
        )

        adjusted = apply_meta_overlay_to_signal(
            signal,
            prediction,
            market_regime={"regime_key": "bear"},
            feature_values={
                "distance_from_high_20": 0.0,
                "return_5d": 0.101,
                "return_20d": 0.084,
                "ma_gap_5_20": 0.06,
                "ma_gap_20_60": -0.51,
                "volatility_20": 0.034,
            },
        )

        self.assertEqual(adjusted.rating, SignalRating.OVERWEIGHT)
        self.assertGreaterEqual(adjusted.confidence, 0.68)
        self.assertIn(
            "adaptive_external_confidence_floor_applied",
            adjusted.metadata["learning_overlay"]["notes"],
        )

    def test_apply_meta_overlay_canonicalizes_weak_underweight_to_neutral_hold(self):
        signal = Signal(
            ticker="MSFT",
            rating=SignalRating.UNDERWEIGHT,
            confidence=0.57,
            entry_timing=EntryTiming.NEXT_OPEN,
            target_weight_hint=0.0,
            thesis="soft short bias",
            metadata={"source": "portfolio_manager"},
        )
        prediction = LearningPrediction(
            directional_success_probability=0.6,
            trend_up_probability=0.42,
            expected_return=0.004,
            sample_count=48,
        )

        adjusted = apply_meta_overlay_to_signal(
            signal,
            prediction,
            market_regime={"regime_key": "high_volatility"},
            feature_values={"return_5d": -0.01, "volatility_20": 0.02},
        )

        self.assertEqual(adjusted.rating, SignalRating.HOLD)
        self.assertEqual(adjusted.confidence, 0.5)
        self.assertEqual(adjusted.entry_timing, EntryTiming.NO_ACTION)
        self.assertIsNone(adjusted.target_weight_hint)
        self.assertIn(
            "weak_underweight_canonicalized_to_hold",
            adjusted.metadata["learning_overlay"]["notes"],
        )

    def test_apply_meta_overlay_preserves_probe_buyish_confidence_floor(self):
        signal = Signal(
            ticker="AMD",
            rating=SignalRating.OVERWEIGHT,
            confidence=0.64,
            entry_timing=EntryTiming.NEXT_OPEN,
            target_weight_hint=0.02,
            thesis="probe long",
            metadata={
                "source": "portfolio_manager",
                "flat_context_probe": {"used": True},
            },
        )
        prediction = LearningPrediction(
            directional_success_probability=0.22,
            trend_up_probability=0.48,
            expected_return=0.018,
            sample_count=44,
        )

        adjusted = apply_meta_overlay_to_signal(
            signal,
            prediction,
            market_regime={"regime_key": "bear"},
            feature_values={"return_5d": 0.01, "volatility_20": 0.02},
        )

        self.assertEqual(adjusted.rating, SignalRating.OVERWEIGHT)
        self.assertGreaterEqual(adjusted.confidence, 0.6)
        self.assertIn(
            "flat_context_probe_confidence_floor_applied",
            adjusted.metadata["learning_overlay"]["notes"],
        )

    def test_build_learning_monitor_payload_tolerates_invalid_challenger_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "experience.db"
            model_path = Path(temp_dir) / "meta_model.json"
            challenger_path = Path(temp_dir) / "challenger.json"
            store = ExperienceStore(str(db_path))

            experiences = []
            for index in range(25):
                confidence = 0.4 + (index / 100.0)
                signal = Signal(
                    ticker="NVDA",
                    rating=SignalRating.BUY,
                    confidence=min(confidence, 0.95),
                    entry_timing=EntryTiming.NEXT_OPEN,
                    target_weight_hint=0.1,
                    thesis="synthetic",
                    metadata={"source": "primary_graph"},
                )
                label = ExperienceLabel(
                    horizon_days=5,
                    entry_price=100.0,
                    exit_price=102.0,
                    forward_return=0.02,
                    max_forward_return=0.03,
                    min_forward_return=-0.01,
                    directional_success=1,
                    trend_up_label=1,
                )
                experiences.append(
                    SignalExperience(
                        trade_date=f"2026-03-{(index % 9) + 1:02d}",
                        ticker="NVDA",
                        channel="paper",
                        run_tag=f"run-{index}",
                        signal_payload=signal.to_dict(),
                        adjusted_signal_payload=signal.to_dict(),
                        feature_values={
                            "signal_confidence": confidence,
                            "signal_direction": 1.0,
                            "return_5d": confidence - 0.4,
                        },
                        context={"graph_mode": "compressed"},
                        label=label,
                    )
                )

            store.write_experiences(experiences)
            build_meta_model_from_store(
                store=store,
                model_path=model_path,
                minimum_sample_count=20,
                horizon_days=5,
            )
            challenger_path.write_text('{"version":"challenger"}', encoding="utf-8")

            monitor = build_learning_monitor_payload(
                experience_db_path=db_path,
                meta_model_path=model_path,
                challenger_model_path=challenger_path,
            )
            self.assertIsNotNone(monitor.get("challenger_load_error"))
            self.assertIsNone(monitor.get("challenger"))
            self.assertIsNotNone(monitor.get("champion"))

    def test_experience_store_round_trips_signal_id(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "experience.db"
            store = ExperienceStore(str(db_path))
            signal = Signal(
                ticker="NVDA",
                rating=SignalRating.BUY,
                confidence=0.7,
                entry_timing=EntryTiming.NEXT_OPEN,
                target_weight_hint=0.1,
                thesis="traceable",
                metadata={"source": "primary_graph", "signal_id": "sig_test_nvda"},
            )
            experience = SignalExperience(
                trade_date="2026-03-05",
                ticker="NVDA",
                channel="paper",
                run_tag="test-run",
                signal_payload=signal.to_dict(),
                adjusted_signal_payload=signal.to_dict(),
                feature_values={"signal_confidence": 0.7},
                context={"graph_mode": "compressed", "signal_id": "sig_test_nvda"},
                signal_id="sig_test_nvda",
            )

            store.write_experiences([experience])
            loaded = store.load_unlabeled()

        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].signal_id, "sig_test_nvda")
        self.assertEqual(loaded[0].context["signal_id"], "sig_test_nvda")


if __name__ == "__main__":
    unittest.main()
