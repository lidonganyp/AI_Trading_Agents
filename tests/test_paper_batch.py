import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from cli.paper_ops import (
    _apply_adaptive_external_signal_adjustments,
    _apply_bear_buyish_density_quota,
    _apply_native_long_quality_tier_veto,
    _apply_native_long_quality_veto,
    _adaptive_universe_recent_ticker_selection_adjustment,
    _adaptive_universe_recent_ticker_posterior_adjustments,
    _adaptive_watchlist_for_trade_date,
    _allocation_tickers,
    _cross_sectional_long_selection_from_signals,
    run_paper_batch,
    summarize_adaptive_universe,
    summarize_beta_hedge_runtime,
    summarize_cost_stress_summary,
    summarize_cross_sectional_selection,
    summarize_trade_activity,
    summarize_turnover_summary,
    write_allocation_diagnostics_artifacts,
    write_signal_diagnostics_artifacts,
)
from tradingagents.portfolio import AccountState, AllocationConfig, AllocationMarketSnapshot, DeterministicAllocator
from tradingagents.signals import EntryTiming, Signal, SignalRating


def _price_loader(symbol: str, _as_of_date: str) -> pd.DataFrame:
    if symbol.upper() == "SPY":
        return pd.DataFrame(
            [
                {"Date": "2026-03-24", "Open": 400.0, "High": 401.0, "Low": 399.0, "Close": 400.5, "Volume": 1000},
                {"Date": "2026-03-25", "Open": 401.0, "High": 402.0, "Low": 400.0, "Close": 401.5, "Volume": 1000},
            ]
        )
    return pd.DataFrame(
        [
            {"Date": "2026-03-24", "Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.5, "Volume": 1000},
            {"Date": "2026-03-25", "Open": 101.0, "High": 102.0, "Low": 100.0, "Close": 101.5, "Volume": 1000},
            {"Date": "2026-03-26", "Open": 102.0, "High": 103.0, "Low": 101.0, "Close": 102.5, "Volume": 1000},
        ]
    )


class PaperBatchTests(unittest.TestCase):
    def test_allocation_tickers_include_inverse_hedge_symbol_when_enabled(self):
        tickers = _allocation_tickers(
            base_tickers=["NVDA", "MSFT"],
            account=AccountState(cash=100000.0),
            allocator_config=AllocationConfig(
                enable_inverse_etf_hedge=True,
                inverse_hedge_ticker="SH",
            ),
        )

        self.assertEqual(tickers, ["NVDA", "MSFT", "SH"])

    def test_summarize_beta_hedge_runtime_aggregates_daily_risk_metrics(self):
        history, summary = summarize_beta_hedge_runtime(
            [
                {
                    "status": "ok",
                    "trade_date": "2026-03-24",
                    "result": object(),
                    "risk_runtime": {
                        "projected_portfolio_beta": 0.42,
                        "net_beta_before_cap": 0.58,
                        "beta_cap_triggered": True,
                        "beta_scaling_factor": 0.8,
                        "hedge_summary": {
                            "target_count": 1,
                            "target_weight": 0.06,
                            "tickers": ["SH"],
                        },
                    },
                },
                {
                    "status": "ok",
                    "trade_date": "2026-03-25",
                    "result": object(),
                    "risk_runtime": {
                        "projected_portfolio_beta": 0.31,
                        "net_beta_before_cap": 0.31,
                        "beta_cap_triggered": False,
                        "beta_scaling_factor": 1.0,
                        "hedge_summary": {
                            "target_count": 0,
                            "target_weight": 0.0,
                            "tickers": [],
                        },
                    },
                },
            ]
        )

        self.assertEqual(len(history), 2)
        self.assertEqual(summary["beta_cap_triggered_days"], 1)
        self.assertAlmostEqual(summary["beta_cap_triggered_ratio"], 0.5)
        self.assertAlmostEqual(summary["avg_projected_portfolio_beta"], 0.365)
        self.assertAlmostEqual(summary["avg_hedge_target_weight"], 0.06)
        self.assertEqual(summary["hedge_tickers"], ["SH"])

    def test_cross_sectional_selection_promotes_top_primary_hold_candidates(self):
        signals = [
            Signal(
                ticker="NVDA",
                rating=SignalRating.HOLD,
                confidence=0.61,
                metadata={
                    "source": "portfolio_manager",
                    "learning_context": {
                        "preferred_direction": "long",
                        "long_case": {
                            "directional_success_probability": 0.69,
                            "expected_return": 0.032,
                        },
                        "short_case": {
                            "directional_success_probability": 0.46,
                            "expected_return": 0.006,
                        },
                    },
                },
            ),
            Signal(
                ticker="MSFT",
                rating=SignalRating.UNDERWEIGHT,
                confidence=0.59,
                metadata={
                    "source": "portfolio_manager",
                    "learning_context": {
                        "preferred_direction": "long",
                        "long_case": {
                            "directional_success_probability": 0.61,
                            "expected_return": 0.022,
                        },
                        "short_case": {
                            "directional_success_probability": 0.49,
                            "expected_return": 0.008,
                        },
                    },
                },
            ),
            Signal(
                ticker="AMD",
                rating=SignalRating.HOLD,
                confidence=0.58,
                metadata={
                    "source": "portfolio_manager",
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.53,
                            "expected_return": 0.006,
                        },
                        "short_case": {
                            "directional_success_probability": 0.51,
                            "expected_return": 0.005,
                        },
                    },
                },
            ),
            Signal(
                ticker="AVGO",
                rating=SignalRating.HOLD,
                confidence=0.8,
                metadata={
                    "source": "fallback_rule",
                    "learning_context": {
                        "preferred_direction": "long",
                        "long_case": {
                            "directional_success_probability": 0.75,
                            "expected_return": 0.04,
                        },
                        "short_case": {
                            "directional_success_probability": 0.35,
                            "expected_return": 0.005,
                        },
                    },
                },
            ),
        ]

        updated, summary = _cross_sectional_long_selection_from_signals(
            signals,
            allocator_config=AllocationConfig(max_positions=4, max_position_weight=0.15),
        )

        ratings = {signal.ticker: signal.rating.value for signal in updated}
        self.assertEqual(ratings["NVDA"], SignalRating.OVERWEIGHT.value)
        self.assertEqual(ratings["MSFT"], SignalRating.OVERWEIGHT.value)
        self.assertEqual(ratings["AMD"], SignalRating.HOLD.value)
        self.assertEqual(ratings["AVGO"], SignalRating.HOLD.value)
        self.assertEqual(summary["promotion_count"], 2)
        self.assertEqual(summary["promoted_tickers"], ["NVDA", "MSFT"])
        nvda = next(signal for signal in updated if signal.ticker == "NVDA")
        self.assertTrue(nvda.metadata["cross_sectional_selection"]["promoted"])
        self.assertGreaterEqual(nvda.confidence, 0.58)

    def test_cross_sectional_selection_stays_disabled_for_fallback_only_mode(self):
        signals = [
            Signal(
                ticker="NVDA",
                rating=SignalRating.HOLD,
                confidence=0.65,
                metadata={
                    "source": "portfolio_manager",
                    "learning_context": {
                        "preferred_direction": "long",
                        "long_case": {
                            "directional_success_probability": 0.7,
                            "expected_return": 0.03,
                        },
                        "short_case": {
                            "directional_success_probability": 0.4,
                            "expected_return": 0.004,
                        },
                    },
                },
            )
        ]

        updated, summary = _cross_sectional_long_selection_from_signals(
            signals,
            allocator_config=AllocationConfig(),
            signal_mode="fallback_only",
        )

        self.assertEqual(updated[0].rating, SignalRating.HOLD)
        self.assertFalse(summary["enabled"])
        self.assertEqual(summary["reason"], "fallback_only_mode")

    def test_cross_sectional_selection_can_promote_strong_external_adaptive_candidate(self):
        signals = [
            Signal(
                ticker="INTU",
                rating=SignalRating.HOLD,
                confidence=0.58,
                metadata={
                    "source": "portfolio_manager",
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.51,
                            "expected_return": 0.007,
                        },
                        "short_case": {
                            "directional_success_probability": 0.48,
                            "expected_return": 0.006,
                        },
                    },
                    "adaptive_universe": {
                        "selected_external": True,
                        "selected_rank": 1,
                        "score": 0.23,
                    },
                },
            ),
            Signal(
                ticker="NVDA",
                rating=SignalRating.UNDERWEIGHT,
                confidence=0.55,
                metadata={
                    "source": "portfolio_manager",
                    "learning_context": {
                        "preferred_direction": "short",
                        "long_case": {
                            "directional_success_probability": 0.04,
                            "expected_return": -0.05,
                        },
                        "short_case": {
                            "directional_success_probability": 0.71,
                            "expected_return": 0.02,
                        },
                    },
                },
            ),
        ]

        updated, summary = _cross_sectional_long_selection_from_signals(
            signals,
            allocator_config=AllocationConfig(max_positions=3, max_position_weight=0.15),
        )

        ratings = {signal.ticker: signal.rating.value for signal in updated}
        self.assertEqual(ratings["INTU"], SignalRating.OVERWEIGHT.value)
        self.assertEqual(summary["promoted_tickers"], ["INTU"])
        intu = next(signal for signal in updated if signal.ticker == "INTU")
        self.assertTrue(intu.metadata["cross_sectional_selection"]["adaptive_external"])
        self.assertTrue(intu.metadata["cross_sectional_selection"]["external_override_promotable"])

    def test_cross_sectional_selection_can_promote_high_quality_source_side_hold_candidate(self):
        signals = [
            Signal(
                ticker="AMD",
                rating=SignalRating.HOLD,
                confidence=0.5,
                metadata={
                    "source": "portfolio_manager",
                    "canonicalization": {"raw_confidence": 0.69},
                    "learning_prediction": {
                        "directional_success_probability": 0.24,
                        "expected_return": 0.0663,
                    },
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.119,
                            "expected_return": 0.0451,
                            "horizon_predictions": {
                                "5": {"expected_return": 0.0602},
                                "10": {"expected_return": 0.0156},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.088,
                            "expected_return": 0.0516,
                        },
                    },
                },
            ),
            Signal(
                ticker="NVDA",
                rating=SignalRating.UNDERWEIGHT,
                confidence=0.55,
                metadata={
                    "source": "portfolio_manager",
                    "learning_context": {
                        "preferred_direction": "short",
                        "long_case": {
                            "directional_success_probability": 0.04,
                            "expected_return": -0.05,
                        },
                        "short_case": {
                            "directional_success_probability": 0.71,
                            "expected_return": 0.02,
                        },
                    },
                },
            ),
        ]

        updated, summary = _cross_sectional_long_selection_from_signals(
            signals,
            allocator_config=AllocationConfig(
                max_positions=3,
                max_position_weight=0.15,
                enable_selective_source_long_promotion=True,
                selective_source_long_promotion_target_weight=0.03,
            ),
        )

        ratings = {signal.ticker: signal.rating.value for signal in updated}
        self.assertEqual(ratings["AMD"], SignalRating.OVERWEIGHT.value)
        self.assertEqual(summary["promoted_tickers"], ["AMD"])
        amd = next(signal for signal in updated if signal.ticker == "AMD")
        self.assertTrue(amd.metadata["cross_sectional_selection"]["selective_source_promotable"])
        self.assertEqual(amd.target_weight_hint, 0.03)
        self.assertGreaterEqual(amd.confidence, 0.69)
        self.assertEqual(amd.holding_horizon_days, 5)
        self.assertEqual(amd.stop_loss_pct, 0.03)
        self.assertEqual(amd.take_profit_pct, 0.08)

    def test_cross_sectional_selection_can_open_bearish_probe_long_for_high_quality_hold(self):
        signals = [
            Signal(
                ticker="AAPL",
                rating=SignalRating.HOLD,
                confidence=0.5,
                metadata={
                    "source": "portfolio_manager",
                    "canonicalization": {"raw_confidence": 0.74},
                    "learning_prediction": {
                        "directional_success_probability": 0.22,
                        "expected_return": 0.019,
                    },
                    "learning_context": {
                        "preferred_direction": "short",
                        "long_case": {
                            "directional_success_probability": 0.31,
                            "expected_return": 0.026,
                            "horizon_predictions": {
                                "5": {"expected_return": 0.031},
                                "10": {"expected_return": 0.041},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.74,
                            "expected_return": 0.027,
                        },
                    },
                },
            ),
            Signal(
                ticker="NVDA",
                rating=SignalRating.HOLD,
                confidence=0.5,
                metadata={
                    "source": "portfolio_manager",
                    "canonicalization": {"raw_confidence": 0.62},
                    "learning_prediction": {
                        "directional_success_probability": 0.06,
                        "expected_return": -0.01,
                    },
                    "learning_context": {
                        "preferred_direction": "short",
                        "long_case": {
                            "directional_success_probability": 0.05,
                            "expected_return": -0.03,
                        },
                        "short_case": {
                            "directional_success_probability": 0.81,
                            "expected_return": 0.041,
                        },
                    },
                },
            ),
        ]

        updated, summary = _cross_sectional_long_selection_from_signals(
            signals,
            allocator_config=AllocationConfig(
                max_positions=3,
                max_position_weight=0.15,
                enable_selective_source_long_promotion=True,
                selective_source_long_promotion_target_weight=0.03,
            ),
        )

        ratings = {signal.ticker: signal.rating.value for signal in updated}
        self.assertEqual(ratings["AAPL"], SignalRating.OVERWEIGHT.value)
        self.assertEqual(summary["promoted_tickers"], ["AAPL"])
        aapl = next(signal for signal in updated if signal.ticker == "AAPL")
        self.assertTrue(aapl.metadata["cross_sectional_selection"]["bearish_probe_promotable"])
        self.assertEqual(aapl.metadata["cross_sectional_selection"]["position_action_hint"], "probe")
        self.assertEqual(aapl.metadata["position_action_hint"], "probe")
        self.assertEqual(aapl.target_weight_hint, 0.03)
        self.assertGreaterEqual(aapl.confidence, 0.64)
        self.assertEqual(aapl.holding_horizon_days, 3)
        self.assertEqual(aapl.stop_loss_pct, 0.025)
        self.assertEqual(aapl.take_profit_pct, 0.06)

    def test_cross_sectional_selection_skips_flat_hold_when_short_case_has_higher_expected_return(self):
        signals = [
            Signal(
                ticker="JPM",
                rating=SignalRating.HOLD,
                confidence=0.79,
                metadata={
                    "source": "portfolio_manager",
                    "canonicalization": {"raw_confidence": 0.79},
                    "learning_prediction": {
                        "expected_return": 0.035022,
                    },
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.341508,
                            "expected_return": 0.021853,
                            "horizon_predictions": {
                                "5": {"expected_return": 0.040296},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.273023,
                            "expected_return": 0.028305,
                            "horizon_predictions": {
                                "5": {"expected_return": 0.04649},
                            },
                        },
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.088002,
                            "ma_gap_20_60": -0.038694,
                            "ma_gap_5_20": -0.037618,
                            "return_20d": -0.063442,
                            "return_5d": -0.020865,
                            "volatility_20": 0.013835,
                        },
                    },
                },
            )
        ]

        updated, summary = _cross_sectional_long_selection_from_signals(
            signals,
            allocator_config=AllocationConfig(
                max_positions=3,
                max_position_weight=0.15,
                enable_selective_source_long_promotion=True,
                selective_source_long_promotion_target_weight=0.03,
            ),
        )

        self.assertEqual(updated[0].rating, SignalRating.HOLD)
        self.assertEqual(summary["promoted_tickers"], [])

    def test_cross_sectional_selection_keeps_flat_hold_with_better_long_than_short(self):
        signals = [
            Signal(
                ticker="JPM",
                rating=SignalRating.HOLD,
                confidence=0.82,
                metadata={
                    "source": "portfolio_manager",
                    "canonicalization": {"raw_confidence": 0.82},
                    "learning_prediction": {
                        "expected_return": 0.041,
                    },
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.46,
                            "expected_return": 0.036,
                            "horizon_predictions": {
                                "5": {"expected_return": 0.044},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.24,
                            "expected_return": 0.012,
                            "horizon_predictions": {
                                "5": {"expected_return": 0.018},
                            },
                        },
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.081,
                            "ma_gap_20_60": -0.03,
                            "ma_gap_5_20": -0.01,
                            "return_20d": -0.041,
                            "return_5d": -0.015,
                            "volatility_20": 0.014,
                        },
                    },
                },
            )
        ]

        updated, summary = _cross_sectional_long_selection_from_signals(
            signals,
            allocator_config=AllocationConfig(
                max_positions=3,
                max_position_weight=0.15,
                enable_selective_source_long_promotion=True,
                selective_source_long_promotion_target_weight=0.03,
            ),
        )

        self.assertEqual(updated[0].rating, SignalRating.OVERWEIGHT)
        self.assertEqual(summary["promoted_tickers"], ["JPM"])

    def test_bear_buyish_density_quota_caps_selected_external_excess(self):
        signals = [
            Signal(
                ticker="NFLX",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.70,
                metadata={
                    "source": "portfolio_manager",
                    "adaptive_candidate_context": {"selected_external": True, "selection_score": 0.52},
                    "adaptive_universe": {"selected_external": True, "selected_rank": 1, "score": 0.33},
                    "learning_prediction": {"expected_return": 0.12},
                    "learning_context": {
                        "preferred_direction": "long",
                        "long_case": {"directional_success_probability": 0.56, "expected_return": 0.128},
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.04,
                            "return_20d": 0.25,
                            "volatility_20": 0.034,
                        },
                    },
                },
            ),
            Signal(
                ticker="LRCX",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.67,
                metadata={
                    "source": "portfolio_manager",
                    "adaptive_candidate_context": {"selected_external": True, "selection_score": 0.07},
                    "adaptive_universe": {"selected_external": True, "selected_rank": 4, "score": -0.003},
                    "learning_prediction": {"expected_return": 0.042},
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {"directional_success_probability": 0.332, "expected_return": 0.057},
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.024,
                            "return_10d": 0.067,
                            "volatility_20": 0.0355,
                        },
                    },
                },
            ),
        ]

        adjusted, summary = _apply_bear_buyish_density_quota(
            signals,
            allocator_config=AllocationConfig(
                enable_bear_buyish_density_quota=True,
                bear_buyish_daily_quota=6,
                bear_buyish_selected_external_quota=1,
                bear_buyish_flat_probe_quota=1,
                bear_buyish_native_quota=3,
            ),
        )

        ratings = {signal.ticker: signal.rating for signal in adjusted}
        self.assertEqual(ratings["NFLX"], SignalRating.OVERWEIGHT)
        self.assertEqual(ratings["LRCX"], SignalRating.HOLD)
        self.assertEqual(summary["demoted_tickers"], ["LRCX"])
        lrcx = next(signal for signal in adjusted if signal.ticker == "LRCX")
        self.assertTrue(lrcx.metadata["bear_buyish_density_quota"]["applied"])
        self.assertEqual(lrcx.metadata["bear_buyish_density_quota"]["category"], "selected_external")

    def test_bear_buyish_density_quota_caps_daily_total_to_top_ranked(self):
        signals = [
            Signal(
                ticker="ORCL",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.69,
                metadata={
                    "source": "portfolio_manager",
                    "cross_sectional_selection": {"promoted": True},
                    "learning_prediction": {"expected_return": 0.109},
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {"directional_success_probability": 0.316, "expected_return": 0.126},
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": 0.0,
                            "return_5d": 0.071,
                            "ma_gap_20_60": -0.115,
                            "volatility_20": 0.032,
                        },
                    },
                },
            ),
            Signal(
                ticker="NFLX",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.70,
                metadata={
                    "source": "portfolio_manager",
                    "adaptive_candidate_context": {"selected_external": True, "selection_score": 0.52},
                    "adaptive_universe": {"selected_external": True, "selected_rank": 1, "score": 0.33},
                    "learning_prediction": {"expected_return": 0.12},
                    "learning_context": {
                        "preferred_direction": "long",
                        "long_case": {"directional_success_probability": 0.56, "expected_return": 0.128},
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.04,
                            "return_20d": 0.25,
                            "volatility_20": 0.034,
                        },
                    },
                },
            ),
            Signal(
                ticker="AMZN",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.72,
                metadata={
                    "source": "portfolio_manager",
                    "learning_prediction": {"expected_return": 0.058},
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {"directional_success_probability": 0.48, "expected_return": 0.06},
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.017,
                            "return_20d": 0.07,
                            "return_5d": 0.004,
                            "ma_gap_20_60": -0.059,
                            "volatility_20": 0.016,
                        },
                    },
                },
            ),
            Signal(
                ticker="XOM",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.76,
                metadata={
                    "source": "portfolio_manager",
                    "flat_context_probe": {"used": True, "quality_tier": "standard"},
                    "learning_prediction": {"expected_return": 0.03},
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {"directional_success_probability": 0.44, "expected_return": 0.046},
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.013,
                            "return_5d": 0.036,
                            "return_20d": 0.095,
                            "ma_gap_20_60": 0.083,
                            "volatility_20": 0.013,
                        },
                    },
                },
            ),
        ]

        adjusted, summary = _apply_bear_buyish_density_quota(
            signals,
            allocator_config=AllocationConfig(
                enable_bear_buyish_density_quota=True,
                bear_buyish_daily_quota=3,
                bear_buyish_selected_external_quota=1,
                bear_buyish_flat_probe_quota=1,
                bear_buyish_native_quota=3,
            ),
        )

        ratings = {signal.ticker: signal.rating for signal in adjusted}
        self.assertEqual(ratings["ORCL"], SignalRating.OVERWEIGHT)
        self.assertEqual(ratings["NFLX"], SignalRating.OVERWEIGHT)
        self.assertEqual(ratings["AMZN"], SignalRating.OVERWEIGHT)
        self.assertEqual(ratings["XOM"], SignalRating.HOLD)
        self.assertEqual(summary["demoted_tickers"], ["XOM"])

    def test_native_long_quality_tier_veto_demotes_neutral_native_long_below_deployable_floor(self):
        signals = [
            Signal(
                ticker="NFLX",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.67,
                target_weight_hint=0.04,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "canonicalization": {
                        "raw_confidence": 0.69,
                    },
                    "native_long_quality": {
                        "used": True,
                        "tier": "neutral",
                        "score": 0.041,
                    },
                    "learning_context": {
                        "preferred_direction": "long",
                        "long_case": {
                            "directional_success_probability": 0.54,
                            "expected_return": 0.011,
                            "horizon_predictions": {
                                "5": {"expected_return": 0.018},
                                "10": {"expected_return": 0.028},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.49,
                            "expected_return": 0.008,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_tier_veto(
            signals,
            allocator_config=AllocationConfig(enable_native_long_quality_tier_veto=True),
        )

        self.assertEqual(summary["veto_count"], 1)
        self.assertEqual(summary["vetoed_tickers"], ["NFLX"])
        self.assertEqual(adjusted[0].rating, SignalRating.HOLD)
        self.assertEqual(
            adjusted[0].metadata["native_long_quality_tier_veto"]["reason"],
            "neutral_native_long_below_deployable_floor",
        )
        self.assertTrue(
            adjusted[0].metadata["native_long_quality_tier_veto"]["deployable_floor"]["applied"]
        )

    def test_native_long_quality_tier_veto_keeps_constructive_neutral_native_long(self):
        signals = [
            Signal(
                ticker="LLY",
                rating=SignalRating.BUY,
                confidence=0.76,
                target_weight_hint=0.05,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "canonicalization": {
                        "raw_confidence": 0.78,
                    },
                    "native_long_quality": {
                        "used": True,
                        "tier": "neutral",
                        "score": 0.061,
                    },
                    "learning_context": {
                        "preferred_direction": "long",
                        "long_case": {
                            "directional_success_probability": 0.63,
                            "expected_return": 0.014,
                            "horizon_predictions": {
                                "5": {"expected_return": 0.024},
                                "10": {"expected_return": 0.036},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.24,
                            "expected_return": 0.005,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_tier_veto(
            signals,
            allocator_config=AllocationConfig(enable_native_long_quality_tier_veto=True),
        )

        self.assertEqual(summary["veto_count"], 0)
        self.assertEqual(adjusted[0].rating, SignalRating.BUY)
        self.assertNotIn("native_long_quality_tier_veto", adjusted[0].metadata)

    def test_native_long_quality_tier_veto_skips_selected_external_candidate(self):
        signals = [
            Signal(
                ticker="MU",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.66,
                target_weight_hint=0.03,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "adaptive_candidate_context": {
                        "selected_external": True,
                        "used": True,
                        "score": 0.18,
                    },
                    "adaptive_universe": {
                        "selected_external": True,
                        "selected_rank": 1,
                        "score": 0.18,
                    },
                    "native_long_quality": {
                        "used": True,
                        "tier": "fragile",
                        "score": -0.02,
                    },
                    "learning_context": {
                        "preferred_direction": "flat",
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_tier_veto(
            signals,
            allocator_config=AllocationConfig(enable_native_long_quality_tier_veto=True),
        )

        self.assertEqual(summary["veto_count"], 0)
        self.assertEqual(adjusted[0].rating, SignalRating.OVERWEIGHT)
        self.assertNotIn("native_long_quality_tier_veto", adjusted[0].metadata)

    def test_native_long_quality_veto_can_demote_low_quality_native_buyish_signal(self):
        signals = [
            Signal(
                ticker="NVDA",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.67,
                target_weight_hint=0.04,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "learning_prediction": {
                        "directional_success_probability": 0.19,
                        "expected_return": -0.002,
                    },
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.14,
                            "expected_return": -0.0515,
                            "horizon_predictions": {
                                "10": {"expected_return": -0.0002},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.51,
                            "expected_return": -0.0599,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.0016},
                            },
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_veto(
            signals,
            allocator_config=AllocationConfig(
                enable_native_long_quality_veto=True,
                native_long_quality_veto_prediction_expected_return_max=0.02,
                native_long_quality_veto_long_expected_return_max=0.01,
                native_long_quality_veto_long_h10_expected_return_max=0.01,
                native_long_quality_veto_short_h10_expected_return_max=0.01,
                native_long_quality_veto_prediction_probability_max=0.2,
            ),
        )

        self.assertEqual(summary["veto_count"], 1)
        self.assertEqual(summary["vetoed_tickers"], ["NVDA"])
        self.assertEqual(adjusted[0].rating, SignalRating.HOLD)
        self.assertEqual(adjusted[0].entry_timing, EntryTiming.NO_ACTION)
        self.assertIsNone(adjusted[0].target_weight_hint)
        self.assertTrue(adjusted[0].metadata["native_long_quality_veto"]["applied"])
        self.assertEqual(
            adjusted[0].metadata["native_long_quality_veto"]["reason"],
            "low_native_long_quality",
        )

    def test_native_long_quality_veto_can_demote_flat_probe_breakout_in_bear_regime(self):
        signals = [
            Signal(
                ticker="AMD",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.66,
                target_weight_hint=0.02,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "flat_context_probe": {
                        "used": True,
                        "quality_tier": "standard",
                    },
                    "learning_context": {
                        "preferred_direction": "flat",
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.026,
                            "ma_gap_20_60": -0.065,
                            "return_5d": 0.046,
                            "return_10d": 0.011,
                            "volatility_20": 0.027,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_veto(
            signals,
            allocator_config=AllocationConfig(
                enable_native_long_quality_veto=True,
            ),
        )

        self.assertEqual(summary["veto_count"], 1)
        self.assertEqual(summary["vetoed_tickers"], ["AMD"])
        self.assertEqual(adjusted[0].rating, SignalRating.HOLD)
        self.assertEqual(
            adjusted[0].metadata["native_long_quality_veto"]["reason"],
            "flat_context_breakout_guard",
        )
        self.assertTrue(
            adjusted[0].metadata["native_long_quality_veto"]["flat_probe_breakout_guard"]["applied"]
        )

    def test_native_long_quality_veto_can_demote_adaptive_external_breakout_in_bear_regime(self):
        signals = [
            Signal(
                ticker="MU",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.64,
                target_weight_hint=0.03,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "adaptive_candidate_context": {
                        "selected_external": True,
                        "score": 0.175,
                        "selection_score": 0.175,
                    },
                    "learning_context": {
                        "available": False,
                        "reason": "model_unavailable",
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": 0.0,
                            "ma_gap_5_20": 0.021,
                            "ma_gap_20_60": 0.105,
                            "return_5d": 0.135,
                            "return_20d": 0.073,
                            "volatility_20": 0.039,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_veto(
            signals,
            allocator_config=AllocationConfig(enable_native_long_quality_veto=True),
        )

        self.assertEqual(summary["veto_count"], 1)
        self.assertEqual(adjusted[0].rating, SignalRating.HOLD)
        self.assertEqual(
            adjusted[0].metadata["native_long_quality_veto"]["reason"],
            "adaptive_external_breakout_guard",
        )
        self.assertTrue(
            adjusted[0].metadata["native_long_quality_veto"]["adaptive_external_breakout_guard"]["applied"]
        )

    def test_native_long_quality_veto_can_demote_strong_flat_bear_rally_native_long(self):
        signals = [
            Signal(
                ticker="AVGO",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.71,
                target_weight_hint=0.04,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "native_long_quality": {
                        "used": True,
                        "tier": "strong",
                        "score": 0.78,
                    },
                    "learning_prediction": {
                        "directional_success_probability": 0.41,
                        "expected_return": 0.052,
                    },
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.61,
                            "expected_return": 0.031,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.044},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.22,
                            "expected_return": 0.006,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.004},
                            },
                        },
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.012,
                            "ma_gap_5_20": 0.025,
                            "ma_gap_20_60": -0.018,
                            "return_5d": 0.076,
                            "return_20d": 0.034,
                            "volatility_20": 0.021,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_veto(
            signals,
            allocator_config=AllocationConfig(enable_native_long_quality_veto=True),
        )

        self.assertEqual(summary["veto_count"], 1)
        self.assertEqual(adjusted[0].rating, SignalRating.HOLD)
        self.assertEqual(
            adjusted[0].metadata["native_long_quality_veto"]["reason"],
            "strong_flat_bear_rally_guard",
        )
        self.assertTrue(
            adjusted[0].metadata["native_long_quality_veto"]["strong_flat_bear_rally_guard"]["applied"]
        )

    def test_native_long_quality_veto_can_demote_native_flat_bear_long_below_deployable_floor(self):
        signals = [
            Signal(
                ticker="AVGO",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.72,
                target_weight_hint=0.04,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "native_long_quality": {
                        "used": True,
                        "tier": "strong",
                        "score": 0.781158,
                    },
                    "learning_prediction": {
                        "directional_success_probability": 0.269268,
                        "expected_return": 0.056174,
                    },
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.278915,
                            "expected_return": 0.06718,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.175835},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.270296,
                            "expected_return": 0.043853,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.135564},
                            },
                        },
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.009168,
                            "ma_gap_5_20": 0.011062,
                            "ma_gap_20_60": -0.018785,
                            "return_5d": 0.091575,
                            "return_20d": -0.003954,
                            "volatility_20": 0.021079,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_veto(
            signals,
            allocator_config=AllocationConfig(enable_native_long_quality_veto=True),
        )

        self.assertEqual(summary["veto_count"], 1)
        self.assertEqual(adjusted[0].rating, SignalRating.HOLD)
        self.assertEqual(
            adjusted[0].metadata["native_long_quality_veto"]["reason"],
            "native_long_deployable_floor",
        )
        self.assertTrue(
            adjusted[0].metadata["native_long_quality_veto"]["native_long_deployable_floor"][
                "applied"
            ]
        )

    def test_native_long_quality_veto_can_demote_strong_flat_probe_bear_rally_native_long(self):
        signals = [
            Signal(
                ticker="NOW",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.69,
                target_weight_hint=0.02,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "flat_context_probe": {
                        "used": True,
                        "quality_tier": "standard",
                    },
                    "native_long_quality": {
                        "used": True,
                        "tier": "strong",
                        "score": 0.99,
                    },
                    "learning_prediction": {
                        "directional_success_probability": 0.43,
                        "expected_return": 0.11,
                    },
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.67,
                            "expected_return": 0.045,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.052},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.18,
                            "expected_return": 0.006,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.004},
                            },
                        },
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.061,
                            "ma_gap_5_20": 0.026,
                            "ma_gap_20_60": -0.104,
                            "return_5d": 0.001,
                            "return_20d": 0.102,
                            "volatility_20": 0.026,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_veto(
            signals,
            allocator_config=AllocationConfig(enable_native_long_quality_veto=True),
        )

        self.assertEqual(summary["veto_count"], 1)
        self.assertEqual(adjusted[0].rating, SignalRating.HOLD)
        self.assertEqual(
            adjusted[0].metadata["native_long_quality_veto"]["reason"],
            "strong_flat_bear_rally_guard",
        )
        self.assertTrue(
            adjusted[0].metadata["native_long_quality_veto"]["strong_flat_bear_rally_guard"]["applied"]
        )

    def test_native_long_quality_veto_can_demote_flat_probe_bear_extension_near_high(self):
        signals = [
            Signal(
                ticker="XOM",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.71,
                target_weight_hint=0.02,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "flat_context_probe": {
                        "used": True,
                        "quality_tier": "standard",
                    },
                    "native_long_quality": {
                        "used": True,
                        "tier": "strong",
                        "score": 0.617349,
                    },
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.444209,
                            "expected_return": 0.046016,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.083725},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.395203,
                            "expected_return": 0.022689,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.043454},
                            },
                        },
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.012819,
                            "ma_gap_20_60": 0.083094,
                            "ma_gap_5_20": 0.042095,
                            "return_5d": 0.035979,
                            "return_20d": 0.095264,
                            "volatility_20": 0.013029,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_veto(
            signals,
            allocator_config=AllocationConfig(enable_native_long_quality_veto=True),
        )

        self.assertEqual(summary["veto_count"], 1)
        self.assertEqual(adjusted[0].rating, SignalRating.HOLD)
        self.assertEqual(
            adjusted[0].metadata["native_long_quality_veto"]["reason"],
            "flat_probe_bear_extension_guard",
        )
        self.assertTrue(
            adjusted[0].metadata["native_long_quality_veto"]["flat_probe_bear_extension_guard"][
                "applied"
            ]
        )

    def test_native_long_quality_veto_can_demote_flat_probe_bear_pullback(self):
        signals = [
            Signal(
                ticker="QCOM",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.68,
                target_weight_hint=0.02,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "flat_context_probe": {
                        "used": True,
                        "quality_tier": "standard",
                    },
                    "native_long_quality": {
                        "used": True,
                        "tier": "strong",
                        "score": 0.242007,
                    },
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.414062,
                            "expected_return": 0.03514,
                            "horizon_predictions": {
                                "5": {"expected_return": 0.046015},
                                "10": {"expected_return": -0.021942},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.352851,
                            "expected_return": 0.041592,
                            "horizon_predictions": {
                                "5": {"expected_return": 0.052209},
                                "10": {"expected_return": -0.00471},
                            },
                        },
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.080236,
                            "ma_gap_20_60": -0.10011,
                            "ma_gap_5_20": -0.031161,
                            "return_20d": -0.042615,
                            "return_5d": -0.038635,
                            "volatility_20": 0.0154,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_veto(
            signals,
            allocator_config=AllocationConfig(enable_native_long_quality_veto=True),
        )

        self.assertEqual(summary["veto_count"], 1)
        self.assertEqual(adjusted[0].rating, SignalRating.HOLD)
        self.assertEqual(
            adjusted[0].metadata["native_long_quality_veto"]["reason"],
            "flat_probe_bear_pullback_guard",
        )
        self.assertTrue(
            adjusted[0].metadata["native_long_quality_veto"]["flat_probe_bear_pullback_guard"][
                "applied"
            ]
        )

    def test_native_long_quality_veto_keeps_constructive_strong_native_long_with_trend_confirmation(self):
        signals = [
            Signal(
                ticker="AVGO",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.72,
                target_weight_hint=0.04,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "native_long_quality": {
                        "used": True,
                        "tier": "strong",
                        "score": 0.81,
                    },
                    "learning_prediction": {
                        "directional_success_probability": 0.44,
                        "expected_return": 0.048,
                    },
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.63,
                            "expected_return": 0.029,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.041},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.21,
                            "expected_return": 0.005,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.003},
                            },
                        },
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.061,
                            "ma_gap_5_20": -0.004,
                            "ma_gap_20_60": 0.024,
                            "return_5d": 0.014,
                            "return_20d": 0.019,
                            "volatility_20": 0.021,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_veto(
            signals,
            allocator_config=AllocationConfig(enable_native_long_quality_veto=True),
        )

        self.assertEqual(summary["veto_count"], 0)
        self.assertEqual(adjusted[0].rating, SignalRating.OVERWEIGHT)
        self.assertNotIn("native_long_quality_veto", adjusted[0].metadata)

    def test_native_long_quality_veto_keeps_flat_probe_bear_extension_with_clear_edge(self):
        signals = [
            Signal(
                ticker="XOM",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.72,
                target_weight_hint=0.02,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "flat_context_probe": {
                        "used": True,
                        "quality_tier": "standard",
                    },
                    "native_long_quality": {
                        "used": True,
                        "tier": "strong",
                        "score": 0.78,
                    },
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.57,
                            "expected_return": 0.082,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.132},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.36,
                            "expected_return": 0.025,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.064},
                            },
                        },
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.011,
                            "ma_gap_20_60": 0.071,
                            "ma_gap_5_20": 0.034,
                            "return_5d": 0.031,
                            "return_20d": 0.088,
                            "volatility_20": 0.016,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_veto(
            signals,
            allocator_config=AllocationConfig(enable_native_long_quality_veto=True),
        )

        self.assertEqual(summary["veto_count"], 0)
        self.assertEqual(adjusted[0].rating, SignalRating.OVERWEIGHT)
        self.assertNotIn("native_long_quality_veto", adjusted[0].metadata)

    def test_native_long_quality_veto_keeps_flat_probe_bear_pullback_rebound_candidate(self):
        signals = [
            Signal(
                ticker="QCOM",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.69,
                target_weight_hint=0.02,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "flat_context_probe": {
                        "used": True,
                        "quality_tier": "standard",
                    },
                    "native_long_quality": {
                        "used": True,
                        "tier": "strong",
                        "score": 0.296078,
                    },
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.392024,
                            "expected_return": 0.055189,
                            "horizon_predictions": {
                                "5": {"expected_return": 0.069441},
                                "10": {"expected_return": 0.005297},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.301391,
                            "expected_return": 0.061641,
                            "horizon_predictions": {
                                "5": {"expected_return": 0.075635},
                                "10": {"expected_return": 0.022529},
                            },
                        },
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.105267,
                            "ma_gap_20_60": -0.095293,
                            "ma_gap_5_20": -0.052514,
                            "return_20d": -0.089151,
                            "return_5d": -0.027214,
                            "volatility_20": 0.01506,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_veto(
            signals,
            allocator_config=AllocationConfig(enable_native_long_quality_veto=True),
        )

        self.assertEqual(summary["veto_count"], 0)
        self.assertEqual(adjusted[0].rating, SignalRating.OVERWEIGHT)
        self.assertNotIn("native_long_quality_veto", adjusted[0].metadata)

    def test_native_long_quality_veto_keeps_native_flat_bear_long_with_clear_edge(self):
        signals = [
            Signal(
                ticker="AMZN",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.74,
                target_weight_hint=0.04,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "native_long_quality": {
                        "used": True,
                        "tier": "strong",
                        "score": 0.86,
                    },
                    "learning_prediction": {
                        "directional_success_probability": 0.41,
                        "expected_return": 0.061,
                    },
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.48,
                            "expected_return": 0.082,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.142},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.29,
                            "expected_return": 0.028,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.071},
                            },
                        },
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.063,
                            "ma_gap_5_20": 0.006,
                            "ma_gap_20_60": -0.012,
                            "return_5d": 0.022,
                            "return_20d": 0.041,
                            "volatility_20": 0.019,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_veto(
            signals,
            allocator_config=AllocationConfig(enable_native_long_quality_veto=True),
        )

        self.assertEqual(summary["veto_count"], 0)
        self.assertEqual(adjusted[0].rating, SignalRating.OVERWEIGHT)
        self.assertNotIn("native_long_quality_veto", adjusted[0].metadata)

    def test_native_long_quality_veto_can_demote_native_flat_bear_long_without_learning_prediction(self):
        signals = [
            Signal(
                ticker="AVGO",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.71,
                target_weight_hint=0.04,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.278915,
                            "expected_return": 0.06718,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.175835},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.270296,
                            "expected_return": 0.043853,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.135564},
                            },
                        },
                    },
                    "native_long_quality": {
                        "used": True,
                        "tier": "strong",
                        "score": 0.773158,
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.009168,
                            "ma_gap_5_20": 0.011062,
                            "ma_gap_20_60": -0.018785,
                            "return_5d": 0.091575,
                            "return_20d": -0.003954,
                            "volatility_20": 0.021079,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_veto(
            signals,
            allocator_config=AllocationConfig(enable_native_long_quality_veto=True),
        )

        self.assertEqual(summary["veto_count"], 1)
        self.assertEqual(adjusted[0].rating, SignalRating.HOLD)
        self.assertEqual(
            adjusted[0].metadata["native_long_quality_veto"]["reason"],
            "native_long_deployable_floor",
        )

    def test_native_long_quality_veto_keeps_constructive_strong_long_when_trend_is_confirmed(self):
        signals = [
            Signal(
                ticker="AMZN",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.73,
                target_weight_hint=0.04,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "native_long_quality": {
                        "used": True,
                        "tier": "strong",
                        "score": 0.78,
                    },
                    "learning_prediction": {
                        "directional_success_probability": 0.47,
                        "expected_return": 0.043,
                    },
                    "learning_context": {
                        "preferred_direction": "long",
                        "long_case": {
                            "directional_success_probability": 0.62,
                            "expected_return": 0.058,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.069},
                            },
                        },
                        "short_case": {
                            "directional_success_probability": 0.18,
                            "expected_return": 0.004,
                            "horizon_predictions": {
                                "10": {"expected_return": 0.003},
                            },
                        },
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.061,
                            "ma_gap_5_20": 0.011,
                            "ma_gap_20_60": 0.022,
                            "return_5d": 0.004,
                            "return_20d": 0.071,
                            "volatility_20": 0.016,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_veto(
            signals,
            allocator_config=AllocationConfig(enable_native_long_quality_veto=True),
        )

        self.assertEqual(summary["veto_count"], 0)
        self.assertEqual(adjusted[0].rating, SignalRating.OVERWEIGHT)
        self.assertNotIn("native_long_quality_veto", adjusted[0].metadata)

    def test_native_long_quality_veto_keeps_constructive_adaptive_external_candidate_in_bear_regime(self):
        signals = [
            Signal(
                ticker="MU",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.70,
                target_weight_hint=0.03,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "adaptive_candidate_context": {
                        "selected_external": True,
                        "score": 0.147,
                        "selection_score": 0.147,
                    },
                    "learning_context": {
                        "available": False,
                        "reason": "model_unavailable",
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": -0.024,
                            "ma_gap_5_20": -0.031,
                            "ma_gap_20_60": 0.128,
                            "return_5d": 0.045,
                            "return_20d": 0.122,
                            "volatility_20": 0.042,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_veto(
            signals,
            allocator_config=AllocationConfig(enable_native_long_quality_veto=True),
        )

        self.assertEqual(summary["veto_count"], 0)
        self.assertEqual(adjusted[0].rating, SignalRating.OVERWEIGHT)

    def test_native_long_quality_veto_keeps_constructive_flat_probe_in_bear_regime(self):
        signals = [
            Signal(
                ticker="XOM",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.74,
                target_weight_hint=0.02,
                entry_timing=EntryTiming.NEXT_OPEN,
                metadata={
                    "source": "portfolio_manager",
                    "flat_context_probe": {
                        "used": True,
                        "quality_tier": "standard",
                    },
                    "learning_context": {
                        "preferred_direction": "flat",
                    },
                    "learning_runtime_context": {
                        "market_regime": "bear",
                        "feature_snapshot": {
                            "distance_from_high_20": 0.0,
                            "ma_gap_20_60": 0.084,
                            "return_5d": 0.041,
                            "return_10d": 0.116,
                            "volatility_20": 0.012,
                        },
                    },
                },
            )
        ]

        adjusted, summary = _apply_native_long_quality_veto(
            signals,
            allocator_config=AllocationConfig(
                enable_native_long_quality_veto=True,
            ),
        )

        self.assertEqual(summary["veto_count"], 0)
        self.assertEqual(summary["vetoed_tickers"], [])
        self.assertEqual(adjusted[0].rating, SignalRating.OVERWEIGHT)
        self.assertNotIn("native_long_quality_veto", adjusted[0].metadata)

    def test_write_signal_diagnostics_rows_include_native_long_quality(self):
        signal = Signal(
            ticker="MSFT",
            rating=SignalRating.OVERWEIGHT,
            confidence=0.6,
            metadata={
                "source": "portfolio_manager",
                "native_long_quality": {
                    "used": True,
                    "tier": "strong",
                    "score": 0.12,
                },
            },
        )

        payload = write_signal_diagnostics_artifacts(
            output_dir=Path(tempfile.mkdtemp()),
            trade_date="2026-03-24",
            requested_tickers=["MSFT"],
            effective_tickers=["MSFT"],
            signals=[signal],
            signal_errors={},
            adaptive_universe={},
            cross_sectional_selection={},
        )
        diagnostics = json.loads(Path(payload["signal_diagnostics_json"]).read_text())

        self.assertEqual(diagnostics["rows"][0]["native_long_quality"]["tier"], "strong")

    def test_cross_sectional_selection_can_promote_relaxed_external_adaptive_candidate(self):
        signals = [
            Signal(
                ticker="NOW",
                rating=SignalRating.HOLD,
                confidence=0.45,
                metadata={
                    "source": "portfolio_manager",
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.22,
                            "expected_return": 0.018,
                        },
                        "short_case": {
                            "directional_success_probability": 0.12,
                            "expected_return": 0.004,
                        },
                    },
                    "adaptive_universe": {
                        "selected_external": True,
                        "selected_rank": 2,
                        "score": 0.269826,
                        "distance_from_high_20": -0.04,
                        "return_10d": 0.035,
                        "volatility_20": 0.028,
                    },
                },
            ),
            Signal(
                ticker="NFLX",
                rating=SignalRating.HOLD,
                confidence=0.47,
                metadata={
                    "source": "portfolio_manager",
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.056157,
                            "expected_return": -0.193602,
                        },
                        "short_case": {
                            "directional_success_probability": 0.094983,
                            "expected_return": -0.18715,
                        },
                    },
                    "adaptive_universe": {
                        "selected_external": True,
                        "selected_rank": 1,
                        "score": 0.592423,
                    },
                },
            ),
        ]

        updated, summary = _cross_sectional_long_selection_from_signals(
            signals,
            allocator_config=AllocationConfig(
                max_positions=3,
                max_position_weight=0.15,
                min_confidence=0.66,
            ),
        )

        ratings = {signal.ticker: signal.rating.value for signal in updated}
        self.assertEqual(ratings["NOW"], SignalRating.OVERWEIGHT.value)
        self.assertEqual(ratings["NFLX"], SignalRating.HOLD.value)
        self.assertEqual(summary["promoted_tickers"], ["NOW"])
        now_signal = next(signal for signal in updated if signal.ticker == "NOW")
        self.assertTrue(now_signal.metadata["cross_sectional_selection"]["external_override_promotable"])
        self.assertGreaterEqual(now_signal.confidence, 0.69)

    def test_cross_sectional_selection_does_not_promote_extended_external_breakout(self):
        signals = [
            Signal(
                ticker="NOW",
                rating=SignalRating.HOLD,
                confidence=0.45,
                metadata={
                    "source": "portfolio_manager",
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.10,
                            "expected_return": 0.035,
                        },
                        "short_case": {
                            "directional_success_probability": 0.12,
                            "expected_return": 0.046,
                        },
                    },
                    "adaptive_universe": {
                        "selected_external": True,
                        "selected_rank": 1,
                        "score": 0.31,
                        "distance_from_high_20": 0.0,
                        "return_10d": 0.13,
                        "volatility_20": 0.033596,
                    },
                },
            ),
            Signal(
                ticker="NFLX",
                rating=SignalRating.HOLD,
                confidence=0.47,
                metadata={
                    "source": "portfolio_manager",
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.056157,
                            "expected_return": -0.193602,
                        },
                        "short_case": {
                            "directional_success_probability": 0.094983,
                            "expected_return": -0.18715,
                        },
                    },
                    "adaptive_universe": {
                        "selected_external": True,
                        "selected_rank": 1,
                        "score": 0.61,
                        "distance_from_high_20": 0.0,
                        "return_10d": 0.29,
                        "volatility_20": 0.036927,
                    },
                },
            ),
        ]

        updated, summary = _cross_sectional_long_selection_from_signals(
            signals,
            allocator_config=AllocationConfig(
                max_positions=3,
                max_position_weight=0.15,
                min_confidence=0.66,
            ),
        )

        ratings = {signal.ticker: signal.rating.value for signal in updated}
        self.assertEqual(ratings["NOW"], SignalRating.HOLD.value)
        self.assertEqual(ratings["NFLX"], SignalRating.HOLD.value)
        self.assertEqual(summary["promoted_tickers"], [])

    def test_cross_sectional_selection_can_cap_extended_external_candidate_instead_of_full_promotion(self):
        signals = [
            Signal(
                ticker="NOW",
                rating=SignalRating.HOLD,
                confidence=0.45,
                metadata={
                    "source": "portfolio_manager",
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.14442,
                            "expected_return": 0.044172,
                        },
                        "short_case": {
                            "directional_success_probability": 0.124979,
                            "expected_return": 0.050624,
                        },
                    },
                    "adaptive_universe": {
                        "selected_external": True,
                        "selected_rank": 1,
                        "score": 0.269826,
                        "distance_from_high_20": 0.0,
                        "return_10d": 0.12117,
                        "volatility_20": 0.033596,
                    },
                },
            ),
            Signal(
                ticker="NFLX",
                rating=SignalRating.HOLD,
                confidence=0.47,
                metadata={
                    "source": "portfolio_manager",
                    "learning_context": {
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.056157,
                            "expected_return": -0.193602,
                        },
                        "short_case": {
                            "directional_success_probability": 0.094983,
                            "expected_return": -0.18715,
                        },
                    },
                    "adaptive_universe": {
                        "selected_external": True,
                        "selected_rank": 2,
                        "score": 0.592423,
                        "distance_from_high_20": 0.0,
                        "return_10d": 0.287922,
                        "volatility_20": 0.036927,
                    },
                },
            ),
        ]

        updated, summary = _cross_sectional_long_selection_from_signals(
            signals,
            allocator_config=AllocationConfig(
                max_positions=3,
                max_position_weight=0.15,
                min_confidence=0.66,
            ),
        )

        ratings = {signal.ticker: signal.rating.value for signal in updated}
        self.assertEqual(ratings["NOW"], SignalRating.OVERWEIGHT.value)
        self.assertEqual(summary["promoted_tickers"], ["NOW"])
        now_signal = next(signal for signal in updated if signal.ticker == "NOW")
        self.assertEqual(now_signal.target_weight_hint, 0.025)
        self.assertTrue(now_signal.metadata["cross_sectional_selection"]["extended_external_capped"])

    def test_adaptive_external_signal_adjustments_applies_for_high_quality_portfolio_manager_sample(self):
        signal = Signal(
            ticker="NOW",
            rating=SignalRating.HOLD,
            confidence=0.45,
            metadata={
                "source": "portfolio_manager",
                "adaptive_universe": {
                    "selected_external": True,
                    "selected_rank": 1,
                    "score": 0.480754,
                },
                "learning_prediction": {
                    "directional_success_probability": 0.181184,
                    "expected_return": 0.027467,
                },
                "learning_context": {
                    "preferred_direction": "flat",
                    "long_case": {
                        "directional_success_probability": 0.12468,
                        "expected_return": 0.007578,
                    },
                    "short_case": {
                        "directional_success_probability": 0.112932,
                        "expected_return": 0.01403,
                    },
                },
                "learning_runtime_context": {
                    "market_regime": "bull",
                    "feature_snapshot": {
                        "distance_from_high_20": -0.041,
                        "return_10d": 0.032,
                        "volatility_20": 0.028,
                    },
                },
            },
        )

        adjusted, summary = _apply_adaptive_external_signal_adjustments(
            [signal],
            allocator_config=AllocationConfig(min_confidence=0.68, max_position_weight=0.15),
        )

        self.assertEqual(summary["applied_tickers"], ["NOW"])
        updated_signal = adjusted[0]
        self.assertEqual(updated_signal.rating, SignalRating.OVERWEIGHT)
        self.assertGreaterEqual(updated_signal.confidence, 0.69)
        self.assertTrue(updated_signal.metadata["adaptive_external_override"]["applied"])
        self.assertTrue(updated_signal.metadata["adaptive_external_override"]["portfolio_manager_candidate"])
        self.assertGreaterEqual(updated_signal.target_weight_hint or 0.0, 0.035)

    def test_adaptive_external_signal_adjustments_blocks_high_volatility_breakout_sample(self):
        signal = Signal(
            ticker="XOM",
            rating=SignalRating.HOLD,
            confidence=0.45,
            metadata={
                "source": "fallback_rule",
                "adaptive_universe": {
                    "selected_external": True,
                    "selected_rank": 1,
                    "score": 0.242093,
                },
                "learning_prediction": {
                    "directional_success_probability": 0.399031,
                    "expected_return": 0.001138,
                },
                "learning_overlay": {
                    "failure_mode_suppressed": True,
                    "suppressor_flags": [
                        "fallback_signal_requires_stronger_edge",
                        "high_volatility_breakout_suppressed",
                    ],
                },
                "learning_runtime_context": {
                    "market_regime": "high_volatility",
                    "feature_snapshot": {
                        "distance_from_high_20": -0.010556,
                        "return_10d": 0.068321,
                        "volatility_20": 0.013271,
                    },
                },
            },
        )

        adjusted, summary = _apply_adaptive_external_signal_adjustments(
            [signal],
            allocator_config=AllocationConfig(min_confidence=0.70, max_position_weight=0.15),
        )

        self.assertEqual(summary["applied_tickers"], [])
        updated_signal = adjusted[0]
        self.assertEqual(updated_signal.rating, SignalRating.HOLD)
        self.assertFalse(updated_signal.metadata["adaptive_external_override"]["applied"])

    def test_adaptive_external_signal_adjustments_blocks_extended_portfolio_manager_breakout(self):
        signal = Signal(
            ticker="NOW",
            rating=SignalRating.HOLD,
            confidence=0.45,
            metadata={
                "source": "portfolio_manager",
                "adaptive_universe": {
                    "selected_external": True,
                    "selected_rank": 2,
                    "score": 0.480754,
                    "distance_from_high_20": 0.0,
                    "return_10d": 0.192481,
                    "volatility_20": 0.028536,
                },
                "learning_prediction": {
                    "directional_success_probability": 0.181184,
                    "expected_return": 0.027467,
                },
                "learning_context": {
                    "preferred_direction": "flat",
                    "long_case": {
                        "directional_success_probability": 0.12468,
                        "expected_return": 0.007578,
                    },
                    "short_case": {
                        "directional_success_probability": 0.112932,
                        "expected_return": 0.01403,
                    },
                },
                "learning_runtime_context": {
                    "market_regime": "bear",
                    "feature_snapshot": {
                        "distance_from_high_20": 0.0,
                        "volatility_20": 0.028536,
                    },
                },
            },
        )

        adjusted, summary = _apply_adaptive_external_signal_adjustments(
            [signal],
            allocator_config=AllocationConfig(min_confidence=0.66, max_position_weight=0.15),
        )

        self.assertEqual(summary["applied_tickers"], [])
        updated_signal = adjusted[0]
        self.assertEqual(updated_signal.rating, SignalRating.HOLD)
        self.assertFalse(updated_signal.metadata["adaptive_external_override"]["applied"])

    def test_summarize_cross_sectional_selection_aggregates_promotions(self):
        summary = summarize_cross_sectional_selection(
            [
                {
                    "enabled": True,
                    "candidate_count": 4,
                    "actionable_longs_before": 0,
                    "actionable_longs_after": 2,
                    "promotion_count": 2,
                    "promoted_tickers": ["NVDA", "MSFT"],
                },
                {
                    "enabled": True,
                    "candidate_count": 3,
                    "actionable_longs_before": 1,
                    "actionable_longs_after": 2,
                    "promotion_count": 1,
                    "promoted_tickers": ["NVDA"],
                },
                {
                    "enabled": False,
                    "promotion_count": 0,
                    "promoted_tickers": [],
                },
            ]
        )

        self.assertEqual(summary["enabled_days"], 2)
        self.assertEqual(summary["days_with_promotions"], 2)
        self.assertEqual(summary["total_promotion_count"], 3)
        self.assertEqual(summary["promoted_ticker_counts"]["NVDA"], 2)
        self.assertEqual(summary["promoted_ticker_counts"]["MSFT"], 1)
        self.assertAlmostEqual(summary["avg_actionable_longs_after"], 2.0)

    def test_adaptive_watchlist_adds_external_universe_candidates(self):
        class _FakeHistoricalProvider:
            _frames = {
                "NVDA": [100 + (index * 0.6) for index in range(40)],
                "MSFT": [100 + (index * 0.35) for index in range(40)],
                "XOM": [100 + (index * 1.1) for index in range(40)],
                "COST": [100 + (index * 0.8) for index in range(30)] + [124, 125, 126, 127, 128, 129, 130, 129, 128, 126],
                "KO": [100 - (index * 0.2) for index in range(40)],
            }

            def get_bars_until(self, symbol, as_of_date, lookback_days):
                values = self._frames[symbol.upper()]
                dates = pd.date_range(end=pd.Timestamp(as_of_date), periods=len(values), freq="B")
                return pd.DataFrame(
                    {
                        "date": dates,
                        "open": values,
                        "high": [value * 1.01 for value in values],
                        "low": [value * 0.99 for value in values],
                        "close": values,
                        "volume": [2_000_000] * len(values),
                    }
                )

            def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                return pd.Series(
                    {
                        "date": pd.Timestamp(after_date) + pd.Timedelta(days=1),
                        "open": 100.0,
                        "high": 101.0,
                        "low": 99.0,
                        "close": 100.5,
                        "volume": 2_000_000,
                    }
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            universe_path = Path(temp_dir) / "universe.txt"
            universe_path.write_text("XOM\nCOST\nKO\n", encoding="utf-8")
            selected, summary = _adaptive_watchlist_for_trade_date(
                base_tickers=["NVDA", "MSFT"],
                pinned_tickers=["NVDA", "MSFT"],
                trade_date="2026-03-20",
                provider=_FakeHistoricalProvider(),
                enabled=True,
                universe_file=universe_path,
                target_size=4,
            )

        self.assertEqual(selected[:2], ["NVDA", "MSFT"])
        self.assertEqual(len(selected), 2)
        self.assertEqual(summary["selection_pool_reason"], "no_constructive_long_candidates")
        self.assertEqual(summary["selected_external_tickers"], [])
        self.assertEqual(summary["constructive_long_candidate_count"], 0)

    def test_adaptive_watchlist_keeps_inverse_hedge_pinned_without_consuming_external_slot(self):
        class _FakeHistoricalProvider:
            _frames = {
                "NVDA": [100 + (index * 0.6) for index in range(40)],
                "MSFT": [100 + (index * 0.35) for index in range(40)],
                "XOM": [100 + (index * 1.1) for index in range(40)],
                "COST": [100 + (index * 0.8) for index in range(30)] + [124, 125, 126, 127, 128, 129, 130, 129, 128, 126],
                "KO": [100 - (index * 0.2) for index in range(40)],
            }

            def get_bars_until(self, symbol, as_of_date, lookback_days):
                values = self._frames[symbol.upper()]
                dates = pd.date_range(end=pd.Timestamp(as_of_date), periods=len(values), freq="B")
                return pd.DataFrame(
                    {
                        "date": dates,
                        "open": values,
                        "high": [value * 1.01 for value in values],
                        "low": [value * 0.99 for value in values],
                        "close": values,
                        "volume": [2_000_000] * len(values),
                    }
                )

            def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                return pd.Series(
                    {
                        "date": pd.Timestamp(after_date) + pd.Timedelta(days=1),
                        "open": 100.0,
                        "high": 101.0,
                        "low": 99.0,
                        "close": 100.5,
                        "volume": 2_000_000,
                    }
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            universe_path = Path(temp_dir) / "universe.txt"
            universe_path.write_text("XOM\nCOST\nKO\n", encoding="utf-8")
            selected, summary = _adaptive_watchlist_for_trade_date(
                base_tickers=["NVDA", "MSFT"],
                pinned_tickers=["NVDA", "MSFT", "SH"],
                trade_date="2026-03-20",
                provider=_FakeHistoricalProvider(),
                enabled=True,
                universe_file=universe_path,
                target_size=4,
            )

        self.assertEqual(selected[:3], ["NVDA", "MSFT", "SH"])
        self.assertIn("SH", selected)
        self.assertEqual(len(selected), 3)
        self.assertEqual(summary["selected_external_tickers"], [])
        self.assertEqual(summary["selection_pool_reason"], "no_constructive_long_candidates")
        self.assertEqual(summary["slot_exempt_pinned_tickers"], ["SH"])

    def test_adaptive_watchlist_keeps_existing_position_pinned_without_consuming_external_slot(self):
        class _FakeHistoricalProvider:
            _frames = {
                "NVDA": [100 + (index * 0.6) for index in range(40)],
                "MSFT": [100 + (index * 0.35) for index in range(40)],
                "DE": [100 + (index * 0.45) for index in range(40)],
                "XOM": [100 + (index * 1.1) for index in range(40)],
                "COST": [100 + (index * 0.8) for index in range(30)] + [124, 125, 126, 127, 128, 129, 130, 129, 128, 126],
                "KO": [100 - (index * 0.2) for index in range(40)],
            }

            def get_bars_until(self, symbol, as_of_date, lookback_days):
                values = self._frames[symbol.upper()]
                dates = pd.date_range(end=pd.Timestamp(as_of_date), periods=len(values), freq="B")
                return pd.DataFrame(
                    {
                        "date": dates,
                        "open": values,
                        "high": [value * 1.01 for value in values],
                        "low": [value * 0.99 for value in values],
                        "close": values,
                        "volume": [2_000_000] * len(values),
                    }
                )

            def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                return pd.Series(
                    {
                        "date": pd.Timestamp(after_date) + pd.Timedelta(days=1),
                        "open": 100.0,
                        "high": 101.0,
                        "low": 99.0,
                        "close": 100.5,
                        "volume": 2_000_000,
                    }
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            universe_path = Path(temp_dir) / "universe.txt"
            universe_path.write_text("XOM\nCOST\nKO\n", encoding="utf-8")
            selected, summary = _adaptive_watchlist_for_trade_date(
                base_tickers=["NVDA", "MSFT"],
                pinned_tickers=["NVDA", "MSFT", "DE"],
                trade_date="2026-03-20",
                provider=_FakeHistoricalProvider(),
                enabled=True,
                universe_file=universe_path,
                target_size=4,
            )

        self.assertEqual(selected[:3], ["NVDA", "MSFT", "DE"])
        self.assertIn("DE", selected)
        self.assertEqual(len(selected), 3)
        self.assertEqual(summary["selected_external_tickers"], [])
        self.assertEqual(summary["selection_pool_reason"], "no_constructive_long_candidates")
        self.assertEqual(summary["slot_exempt_pinned_tickers"], ["DE"])

    def test_adaptive_watchlist_applies_recent_ticker_posterior_penalty(self):
        class _FakeHistoricalProvider:
            _frames = {
                "NVDA": [100 + (index * 0.6) for index in range(40)],
                "MSFT": [100 + (index * 0.35) for index in range(40)],
                "XOM": [100 + (index * 1.2) for index in range(40)],
                "COST": [100 + (index * 0.7) for index in range(40)],
            }

            def get_bars_until(self, symbol, as_of_date, lookback_days):
                values = self._frames[symbol.upper()]
                dates = pd.date_range(end=pd.Timestamp(as_of_date), periods=len(values), freq="B")
                return pd.DataFrame(
                    {
                        "date": dates,
                        "open": values,
                        "high": [value * 1.01 for value in values],
                        "low": [value * 0.99 for value in values],
                        "close": values,
                        "volume": [2_000_000] * len(values),
                    }
                )

            def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                return pd.Series(
                    {
                        "date": pd.Timestamp(after_date) + pd.Timedelta(days=1),
                        "open": 100.0,
                        "high": 101.0,
                        "low": 99.0,
                        "close": 100.5,
                        "volume": 2_000_000,
                    }
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            universe_path = Path(temp_dir) / "universe.txt"
            universe_path.write_text("XOM\nCOST\n", encoding="utf-8")
            with patch(
                "cli.paper_ops._load_adaptive_universe_meta_model",
                return_value=(object(), None),
            ), patch(
                "cli.paper_ops._adaptive_universe_learning_context_for_candidate",
                side_effect=lambda **kwargs: (
                    {
                        "available": True,
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.09,
                            "expected_return": -0.015,
                        },
                        "short_case": {
                            "directional_success_probability": 0.14,
                            "expected_return": -0.005,
                        },
                    }
                    if kwargs["ticker"] == "XOM"
                    else {
                        "available": True,
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.16,
                            "expected_return": 0.012,
                        },
                        "short_case": {
                            "directional_success_probability": 0.08,
                            "expected_return": 0.004,
                        },
                    }
                ),
            ), patch(
                "cli.paper_ops._adaptive_universe_recent_ticker_posterior_adjustments",
                return_value={
                    "XOM": {
                        "sample_count": 4,
                        "avg_after_cost_return": -0.03,
                        "win_rate": 0.25,
                        "selection_adjustment": -0.28,
                    }
                },
            ):
                selected, summary = _adaptive_watchlist_for_trade_date(
                    base_tickers=["NVDA", "MSFT"],
                    pinned_tickers=["NVDA", "MSFT"],
                    trade_date="2026-03-20",
                    provider=_FakeHistoricalProvider(),
                    enabled=True,
                    universe_file=universe_path,
                    target_size=3,
                )

        self.assertEqual(selected[:2], ["NVDA", "MSFT"])
        self.assertIn("COST", summary["selected_external_tickers"])
        self.assertNotIn("XOM", summary["selected_external_tickers"])

    def test_recent_ticker_selection_adjustment_requires_enough_samples_and_negative_edge(self):
        self.assertEqual(
            _adaptive_universe_recent_ticker_selection_adjustment(
                sample_count=9,
                avg_after_cost_return=-0.04,
                win_rate=0.0,
            ),
            0.0,
        )
        self.assertEqual(
            _adaptive_universe_recent_ticker_selection_adjustment(
                sample_count=18,
                avg_after_cost_return=0.02,
                win_rate=0.2,
            ),
            0.0,
        )
        self.assertLess(
            _adaptive_universe_recent_ticker_selection_adjustment(
                sample_count=18,
                avg_after_cost_return=-0.03,
                win_rate=0.2,
            ),
            0.0,
        )

    def test_adaptive_watchlist_prefers_learning_calibrated_external_candidates(self):
        class _FakeHistoricalProvider:
            _frames = {
                "NVDA": [100 + (index * 0.6) for index in range(40)],
                "MSFT": [100 + (index * 0.35) for index in range(40)],
                "XOM": [100 + (index * 1.3) for index in range(40)],
                "COST": [100 + (index * 0.7) for index in range(40)],
            }

            def get_bars_until(self, symbol, as_of_date, lookback_days):
                values = self._frames[symbol.upper()]
                dates = pd.date_range(end=pd.Timestamp(as_of_date), periods=len(values), freq="B")
                return pd.DataFrame(
                    {
                        "date": dates,
                        "open": values,
                        "high": [value * 1.01 for value in values],
                        "low": [value * 0.99 for value in values],
                        "close": values,
                        "volume": [2_000_000] * len(values),
                    }
                )

            def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                return pd.Series(
                    {
                        "date": pd.Timestamp(after_date) + pd.Timedelta(days=1),
                        "open": 100.0,
                        "high": 101.0,
                        "low": 99.0,
                        "close": 100.5,
                        "volume": 2_000_000,
                    }
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            universe_path = Path(temp_dir) / "universe.txt"
            universe_path.write_text("XOM\nCOST\n", encoding="utf-8")
            with patch(
                "cli.paper_ops._load_adaptive_universe_meta_model",
                return_value=(object(), None),
            ), patch(
                "cli.paper_ops._adaptive_universe_learning_context_for_candidate",
                side_effect=lambda **kwargs: (
                    {
                        "available": True,
                        "preferred_direction": "short",
                        "long_case": {
                            "directional_success_probability": 0.12,
                            "expected_return": -0.02,
                        },
                        "short_case": {
                            "directional_success_probability": 0.8,
                            "expected_return": 0.03,
                        },
                    }
                    if kwargs["ticker"] == "XOM"
                    else {
                        "available": True,
                        "preferred_direction": "long",
                        "long_case": {
                            "directional_success_probability": 0.55,
                            "expected_return": 0.02,
                        },
                        "short_case": {
                            "directional_success_probability": 0.2,
                            "expected_return": 0.0,
                        },
                    }
                ),
            ):
                selected, summary = _adaptive_watchlist_for_trade_date(
                    base_tickers=["NVDA", "MSFT"],
                    pinned_tickers=["NVDA", "MSFT"],
                    trade_date="2026-03-20",
                    provider=_FakeHistoricalProvider(),
                    enabled=True,
                    universe_file=universe_path,
                    target_size=3,
                )

        self.assertEqual(selected[:2], ["NVDA", "MSFT"])
        self.assertIn("COST", summary["selected_external_tickers"])
        self.assertNotIn("XOM", summary["selected_external_tickers"])
        self.assertEqual(summary["learning_calibration"]["enabled"], True)

    def test_adaptive_watchlist_filters_overextended_candidates_and_selects_next_viable_name(self):
        class _FakeHistoricalProvider:
            _frames = {
                "NVDA": [100 + (index * 0.6) for index in range(40)],
                "MSFT": [100 + (index * 0.35) for index in range(40)],
                "NFLX": [100 + (index * 1.4) for index in range(40)],
                "NOW": [100 + (index * 1.0) for index in range(40)],
                "ORCL": [100 + (index * 0.3) for index in range(30)] + [108, 108.5, 109, 109.5, 110, 110.5, 111, 110, 109, 108],
            }

            def get_bars_until(self, symbol, as_of_date, lookback_days):
                values = self._frames[symbol.upper()]
                dates = pd.date_range(end=pd.Timestamp(as_of_date), periods=len(values), freq="B")
                return pd.DataFrame(
                    {
                        "date": dates,
                        "open": values,
                        "high": [value * 1.01 for value in values],
                        "low": [value * 0.99 for value in values],
                        "close": values,
                        "volume": [2_000_000] * len(values),
                    }
                )

            def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                return pd.Series(
                    {
                        "date": pd.Timestamp(after_date) + pd.Timedelta(days=1),
                        "open": 100.0,
                        "high": 101.0,
                        "low": 99.0,
                        "close": 100.5,
                        "volume": 2_000_000,
                    }
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            universe_path = Path(temp_dir) / "universe.txt"
            universe_path.write_text("NFLX\nNOW\nORCL\n", encoding="utf-8")
            with patch(
                "cli.paper_ops._load_adaptive_universe_meta_model",
                return_value=(object(), None),
            ), patch(
                "cli.paper_ops._adaptive_universe_learning_context_for_candidate",
                side_effect=lambda **kwargs: (
                    {
                        "available": True,
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.20,
                            "expected_return": 0.01,
                        },
                        "short_case": {
                            "directional_success_probability": 0.19,
                            "expected_return": 0.012,
                        },
                    }
                    if kwargs["ticker"] == "ORCL"
                    else {
                        "available": True,
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.15,
                            "expected_return": 0.007,
                        },
                        "short_case": {
                            "directional_success_probability": 0.12,
                            "expected_return": 0.014,
                        },
                    }
                ),
            ):
                selected, summary = _adaptive_watchlist_for_trade_date(
                    base_tickers=["NVDA", "MSFT"],
                    pinned_tickers=["NVDA", "MSFT"],
                    trade_date="2026-03-20",
                    provider=_FakeHistoricalProvider(),
                    enabled=True,
                    universe_file=universe_path,
                    target_size=3,
                )

        self.assertEqual(selected[:2], ["NVDA", "MSFT"])
        self.assertIn("ORCL", summary["selected_external_tickers"])
        self.assertNotIn("NFLX", summary["selected_external_tickers"])
        self.assertNotIn("NOW", summary["selected_external_tickers"])

    def test_adaptive_watchlist_prefers_constructive_long_candidates_over_negative_edge_names(self):
        class _FakeHistoricalProvider:
            _frames = {
                "NVDA": [100 + (index * 0.6) for index in range(40)],
                "MSFT": [100 + (index * 0.35) for index in range(40)],
                "NFLX": [100 + (index * 1.4) for index in range(40)],
                "NOW": [100 + (index * 0.9) for index in range(40)],
            }

            def get_bars_until(self, symbol, as_of_date, lookback_days):
                values = self._frames[symbol.upper()]
                dates = pd.date_range(end=pd.Timestamp(as_of_date), periods=len(values), freq="B")
                return pd.DataFrame(
                    {
                        "date": dates,
                        "open": values,
                        "high": [value * 1.01 for value in values],
                        "low": [value * 0.99 for value in values],
                        "close": values,
                        "volume": [2_000_000] * len(values),
                    }
                )

            def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                return pd.Series(
                    {
                        "date": pd.Timestamp(after_date) + pd.Timedelta(days=1),
                        "open": 100.0,
                        "high": 101.0,
                        "low": 99.0,
                        "close": 100.5,
                        "volume": 2_000_000,
                    }
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            universe_path = Path(temp_dir) / "universe.txt"
            universe_path.write_text("NFLX\nNOW\n", encoding="utf-8")
            with patch(
                "cli.paper_ops._load_adaptive_universe_meta_model",
                return_value=(object(), None),
            ), patch(
                "cli.paper_ops._adaptive_universe_learning_context_for_candidate",
                side_effect=lambda **kwargs: (
                    {
                        "available": True,
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.07,
                            "expected_return": -0.03,
                        },
                        "short_case": {
                            "directional_success_probability": 0.11,
                            "expected_return": -0.01,
                        },
                    }
                    if kwargs["ticker"] == "NFLX"
                    else {
                        "available": True,
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.16,
                            "expected_return": 0.012,
                        },
                        "short_case": {
                            "directional_success_probability": 0.09,
                            "expected_return": 0.004,
                        },
                    }
                ),
            ):
                selected, summary = _adaptive_watchlist_for_trade_date(
                    base_tickers=["NVDA", "MSFT"],
                    pinned_tickers=["NVDA", "MSFT"],
                    trade_date="2026-03-20",
                    provider=_FakeHistoricalProvider(),
                    enabled=True,
                    universe_file=universe_path,
                    target_size=4,
                )

        self.assertEqual(selected[:2], ["NVDA", "MSFT"])
        self.assertIn("NOW", summary["selected_external_tickers"])
        self.assertNotIn("NFLX", summary["selected_external_tickers"])
        self.assertEqual(summary["selection_pool_reason"], "constructive_long_candidates")

    def test_adaptive_watchlist_can_use_preferred_recovery_candidates_when_constructive_pool_is_empty(self):
        class _FakeHistoricalProvider:
            _frames = {
                "NVDA": [100 + (index * 0.6) for index in range(40)],
                "MSFT": [100 + (index * 0.35) for index in range(40)],
                "INTU": [100 + (index * 0.25) for index in range(30)] + [106, 106.5, 107, 107.5, 108, 108.5, 109, 108, 107, 106],
                "NFLX": [100 + (index * 1.1) for index in range(40)],
            }

            def get_bars_until(self, symbol, as_of_date, lookback_days):
                values = self._frames[symbol.upper()]
                dates = pd.date_range(end=pd.Timestamp(as_of_date), periods=len(values), freq="B")
                return pd.DataFrame(
                    {
                        "date": dates,
                        "open": values,
                        "high": [value * 1.01 for value in values],
                        "low": [value * 0.99 for value in values],
                        "close": values,
                        "volume": [2_000_000] * len(values),
                    }
                )

            def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                return pd.Series(
                    {
                        "date": pd.Timestamp(after_date) + pd.Timedelta(days=1),
                        "open": 100.0,
                        "high": 101.0,
                        "low": 99.0,
                        "close": 100.5,
                        "volume": 2_000_000,
                    }
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            universe_path = Path(temp_dir) / "universe.txt"
            universe_path.write_text("INTU\nNFLX\n", encoding="utf-8")
            with patch(
                "cli.paper_ops._score_adaptive_universe_candidate",
                side_effect=lambda **kwargs: (
                    {
                        "ticker": "NFLX",
                        "score": 0.32,
                        "return_20d": 0.14,
                        "return_10d": 0.11,
                        "return_5d": 0.08,
                        "trend_strength_20": 0.10,
                        "distance_from_high_20": -0.04,
                        "volatility_20": 0.03,
                        "avg_dollar_volume_20": 2_000_000_000.0,
                    }
                    if kwargs["ticker"] == "NFLX"
                    else {
                        "ticker": "INTU",
                        "score": 0.18,
                        "return_20d": 0.02,
                        "return_10d": 0.04,
                        "return_5d": 0.01,
                        "trend_strength_20": 0.03,
                        "distance_from_high_20": -0.05,
                        "volatility_20": 0.028,
                        "avg_dollar_volume_20": 1_500_000_000.0,
                    }
                ),
            ), patch(
                "cli.paper_ops._load_adaptive_universe_meta_model",
                return_value=(object(), None),
            ), patch(
                "cli.paper_ops._load_adaptive_universe_excluded_tickers",
                return_value=set(),
            ), patch(
                "cli.paper_ops._load_adaptive_universe_preferred_tickers",
                return_value={"INTU"},
            ), patch(
                "cli.paper_ops._adaptive_universe_learning_context_for_candidate",
                side_effect=lambda **kwargs: (
                    {
                        "available": True,
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.12,
                            "expected_return": -0.02,
                        },
                        "short_case": {
                            "directional_success_probability": 0.18,
                            "expected_return": -0.005,
                        },
                    }
                    if kwargs["ticker"] == "NFLX"
                    else {
                        "available": True,
                        "preferred_direction": "flat",
                        "long_case": {
                            "directional_success_probability": 0.13,
                            "expected_return": 0.002,
                        },
                        "short_case": {
                            "directional_success_probability": 0.10,
                            "expected_return": 0.01,
                        },
                    }
                ),
            ), patch(
                "cli.paper_ops._adaptive_universe_recent_ticker_posterior_adjustments",
                return_value={
                    "INTU": {
                        "sample_count": 20,
                        "avg_after_cost_return": -0.002,
                        "win_rate": 0.45,
                        "selection_adjustment": -0.01,
                    }
                },
            ):
                selected, summary = _adaptive_watchlist_for_trade_date(
                    base_tickers=["NVDA", "MSFT"],
                    pinned_tickers=["NVDA", "MSFT"],
                    trade_date="2026-03-20",
                    provider=_FakeHistoricalProvider(),
                    enabled=True,
                    universe_file=universe_path,
                    target_size=3,
                )

        self.assertEqual(selected[:2], ["NVDA", "MSFT"])
        self.assertIn("INTU", summary["selected_external_tickers"])
        self.assertNotIn("NFLX", summary["selected_external_tickers"])
        self.assertEqual(summary["selection_pool_reason"], "preferred_recovery_candidates")

    def test_adaptive_watchlist_respects_excluded_external_candidates(self):
        class _FakeHistoricalProvider:
            _frames = {
                "NVDA": [100 + (index * 0.6) for index in range(40)],
                "MSFT": [100 + (index * 0.35) for index in range(40)],
                "INTU": [100 + (index * 0.8) for index in range(40)],
                "COST": [100 + (index * 0.7) for index in range(40)],
            }

            def get_bars_until(self, symbol, as_of_date, lookback_days):
                values = self._frames[symbol.upper()]
                dates = pd.date_range(end=pd.Timestamp(as_of_date), periods=len(values), freq="B")
                return pd.DataFrame(
                    {
                        "date": dates,
                        "open": values,
                        "high": [value * 1.01 for value in values],
                        "low": [value * 0.99 for value in values],
                        "close": values,
                        "volume": [2_000_000] * len(values),
                    }
                )

            def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                return pd.Series(
                    {
                        "date": pd.Timestamp(after_date) + pd.Timedelta(days=1),
                        "open": 100.0,
                        "high": 101.0,
                        "low": 99.0,
                        "close": 100.5,
                        "volume": 2_000_000,
                    }
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            universe_path = Path(temp_dir) / "universe.txt"
            universe_path.write_text("INTU\nCOST\n", encoding="utf-8")
            with patch(
                "cli.paper_ops._load_adaptive_universe_excluded_tickers",
                return_value={"INTU"},
            ):
                selected, summary = _adaptive_watchlist_for_trade_date(
                    base_tickers=["NVDA", "MSFT"],
                    pinned_tickers=["NVDA", "MSFT"],
                    trade_date="2026-03-20",
                    provider=_FakeHistoricalProvider(),
                    enabled=True,
                    universe_file=universe_path,
                    target_size=3,
                )

        self.assertEqual(selected[:2], ["NVDA", "MSFT"])
        self.assertNotIn("INTU", summary["selected_external_tickers"])
        self.assertIn("INTU", summary["excluded_tickers"])

    def test_summarize_adaptive_universe_aggregates_external_selection(self):
        summary = summarize_adaptive_universe(
            [
                {
                    "enabled": True,
                    "candidate_count": 5,
                    "selected_tickers": ["NVDA", "MSFT", "XOM", "COST"],
                    "selected_external_tickers": ["XOM", "COST"],
                },
                {
                    "enabled": True,
                    "candidate_count": 4,
                    "selected_tickers": ["NVDA", "MSFT", "XOM"],
                    "selected_external_tickers": ["XOM"],
                },
                {
                    "enabled": False,
                    "selected_external_tickers": [],
                },
            ]
        )

        self.assertEqual(summary["enabled_days"], 2)
        self.assertEqual(summary["days_with_external_expansion"], 2)
        self.assertEqual(summary["selected_external_ticker_counts"]["XOM"], 2)
        self.assertEqual(summary["selected_external_ticker_counts"]["COST"], 1)

    def test_write_signal_diagnostics_artifacts_persists_external_candidate_details(self):
        signal = Signal(
            ticker="INTU",
            rating=SignalRating.OVERWEIGHT,
            confidence=0.61,
            metadata={
                "source": "portfolio_manager",
                "learning_context": {"preferred_direction": "long"},
                "adaptive_universe": {"selected_external": True, "selected_rank": 1, "score": 0.23},
                "cross_sectional_selection": {"promoted": True, "rank": 1, "score": 0.02},
            },
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            paths = write_signal_diagnostics_artifacts(
                output_dir=Path(temp_dir),
                trade_date="2026-03-20",
                requested_tickers=["NVDA", "MSFT"],
                effective_tickers=["NVDA", "MSFT", "INTU"],
                signals=[signal],
                adaptive_universe={"selected_external_tickers": ["INTU"]},
                cross_sectional_selection={"promoted_tickers": ["INTU"]},
            )
            payload = json.loads(Path(paths["signal_diagnostics_json"]).read_text(encoding="utf-8"))

        self.assertEqual(payload["trade_date"], "2026-03-20")
        self.assertEqual(payload["rows"][0]["ticker"], "INTU")
        self.assertTrue(payload["rows"][0]["adaptive_universe"]["selected_external"])
        self.assertEqual(payload["rows"][0]["final_trade_signal"]["rating"], "OVERWEIGHT")

    def test_write_allocation_diagnostics_artifacts_records_suppression_reason(self):
        signal = Signal(
            ticker="INTU",
            rating=SignalRating.BUY,
            confidence=0.4,
            target_weight_hint=0.05,
            metadata={"source": "portfolio_manager"},
        )
        allocator = DeterministicAllocator(
            AllocationConfig(
                min_confidence=0.55,
                min_rebalance_weight_delta=0.01,
            )
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            paths = write_allocation_diagnostics_artifacts(
                output_dir=Path(temp_dir),
                trade_date="2026-03-20",
                signals=[signal],
                prices={"INTU": 100.0},
                current_weights={"INTU": 0.0},
                allocator=allocator,
                market_snapshot=AllocationMarketSnapshot(),
                preliminary_targets=[],
                adjusted_targets=[],
                final_intents=[],
                forced_exit_intents=[],
                risk_runtime={},
            )
            payload = json.loads(Path(paths["allocation_diagnostics_json"]).read_text(encoding="utf-8"))

        self.assertEqual(payload["trade_date"], "2026-03-20")
        self.assertEqual(payload["rows"][0]["ticker"], "INTU")
        self.assertIn("below_allocator_min_confidence", payload["rows"][0]["suppression_reasons"])

    def test_run_paper_batch_generates_summary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            class _FakeHistoricalProvider:
                def __init__(self, *args, **kwargs):
                    pass

                def get_daily_bars(self, symbol, start_date, end_date):
                    frame = _price_loader(symbol, end_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    mask = (frame["date"] >= pd.Timestamp(start_date)) & (frame["date"] <= pd.Timestamp(end_date))
                    return frame.loc[mask].reset_index(drop=True)

                def get_latest_bar_on_or_before(self, symbol, as_of_date):
                    frame = self.get_daily_bars(symbol, "2026-03-24", as_of_date)
                    return frame.iloc[-1]

                def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                    frame = _price_loader(symbol, after_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    later = frame[frame["date"] > pd.Timestamp(after_date)]
                    return later.iloc[0]

                def get_bars_until(self, symbol, as_of_date, lookback_days):
                    return self.get_daily_bars(symbol, "2026-01-01", as_of_date)

            class _FakeBatchResult:
                def __init__(self, trade_date):
                    from tradingagents.signals import Signal, SignalRating

                    self.signals = [
                        Signal(
                            ticker="NVDA",
                            rating=SignalRating.BUY,
                            confidence=0.8,
                            metadata={"source": "fallback_rule"},
                        )
                    ]
                    self.errors = {}
                    self.trade_date = trade_date

            class _FakeSignalProvider:
                def __init__(self, *args, **kwargs):
                    pass

                def signals_for_date(self, trade_date):
                    return _FakeBatchResult(trade_date)

            with patch("tradingagents.dataflows.HistoricalDataProvider", _FakeHistoricalProvider), patch(
                "cli.paper_ops.run_paper_once",
                side_effect=lambda **kwargs: {
                    "status": "ok",
                    "trade_date": kwargs["trade_date"],
                    "result": object(),
                    "signal_errors": {},
                    "signal_sources": {"NVDA": "fallback_rule"},
                    "signal_runtime": {
                        "signal_generation_duration_seconds": 1.5,
                        "primary_signal_count": 1,
                        "fallback_signal_count": 0,
                        "snapshot_cache_status_counts": {"hit": 2},
                        "signal_diagnostics_artifact_paths": {"signal_diagnostics_json": "signals/2026-03-24.json"},
                        "allocation_diagnostics_artifact_paths": {"allocation_diagnostics_json": "alloc/2026-03-24.json"},
                        "snapshot_prefetch_summary": {
                            "enabled": True,
                            "task_count": 3,
                            "completed_count": 3,
                            "error_count": 0,
                            "duration_seconds": 0.5,
                        },
                    },
                    "runtime_error": None,
                    "output_dir": str(kwargs["output_dir"]),
                },
            ):
                result = run_paper_batch(
                    tickers=["NVDA"],
                    selected_analysts=["market"],
                    start_date="2026-03-24",
                    end_date="2026-03-25",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "paper_batch",
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

            self.assertTrue(os.path.exists(result["summary_path"]))
            self.assertEqual(result["summary"]["status"], "ok")
            self.assertEqual(result["summary"]["completed_count"], 2)
            self.assertIn("fallback_rule", result["summary"]["signal_source_summary"])
            self.assertEqual(result["summary"]["snapshot_cache_status_summary"]["hit"], 4)
            self.assertEqual(result["summary"]["snapshot_prefetch_summary"]["enabled_runs"], 2)
            self.assertEqual(result["summary"]["snapshot_prefetch_summary"]["total_task_count"], 6)
            self.assertEqual(result["summary"]["signal_pipeline_summary"]["signal_max_concurrency"], None)
            self.assertIn("cross_sectional_selection_summary", result["summary"])
            self.assertIn("signal_diagnostics_paths", result["summary"])
            self.assertIn("allocation_diagnostics_paths", result["summary"])
            self.assertEqual(result["summary"]["total_primary_signal_count"], 2)
            self.assertEqual(result["summary"]["total_fallback_signal_count"], 0)
            self.assertIn("after_cost_performance", result["summary"])
            self.assertIn("turnover_summary", result["summary"])
            self.assertIn("cost_stress_summary", result["summary"])

    def test_run_paper_batch_summarizes_trade_activity(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            class _FakeHistoricalProvider:
                def __init__(self, *args, **kwargs):
                    pass

                def get_daily_bars(self, symbol, start_date, end_date):
                    frame = _price_loader(symbol, end_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    mask = (frame["date"] >= pd.Timestamp(start_date)) & (frame["date"] <= pd.Timestamp(end_date))
                    return frame.loc[mask].reset_index(drop=True)

                def get_latest_bar_on_or_before(self, symbol, as_of_date):
                    frame = self.get_daily_bars(symbol, "2026-03-24", as_of_date)
                    return frame.iloc[-1]

                def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                    frame = _price_loader(symbol, after_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    later = frame[frame["date"] > pd.Timestamp(after_date)]
                    return later.iloc[0]

                def get_bars_until(self, symbol, as_of_date, lookback_days):
                    return self.get_daily_bars(symbol, "2026-01-01", as_of_date)

            day_results = {
                "2026-03-24": SimpleNamespace(
                    signal_count=4,
                    target_count=2,
                    intent_count=1,
                    execution_count=1,
                    nav=101000.0,
                ),
                "2026-03-25": SimpleNamespace(
                    signal_count=3,
                    target_count=1,
                    intent_count=0,
                    execution_count=0,
                    nav=101000.0,
                ),
            }

            with patch("tradingagents.dataflows.HistoricalDataProvider", _FakeHistoricalProvider), patch(
                "cli.paper_ops.run_paper_once",
                side_effect=lambda **kwargs: {
                    "status": "ok",
                    "trade_date": kwargs["trade_date"],
                    "result": day_results[kwargs["trade_date"]],
                    "signal_errors": {},
                    "signal_sources": {"NVDA": "fallback_rule"},
                    "signal_runtime": {
                        "signal_generation_duration_seconds": 0.5,
                        "primary_signal_count": 1,
                        "fallback_signal_count": 0,
                        "snapshot_cache_status_counts": {},
                        "snapshot_prefetch_summary": {},
                    },
                    "runtime_error": None,
                    "output_dir": str(kwargs["output_dir"]),
                },
            ):
                result = run_paper_batch(
                    tickers=["NVDA"],
                    selected_analysts=["market"],
                    start_date="2026-03-24",
                    end_date="2026-03-25",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "paper_batch",
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

            trade_activity = result["summary"]["trade_activity"]
            self.assertEqual(trade_activity["total_signal_count"], 7)
            self.assertEqual(trade_activity["total_target_count"], 3)
            self.assertEqual(trade_activity["total_intent_count"], 1)
            self.assertEqual(trade_activity["total_execution_count"], 1)
            self.assertEqual(trade_activity["days_with_targets"], 2)
            self.assertEqual(trade_activity["days_with_intents"], 1)
            self.assertEqual(trade_activity["days_with_executions"], 1)
            self.assertEqual(trade_activity["days_with_exposure"], 0)
            self.assertTrue(trade_activity["had_intents"])
            self.assertTrue(trade_activity["had_executions"])
            self.assertFalse(trade_activity["had_exposure"])
            self.assertTrue(trade_activity["has_trade_evidence"])

    def test_run_paper_batch_emits_runtime_contract_summary(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            class _FakeHistoricalProvider:
                def __init__(self, *args, **kwargs):
                    pass

                def get_daily_bars(self, symbol, start_date, end_date):
                    frame = _price_loader(symbol, end_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    mask = (frame["date"] >= pd.Timestamp(start_date)) & (frame["date"] <= pd.Timestamp(end_date))
                    return frame.loc[mask].reset_index(drop=True)

                def get_latest_bar_on_or_before(self, symbol, as_of_date):
                    frame = self.get_daily_bars(symbol, "2026-03-24", as_of_date)
                    return frame.iloc[-1]

                def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                    frame = _price_loader(symbol, after_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    later = frame[frame["date"] > pd.Timestamp(after_date)]
                    return later.iloc[0]

                def get_bars_until(self, symbol, as_of_date, lookback_days):
                    return self.get_daily_bars(symbol, "2026-01-01", as_of_date)

            runtime_contract = {
                "mode": {
                    "name": "paper",
                    "allow_real_orders": False,
                },
                "gateway_registry": {
                    "gateways": [
                        {
                            "kind": "signal_provider",
                            "name": "HybridWatchlistSignalProvider",
                            "transport": "hybrid",
                            "capabilities": ["watchlist_signals", "graph_primary"],
                        }
                    ]
                },
                "lifecycle": {
                    "summary": {
                        "total_duration_seconds": 1.0,
                        "error_stage": None,
                    },
                    "stage_order": ["initialize", "execute"],
                    "stages": [
                        {"name": "initialize", "status": "ok", "duration_seconds": 0.4},
                        {"name": "execute", "status": "ok", "duration_seconds": 0.6},
                    ],
                },
            }

            with patch("tradingagents.dataflows.HistoricalDataProvider", _FakeHistoricalProvider), patch(
                "cli.paper_ops.run_paper_once",
                side_effect=lambda **kwargs: {
                    "status": "ok",
                    "trade_date": kwargs["trade_date"],
                    "result": SimpleNamespace(signal_count=1, target_count=1, intent_count=1, execution_count=1, nav=100100.0),
                    "signal_errors": {},
                    "signal_sources": {"NVDA": "portfolio_manager"},
                    "signal_runtime": {
                        "signal_generation_duration_seconds": 0.3,
                        "primary_signal_count": 1,
                        "fallback_signal_count": 0,
                        "snapshot_cache_status_counts": {},
                        "snapshot_prefetch_summary": {},
                    },
                    "learning_runtime": {},
                    "runtime_contract": runtime_contract,
                    "runtime_error": None,
                    "output_dir": str(Path(temp_dir) / "paper_batch"),
                },
            ):
                result = run_paper_batch(
                    tickers=["NVDA"],
                    selected_analysts=["market"],
                    start_date="2026-03-24",
                    end_date="2026-03-25",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "paper_batch",
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

        runtime_summary = result["summary"]["runtime_contract"]
        self.assertEqual(runtime_summary["mode"]["name"], "paper")
        self.assertEqual(
            runtime_summary["gateway_registry"]["kind_summary"]["signal_provider"]["names"],
            ["HybridWatchlistSignalProvider"],
        )
        self.assertEqual(
            runtime_summary["lifecycle"]["stage_summary"]["execute"]["ok_count"],
            2,
        )

    def test_run_paper_batch_aggregates_learning_suppressors(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            class _FakeHistoricalProvider:
                def __init__(self, *args, **kwargs):
                    pass

                def get_daily_bars(self, symbol, start_date, end_date):
                    frame = _price_loader(symbol, end_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    mask = (frame["date"] >= pd.Timestamp(start_date)) & (frame["date"] <= pd.Timestamp(end_date))
                    return frame.loc[mask].reset_index(drop=True)

                def get_latest_bar_on_or_before(self, symbol, as_of_date):
                    frame = self.get_daily_bars(symbol, "2026-03-24", as_of_date)
                    return frame.iloc[-1]

                def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                    frame = _price_loader(symbol, after_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    later = frame[frame["date"] > pd.Timestamp(after_date)]
                    return later.iloc[0]

                def get_bars_until(self, symbol, as_of_date, lookback_days):
                    return self.get_daily_bars(symbol, "2026-01-01", as_of_date)

            with patch("tradingagents.dataflows.HistoricalDataProvider", _FakeHistoricalProvider), patch(
                "cli.paper_ops.run_paper_once",
                side_effect=[
                    {
                        "status": "ok",
                        "trade_date": "2026-03-24",
                        "result": SimpleNamespace(signal_count=1, target_count=0, intent_count=0, execution_count=0, nav=100000.0),
                        "signal_errors": {},
                        "signal_sources": {"NVDA": "fallback_rule"},
                        "signal_runtime": {
                            "signal_generation_duration_seconds": 0.4,
                            "primary_signal_count": 1,
                            "fallback_signal_count": 1,
                            "snapshot_cache_status_counts": {},
                            "snapshot_prefetch_summary": {},
                        },
                        "learning_runtime": {
                            "model_loaded": True,
                            "recorded_count": 1,
                            "prediction_count": 2,
                            "adjusted_count": 1,
                            "suppressor_summary": {
                                "overlay_applied_count": 2,
                                "suppressed_count": 1,
                                "fallback_suppressed_count": 1,
                                "suppressed_source_counts": {"fallback_rule": 1},
                                "suppressor_reason_counts": {"fallback_signal_requires_stronger_edge": 1},
                            },
                        },
                        "runtime_error": None,
                        "output_dir": str(Path(temp_dir) / "paper_batch"),
                    },
                    {
                        "status": "ok",
                        "trade_date": "2026-03-25",
                        "result": SimpleNamespace(signal_count=1, target_count=0, intent_count=0, execution_count=0, nav=100100.0),
                        "signal_errors": {},
                        "signal_sources": {"MSFT": "primary_graph"},
                        "signal_runtime": {
                            "signal_generation_duration_seconds": 0.3,
                            "primary_signal_count": 1,
                            "fallback_signal_count": 0,
                            "snapshot_cache_status_counts": {},
                            "snapshot_prefetch_summary": {},
                        },
                        "learning_runtime": {
                            "model_loaded": True,
                            "recorded_count": 1,
                            "prediction_count": 2,
                            "adjusted_count": 1,
                            "suppressor_summary": {
                                "overlay_applied_count": 2,
                                "suppressed_count": 2,
                                "fallback_suppressed_count": 0,
                                "suppressed_source_counts": {"primary_graph": 2},
                                "suppressor_reason_counts": {"high_volatility_breakout_suppressed": 2},
                            },
                        },
                        "runtime_error": None,
                        "output_dir": str(Path(temp_dir) / "paper_batch"),
                    },
                ],
            ):
                result = run_paper_batch(
                    tickers=["NVDA", "MSFT"],
                    selected_analysts=["market"],
                    start_date="2026-03-24",
                    end_date="2026-03-25",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "paper_batch",
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

        learning_runtime = result["summary"]["learning_runtime"]
        suppressor_summary = learning_runtime["suppressor_summary"]
        self.assertEqual(learning_runtime["prediction_count"], 4)
        self.assertEqual(suppressor_summary["overlay_applied_count"], 4)
        self.assertEqual(suppressor_summary["suppressed_count"], 3)
        self.assertEqual(suppressor_summary["fallback_suppressed_count"], 1)
        self.assertEqual(suppressor_summary["suppressed_run_count"], 2)
        self.assertAlmostEqual(suppressor_summary["suppressed_ratio"], 0.75)
        self.assertEqual(suppressor_summary["suppressor_reason_counts"]["fallback_signal_requires_stronger_edge"], 1)
        self.assertEqual(suppressor_summary["suppressor_reason_counts"]["high_volatility_breakout_suppressed"], 2)

    def test_summarize_trade_activity_counts_exposure(self):
        results = [
            {
                "status": "ok",
                "result": SimpleNamespace(
                    signal_count=2,
                    target_count=1,
                    intent_count=0,
                    execution_count=0,
                ),
            },
            {
                "status": "ok",
                "result": SimpleNamespace(
                    signal_count=1,
                    target_count=0,
                    intent_count=0,
                    execution_count=0,
                ),
            },
        ]
        equity_curve = [
            {"snapshot_date": "2026-03-24", "market_value": 2500.0, "nav": 102500.0},
            {"snapshot_date": "2026-03-25", "market_value": 1000.0, "nav": 101000.0},
        ]

        trade_activity = summarize_trade_activity(results, equity_curve)

        self.assertEqual(trade_activity["total_signal_count"], 3)
        self.assertEqual(trade_activity["total_target_count"], 1)
        self.assertEqual(trade_activity["total_intent_count"], 0)
        self.assertEqual(trade_activity["total_execution_count"], 0)
        self.assertEqual(trade_activity["days_with_exposure"], 2)
        self.assertTrue(trade_activity["had_exposure"])
        self.assertTrue(trade_activity["has_trade_evidence"])
        self.assertEqual(trade_activity["days_with_trade_evidence"], 2)
        self.assertAlmostEqual(trade_activity["trade_evidence_day_ratio"], 1.0)
        self.assertAlmostEqual(trade_activity["avg_gross_exposure_ratio"], 0.017146, places=6)
        self.assertAlmostEqual(trade_activity["max_gross_exposure_ratio"], 0.02439, places=5)
        self.assertEqual(trade_activity["max_market_value"], 2500.0)
        self.assertEqual(trade_activity["final_market_value"], 1000.0)

    def test_summarize_turnover_summary_aggregates_execution_records(self):
        results = [
            {
                "status": "ok",
                "result": SimpleNamespace(
                    execution_records=[
                        {
                            "snapshot_date": "2026-03-24",
                            "ticker": "NVDA",
                            "side": "buy",
                            "quantity": 10.0,
                            "price": 100.0,
                            "notional": 1000.0,
                            "fees": 1.0,
                            "slippage_bps": 10,
                        }
                    ]
                ),
            },
            {
                "status": "ok",
                "result": SimpleNamespace(
                    execution_records=[
                        {
                            "snapshot_date": "2026-03-25",
                            "ticker": "NVDA",
                            "side": "sell",
                            "quantity": 5.0,
                            "price": 110.0,
                            "notional": 550.0,
                            "fees": 0.5,
                            "slippage_bps": 5,
                        }
                    ]
                ),
            },
        ]
        equity_curve = [
            {"snapshot_date": "2026-03-24", "market_value": 1000.0, "nav": 100000.0},
            {"snapshot_date": "2026-03-25", "market_value": 0.0, "nav": 100500.0},
        ]

        summary = summarize_turnover_summary(results, equity_curve)

        self.assertEqual(summary["total_fill_count"], 2)
        self.assertEqual(summary["days_with_fills"], 2)
        self.assertEqual(summary["gross_notional"], 1550.0)
        self.assertEqual(summary["buy_notional"], 1000.0)
        self.assertEqual(summary["sell_notional"], 550.0)
        self.assertEqual(summary["total_fees"], 1.5)
        self.assertAlmostEqual(summary["weighted_avg_slippage_bps"], 8.225806, places=6)
        self.assertAlmostEqual(summary["fee_bps_on_notional"], 9.677419, places=6)
        self.assertAlmostEqual(summary["avg_daily_turnover_ratio"], 0.007736, places=6)
        self.assertAlmostEqual(summary["max_daily_turnover_ratio"], 0.01, places=6)

    def test_summarize_cost_stress_summary_computes_stressed_performance(self):
        results = [
            {
                "status": "ok",
                "result": SimpleNamespace(
                    execution_records=[
                        {
                            "snapshot_date": "2026-03-25",
                            "ticker": "NVDA",
                            "side": "buy",
                            "quantity": 10.0,
                            "price": 100.0,
                            "notional": 1000.0,
                            "fees": 0.0,
                            "slippage_bps": 10,
                        }
                    ]
                ),
            }
        ]
        equity_curve = [
            {"snapshot_date": "2026-03-24", "nav": 100000.0, "market_value": 0.0},
            {"snapshot_date": "2026-03-25", "nav": 100500.0, "market_value": 1000.0},
        ]
        benchmark_curve = [
            {"snapshot_date": "2026-03-24", "close": 400.0},
            {"snapshot_date": "2026-03-25", "close": 401.0},
        ]

        summary = summarize_cost_stress_summary(
            results,
            equity_curve,
            benchmark_curve,
            extra_slippage_bps=10,
            extra_fee_per_trade=1.0,
        )

        self.assertTrue(summary["available"])
        self.assertEqual(summary["trade_count"], 1)
        self.assertEqual(summary["total_additional_stress_cost"], 2.0)
        self.assertEqual(summary["final_stressed_nav"], 100498.0)
        self.assertIn("performance", summary)
        self.assertLess(summary["performance"]["total_return"], 0.005)

    def test_run_paper_batch_filters_non_executable_tail_dates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            class _FakeHistoricalProvider:
                def __init__(self, *args, **kwargs):
                    pass

                def get_daily_bars(self, symbol, start_date, end_date):
                    frame = _price_loader(symbol, end_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    mask = (frame["date"] >= pd.Timestamp(start_date)) & (frame["date"] <= pd.Timestamp(end_date))
                    return frame.loc[mask].reset_index(drop=True)

                def get_latest_bar_on_or_before(self, symbol, as_of_date):
                    frame = self.get_daily_bars(symbol, "2026-03-24", as_of_date)
                    return frame.iloc[-1]

                def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                    frame = _price_loader(symbol, after_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    later = frame[frame["date"] > pd.Timestamp(after_date)]
                    if later.empty:
                        raise RuntimeError("no future bar")
                    return later.iloc[0]

                def get_bars_until(self, symbol, as_of_date, lookback_days):
                    return self.get_daily_bars(symbol, "2026-01-01", as_of_date)

            called_dates = []
            with patch("tradingagents.dataflows.HistoricalDataProvider", _FakeHistoricalProvider), patch(
                "cli.paper_ops.run_paper_once",
                side_effect=lambda **kwargs: called_dates.append(kwargs["trade_date"]) or {
                    "status": "ok",
                    "trade_date": kwargs["trade_date"],
                    "result": object(),
                    "signal_errors": {},
                    "signal_sources": {"NVDA": "fallback_rule"},
                    "signal_runtime": {
                        "signal_generation_duration_seconds": 1.0,
                        "primary_signal_count": 1,
                        "fallback_signal_count": 0,
                        "snapshot_cache_status_counts": {},
                    },
                    "runtime_error": None,
                    "output_dir": str(kwargs["output_dir"]),
                },
            ):
                run_paper_batch(
                    tickers=["NVDA"],
                    selected_analysts=["market"],
                    start_date="2026-03-24",
                    end_date="2026-03-26",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "paper_batch",
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

            self.assertEqual(called_dates, ["2026-03-24", "2026-03-25"])

    def test_run_paper_batch_reuses_shared_runtime_bundle(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            class _FakeHistoricalProvider:
                def __init__(self, *args, **kwargs):
                    pass

                def get_daily_bars(self, symbol, start_date, end_date):
                    frame = _price_loader(symbol, end_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    mask = (frame["date"] >= pd.Timestamp(start_date)) & (frame["date"] <= pd.Timestamp(end_date))
                    return frame.loc[mask].reset_index(drop=True)

                def get_latest_bar_on_or_before(self, symbol, as_of_date):
                    frame = self.get_daily_bars(symbol, "2026-03-24", as_of_date)
                    return frame.iloc[-1]

                def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                    frame = _price_loader(symbol, after_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    later = frame[frame["date"] > pd.Timestamp(after_date)]
                    return later.iloc[0]

                def get_bars_until(self, symbol, as_of_date, lookback_days):
                    return self.get_daily_bars(symbol, "2026-01-01", as_of_date)

            runtime_bundle_ids = []
            with patch("tradingagents.dataflows.HistoricalDataProvider", _FakeHistoricalProvider), patch(
                "cli.paper_ops.run_paper_once",
                side_effect=lambda **kwargs: runtime_bundle_ids.append(id(kwargs["_runtime_bundle"])) or {
                    "status": "ok",
                    "trade_date": kwargs["trade_date"],
                    "result": object(),
                    "signal_errors": {},
                    "signal_sources": {"NVDA": "fallback_rule"},
                    "signal_runtime": {
                        "signal_generation_duration_seconds": 1.0,
                        "primary_signal_count": 1,
                        "fallback_signal_count": 0,
                        "snapshot_cache_status_counts": {},
                    },
                    "runtime_error": None,
                    "output_dir": str(kwargs["output_dir"]),
                },
            ):
                run_paper_batch(
                    tickers=["NVDA"],
                    selected_analysts=["market"],
                    start_date="2026-03-24",
                    end_date="2026-03-25",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "paper_batch",
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

            self.assertEqual(len(runtime_bundle_ids), 2)
            self.assertEqual(len(set(runtime_bundle_ids)), 1)

    def test_run_paper_batch_prefetches_signal_batches_between_dates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            class _FakeHistoricalProvider:
                def __init__(self, *args, **kwargs):
                    pass

                def get_daily_bars(self, symbol, start_date, end_date):
                    frame = _price_loader(symbol, end_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    mask = (frame["date"] >= pd.Timestamp(start_date)) & (frame["date"] <= pd.Timestamp(end_date))
                    return frame.loc[mask].reset_index(drop=True)

                def get_latest_bar_on_or_before(self, symbol, as_of_date):
                    frame = self.get_daily_bars(symbol, "2026-03-24", as_of_date)
                    return frame.iloc[-1]

                def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                    frame = _price_loader(symbol, after_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    later = frame[frame["date"] > pd.Timestamp(after_date)]
                    return later.iloc[0]

                def get_bars_until(self, symbol, as_of_date, lookback_days):
                    return self.get_daily_bars(symbol, "2026-01-01", as_of_date)

            provider_calls = []
            prefetched_flags = []

            class _FakeBatchResult:
                def __init__(self, trade_date):
                    self.trade_date = trade_date
                    self.signals = []
                    self.errors = {}
                    self.signal_generation_duration_seconds = 0.1
                    self.primary_signal_count = 0
                    self.fallback_signal_count = 0
                    self.snapshot_cache_status_counts = {}
                    self.signal_metadata_by_ticker = {}
                    self.snapshot_prefetch_summary = {}

            class _FakeHybridProvider:
                def __init__(self, *args, **kwargs):
                    pass

                def signals_for_date(self, trade_date):
                    provider_calls.append(trade_date)
                    return _FakeBatchResult(trade_date)

            with patch("tradingagents.dataflows.HistoricalDataProvider", _FakeHistoricalProvider), patch(
                "tradingagents.signals.HybridWatchlistSignalProvider",
                _FakeHybridProvider,
            ), patch(
                "cli.paper_ops.run_paper_once",
                side_effect=lambda **kwargs: prefetched_flags.append(kwargs.get("_prefetched_signal_batch") is not None) or {
                    "status": "ok",
                    "trade_date": kwargs["trade_date"],
                    "result": object(),
                    "signal_errors": {},
                    "signal_sources": {},
                    "signal_runtime": {
                        "signal_generation_duration_seconds": 0.1,
                        "primary_signal_count": 0,
                        "fallback_signal_count": 0,
                        "snapshot_cache_status_counts": {},
                        "snapshot_prefetch_summary": {},
                    },
                    "runtime_error": None,
                    "output_dir": str(kwargs["output_dir"]),
                },
            ):
                result = run_paper_batch(
                    tickers=["NVDA"],
                    selected_analysts=["market"],
                    start_date="2026-03-24",
                    end_date="2026-03-25",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "paper_batch",
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

            self.assertEqual(provider_calls, ["2026-03-24", "2026-03-25"])
            self.assertEqual(prefetched_flags, [True, True])
            self.assertEqual(result["summary"]["signal_pipeline_summary"]["prefetched_dates"], 2)
            self.assertEqual(result["summary"]["signal_pipeline_summary"]["scheduled_dates"], 2)
            self.assertEqual(result["summary"]["signal_pipeline_summary"]["prefetch_workers"], 2)

    def test_run_paper_batch_uses_historical_graph_factory_for_historical_windows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            class _FakeHistoricalProvider:
                def __init__(self, *args, **kwargs):
                    pass

                def get_daily_bars(self, symbol, start_date, end_date):
                    frame = _price_loader(symbol, end_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    mask = (frame["date"] >= pd.Timestamp(start_date)) & (frame["date"] <= pd.Timestamp(end_date))
                    return frame.loc[mask].reset_index(drop=True)

                def get_latest_bar_on_or_before(self, symbol, as_of_date):
                    frame = self.get_daily_bars(symbol, "2026-03-24", as_of_date)
                    return frame.iloc[-1]

                def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                    frame = _price_loader(symbol, after_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    later = frame[frame["date"] > pd.Timestamp(after_date)]
                    return later.iloc[0]

                def get_bars_until(self, symbol, as_of_date, lookback_days):
                    return self.get_daily_bars(symbol, "2026-01-01", as_of_date)

            make_graph_factory_calls = []

            def _fake_make_graph_factory(**kwargs):
                make_graph_factory_calls.append(dict(kwargs))
                return lambda: None

            with patch("tradingagents.dataflows.HistoricalDataProvider", _FakeHistoricalProvider), patch(
                "cli.paper_ops.make_graph_factory",
                side_effect=_fake_make_graph_factory,
            ), patch(
                "cli.paper_ops.run_paper_once",
                side_effect=lambda **kwargs: {
                    "status": "ok",
                    "trade_date": kwargs["trade_date"],
                    "result": object(),
                    "signal_errors": {},
                    "signal_sources": {},
                    "signal_runtime": {
                        "signal_generation_duration_seconds": 0.1,
                        "primary_signal_count": 0,
                        "fallback_signal_count": 0,
                        "snapshot_cache_status_counts": {},
                        "snapshot_prefetch_summary": {},
                    },
                    "runtime_error": None,
                    "output_dir": str(kwargs["output_dir"]),
                },
            ):
                run_paper_batch(
                    tickers=["NVDA"],
                    selected_analysts=["market"],
                    start_date="2026-03-24",
                    end_date="2026-03-25",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "paper_batch",
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

            self.assertTrue(make_graph_factory_calls)
            self.assertTrue(all(call["historical_mode"] is True for call in make_graph_factory_calls))
            self.assertTrue(all(call["fast_mode"] == "minimal" for call in make_graph_factory_calls))

    def test_run_paper_batch_applies_historical_timeout_floor(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            class _FakeHistoricalProvider:
                def __init__(self, *args, **kwargs):
                    pass

                def get_daily_bars(self, symbol, start_date, end_date):
                    frame = _price_loader(symbol, end_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    mask = (frame["date"] >= pd.Timestamp(start_date)) & (frame["date"] <= pd.Timestamp(end_date))
                    return frame.loc[mask].reset_index(drop=True)

                def get_latest_bar_on_or_before(self, symbol, as_of_date):
                    frame = self.get_daily_bars(symbol, "2026-03-24", as_of_date)
                    return frame.iloc[-1]

                def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                    frame = _price_loader(symbol, after_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    later = frame[frame["date"] > pd.Timestamp(after_date)]
                    return later.iloc[0]

                def get_bars_until(self, symbol, as_of_date, lookback_days):
                    return self.get_daily_bars(symbol, "2026-01-01", as_of_date)

            provider_timeout_values = []

            class _FakeWatchlistProvider:
                def __init__(self, *args, **kwargs):
                    provider_timeout_values.append(kwargs.get("per_ticker_timeout_seconds"))

                def signals_for_date(self, trade_date):
                    return SimpleNamespace(
                        signals=[],
                        errors={},
                        signal_generation_duration_seconds=0.0,
                        primary_signal_count=0,
                        fallback_signal_count=0,
                        snapshot_cache_status_counts={},
                        signal_metadata_by_ticker={},
                        snapshot_prefetch_summary={},
                    )

            with patch("tradingagents.dataflows.HistoricalDataProvider", _FakeHistoricalProvider), patch(
                "tradingagents.signals.WatchlistGraphSignalProvider",
                _FakeWatchlistProvider,
            ), patch(
                "cli.paper_ops.run_paper_once",
                side_effect=lambda **kwargs: {
                    "status": "ok",
                    "trade_date": kwargs["trade_date"],
                    "result": object(),
                    "signal_errors": {},
                    "signal_sources": {},
                    "signal_runtime": {
                        "signal_generation_duration_seconds": 0.1,
                        "primary_signal_count": 0,
                        "fallback_signal_count": 0,
                        "snapshot_cache_status_counts": {},
                        "snapshot_prefetch_summary": {},
                    },
                    "runtime_error": None,
                    "output_dir": str(kwargs["output_dir"]),
                },
            ):
                run_paper_batch(
                    tickers=["NVDA"],
                    selected_analysts=["market"],
                    start_date="2026-03-24",
                    end_date="2026-03-25",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "paper_batch",
                    fast_mode=True,
                    per_ticker_timeout_seconds=5,
                )

            self.assertEqual(provider_timeout_values, [30])

    def test_run_paper_batch_accepts_concurrency_knobs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            class _FakeHistoricalProvider:
                def __init__(self, *args, **kwargs):
                    pass

                def get_daily_bars(self, symbol, start_date, end_date):
                    frame = _price_loader(symbol, end_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    mask = (frame["date"] >= pd.Timestamp(start_date)) & (frame["date"] <= pd.Timestamp(end_date))
                    return frame.loc[mask].reset_index(drop=True)

                def get_latest_bar_on_or_before(self, symbol, as_of_date):
                    frame = self.get_daily_bars(symbol, "2026-03-24", as_of_date)
                    return frame.iloc[-1]

                def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                    frame = _price_loader(symbol, after_date).copy()
                    frame["Date"] = pd.to_datetime(frame["Date"])
                    frame = frame.rename(
                        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
                    )
                    later = frame[frame["date"] > pd.Timestamp(after_date)]
                    return later.iloc[0]

                def get_bars_until(self, symbol, as_of_date, lookback_days):
                    return self.get_daily_bars(symbol, "2026-01-01", as_of_date)

            with patch("tradingagents.dataflows.HistoricalDataProvider", _FakeHistoricalProvider), patch(
                "cli.paper_ops.run_paper_once",
                side_effect=lambda **kwargs: {
                    "status": "ok",
                    "trade_date": kwargs["trade_date"],
                    "result": object(),
                    "signal_errors": {},
                    "signal_sources": {},
                    "signal_runtime": {
                        "signal_generation_duration_seconds": 0.1,
                        "primary_signal_count": 0,
                        "fallback_signal_count": 0,
                        "snapshot_cache_status_counts": {},
                        "snapshot_prefetch_summary": {},
                    },
                    "runtime_error": None,
                    "output_dir": str(kwargs["output_dir"]),
                },
            ):
                result = run_paper_batch(
                    tickers=["NVDA"],
                    selected_analysts=["market"],
                    start_date="2026-03-24",
                    end_date="2026-03-25",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "paper_batch",
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                    signal_max_concurrency=8,
                    pipeline_prefetch_workers=3,
                )

            self.assertEqual(result["summary"]["signal_pipeline_summary"]["signal_max_concurrency"], 8)
            self.assertEqual(result["summary"]["signal_pipeline_summary"]["prefetch_workers"], 3)

    def test_run_paper_batch_marks_empty_ranges_explicitly(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            class _FakeHistoricalProvider:
                def __init__(self, *args, **kwargs):
                    pass

                def get_daily_bars(self, symbol, start_date, end_date):
                    return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

                def get_latest_bar_on_or_before(self, symbol, as_of_date):
                    raise RuntimeError("no benchmark data")

                def get_next_bar_after(self, symbol, after_date, max_lookahead_days=10):
                    raise RuntimeError("no future bar")

                def get_bars_until(self, symbol, as_of_date, lookback_days):
                    return pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])

            with patch("tradingagents.dataflows.HistoricalDataProvider", _FakeHistoricalProvider):
                result = run_paper_batch(
                    tickers=["NVDA"],
                    selected_analysts=["market"],
                    start_date="2026-03-24",
                    end_date="2026-03-25",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "paper_batch",
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

            self.assertEqual(result["summary"]["status"], "empty")
            self.assertEqual(
                result["summary"]["warning"],
                "No executable trade dates were found in the requested range.",
            )

    def test_run_paper_batch_warns_when_primary_graph_is_fully_absent(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch(
                "cli.paper_ops._collect_batch_trade_dates",
                return_value=["2026-03-24", "2026-03-25"],
            ), patch(
                "cli.paper_ops.run_paper_once",
                side_effect=[
                    {
                        "trade_date": "2026-03-24",
                        "status": "ok",
                        "result": object(),
                        "signal_sources": {"NVDA": "fallback_rule"},
                        "snapshot_cache_status_counts": {},
                        "snapshot_prefetch_summary": {},
                        "signal_generation_duration_seconds": 1.0,
                        "cross_sectional_selection": {},
                        "adaptive_universe": {},
                        "adaptive_external_override": {},
                        "native_long_quality": {},
                        "runtime_contract": {"gateway_registry": {}, "lifecycle": {}},
                        "signal_runtime": {
                            "primary_signal_count": 0,
                            "fallback_signal_count": 1,
                            "execution_profiles_by_ticker": {},
                        },
                        "signal_diagnostics_artifact_paths": {"signal_diagnostics_json": "signals/2026-03-24.json"},
                        "allocation_diagnostics_artifact_paths": {"allocation_diagnostics_json": "alloc/2026-03-24.json"},
                        "learning_runtime": {},
                        "runtime_error": None,
                        "output_dir": str(Path(temp_dir) / "paper_batch"),
                    },
                    {
                        "trade_date": "2026-03-25",
                        "status": "ok",
                        "result": object(),
                        "signal_sources": {"NVDA": "fallback_rule"},
                        "snapshot_cache_status_counts": {},
                        "snapshot_prefetch_summary": {},
                        "signal_generation_duration_seconds": 1.0,
                        "cross_sectional_selection": {},
                        "adaptive_universe": {},
                        "adaptive_external_override": {},
                        "native_long_quality": {},
                        "runtime_contract": {"gateway_registry": {}, "lifecycle": {}},
                        "signal_runtime": {
                            "primary_signal_count": 0,
                            "fallback_signal_count": 1,
                            "execution_profiles_by_ticker": {},
                        },
                        "signal_diagnostics_artifact_paths": {"signal_diagnostics_json": "signals/2026-03-25.json"},
                        "allocation_diagnostics_artifact_paths": {"allocation_diagnostics_json": "alloc/2026-03-25.json"},
                        "learning_runtime": {},
                        "runtime_error": None,
                        "output_dir": str(Path(temp_dir) / "paper_batch"),
                    },
                ],
            ), patch(
                "cli.paper_ops._refresh_learning_state",
                side_effect=AssertionError("refresh should be skipped for invalid strategy comparison"),
            ):
                result = run_paper_batch(
                    tickers=["NVDA"],
                    selected_analysts=["market"],
                    start_date="2026-03-24",
                    end_date="2026-03-25",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "paper_batch",
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

            self.assertEqual(result["summary"]["total_primary_signal_count"], 0)
            self.assertEqual(result["summary"]["total_fallback_signal_count"], 2)
            self.assertFalse(result["summary"]["strategy_comparison_valid"])
            self.assertEqual(
                result["summary"]["comparison_blockers"],
                ["primary_graph_absent_fallback_only"],
            )
            self.assertEqual(
                result["summary"]["learning_runtime"]["refresh"]["reason"],
                "invalid_strategy_comparison",
            )
            self.assertIn("invalid strategy comparison", result["summary"]["warning"])

    def test_run_paper_batch_warns_when_fallback_dominates_signal_mix(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch(
                "cli.paper_ops._collect_batch_trade_dates",
                return_value=["2026-03-24", "2026-03-25"],
            ), patch(
                "cli.paper_ops.run_paper_once",
                side_effect=[
                    {
                        "trade_date": "2026-03-24",
                        "status": "ok",
                        "result": object(),
                        "signal_sources": {"NVDA": "fallback_rule", "MSFT": "fallback_rule", "AAPL": "portfolio_manager"},
                        "snapshot_cache_status_counts": {},
                        "snapshot_prefetch_summary": {},
                        "signal_generation_duration_seconds": 1.0,
                        "cross_sectional_selection": {},
                        "adaptive_universe": {},
                        "adaptive_external_override": {},
                        "native_long_quality": {},
                        "runtime_contract": {"gateway_registry": {}, "lifecycle": {}},
                        "signal_runtime": {
                            "primary_signal_count": 1,
                            "fallback_signal_count": 12,
                            "execution_profiles_by_ticker": {
                                "AAPL": {"mode": "minimal_staged"}
                            },
                        },
                        "signal_diagnostics_artifact_paths": {"signal_diagnostics_json": "signals/2026-03-24.json"},
                        "allocation_diagnostics_artifact_paths": {"allocation_diagnostics_json": "alloc/2026-03-24.json"},
                        "learning_runtime": {},
                        "runtime_error": None,
                        "output_dir": str(Path(temp_dir) / "paper_batch"),
                    },
                    {
                        "trade_date": "2026-03-25",
                        "status": "ok",
                        "result": object(),
                        "signal_sources": {"NVDA": "fallback_rule", "MSFT": "fallback_rule", "AAPL": "portfolio_manager"},
                        "snapshot_cache_status_counts": {},
                        "snapshot_prefetch_summary": {},
                        "signal_generation_duration_seconds": 1.0,
                        "cross_sectional_selection": {},
                        "adaptive_universe": {},
                        "adaptive_external_override": {},
                        "native_long_quality": {},
                        "runtime_contract": {"gateway_registry": {}, "lifecycle": {}},
                        "signal_runtime": {
                            "primary_signal_count": 1,
                            "fallback_signal_count": 12,
                            "execution_profiles_by_ticker": {
                                "AAPL": {"mode": "minimal_staged"}
                            },
                        },
                        "signal_diagnostics_artifact_paths": {"signal_diagnostics_json": "signals/2026-03-25.json"},
                        "allocation_diagnostics_artifact_paths": {"allocation_diagnostics_json": "alloc/2026-03-25.json"},
                        "learning_runtime": {},
                        "runtime_error": None,
                        "output_dir": str(Path(temp_dir) / "paper_batch"),
                    },
                ],
            ), patch(
                "cli.paper_ops._refresh_learning_state",
                side_effect=AssertionError("refresh should be skipped when fallback dominates"),
            ):
                result = run_paper_batch(
                    tickers=["NVDA"],
                    selected_analysts=["market"],
                    start_date="2026-03-24",
                    end_date="2026-03-25",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "paper_batch",
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

            self.assertFalse(result["summary"]["strategy_comparison_valid"])
            self.assertEqual(
                result["summary"]["comparison_blockers"],
                ["fallback_rule_dominates_signal_mix"],
            )
            self.assertEqual(
                result["summary"]["learning_runtime"]["refresh"]["reason"],
                "invalid_strategy_comparison",
            )
            self.assertIn("Fallback-rule signals dominate", result["summary"]["warning"])


if __name__ == "__main__":
    unittest.main()
