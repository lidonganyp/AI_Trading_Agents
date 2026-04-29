import unittest

from tradingagents.portfolio import (
    AccountState,
    AllocationConfig,
    AllocationMarketSnapshot,
    DeterministicAllocator,
    Fill,
)
from tradingagents.signals import EntryTiming, OrderSide, Signal, SignalRating
from tradingagents.signals import PortfolioTarget


class DeterministicAllocatorTests(unittest.TestCase):
    @staticmethod
    def _signal(
        ticker: str,
        rating: SignalRating,
        *,
        confidence: float,
        target_weight_hint: float | None = 0.15,
        expected_return: float | None = None,
    ) -> Signal:
        metadata = {"source": "portfolio_manager"}
        if expected_return is not None:
            metadata["learning_prediction"] = {
                "directional_success_probability": confidence,
                "expected_return": expected_return,
            }
        return Signal(
            ticker=ticker,
            rating=rating,
            confidence=confidence,
            target_weight_hint=target_weight_hint,
            metadata=metadata,
        )

    def test_generate_targets_caps_positions_and_filters_low_confidence(self):
        allocator = DeterministicAllocator(
            AllocationConfig(
                max_positions=2,
                max_position_weight=0.15,
                total_long_exposure=0.25,
                min_confidence=0.6,
            )
        )
        signals = [
            Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9, target_weight_hint=0.20),
            Signal(ticker="MSFT", rating=SignalRating.OVERWEIGHT, confidence=0.8),
            Signal(ticker="AAPL", rating=SignalRating.BUY, confidence=0.4),
        ]

        targets = allocator.generate_targets(signals)
        target_map = {target.ticker: target for target in targets}

        self.assertIn("NVDA", target_map)
        self.assertIn("MSFT", target_map)
        self.assertNotIn("AAPL", target_map)
        self.assertLessEqual(sum(target.target_weight for target in targets), 0.25 + 1e-9)
        self.assertLessEqual(target_map["NVDA"].target_weight, 0.15)

    def test_generate_targets_preserves_hold_and_exit_states(self):
        allocator = DeterministicAllocator()
        signals = [
            Signal(ticker="NVDA", rating=SignalRating.HOLD, confidence=0.7),
            Signal(ticker="TSLA", rating=SignalRating.SELL, confidence=0.8),
            Signal(ticker="META", rating=SignalRating.UNDERWEIGHT, confidence=0.7),
        ]

        targets = allocator.generate_targets(
            signals,
            current_weights={"NVDA": 0.12, "TSLA": 0.1, "META": 0.09},
        )
        target_map = {target.ticker: target.target_weight for target in targets}

        self.assertEqual(target_map["NVDA"], 0.12)
        self.assertEqual(target_map["TSLA"], 0.0)
        self.assertLessEqual(target_map["META"], 0.09)

    def test_generate_rebalance_intents_uses_current_portfolio_weights(self):
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="NVDA",
                side=OrderSide.BUY,
                quantity=10,
                price=100.0,
                timestamp="2026-03-27T09:30:00Z",
            )
        )
        account.mark_to_market({"NVDA": 100.0}, as_of="2026-03-27T16:00:00Z")

        allocator = DeterministicAllocator(
            AllocationConfig(
                max_position_weight=0.20,
                total_long_exposure=0.40,
                min_rebalance_weight_delta=0.01,
            )
        )
        signal = Signal(
            ticker="NVDA",
            rating=SignalRating.BUY,
            confidence=0.9,
            target_weight_hint=0.20,
            entry_timing=EntryTiming.NEXT_OPEN,
        )
        targets = allocator.generate_targets([signal], current_weights={"NVDA": 0.1})
        intents = allocator.generate_rebalance_intents(account, targets, prices={"NVDA": 100.0})

        self.assertEqual(len(intents), 1)
        self.assertEqual(intents[0].ticker, "NVDA")
        self.assertEqual(intents[0].side, OrderSide.BUY)
        self.assertGreater(intents[0].quantity_hint, 0)

    def test_generate_rebalance_intents_allows_smaller_probe_delta(self):
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="NOW",
                side=OrderSide.BUY,
                quantity=2,
                price=100.0,
                timestamp="2026-03-27T09:30:00Z",
            )
        )
        account.mark_to_market({"NOW": 100.0}, as_of="2026-03-27T16:00:00Z")

        allocator = DeterministicAllocator(
            AllocationConfig(
                min_rebalance_weight_delta=0.01,
                probe_min_rebalance_weight_delta=0.005,
            )
        )
        target = PortfolioTarget(
            ticker="NOW",
            target_weight=0.026,
            signal=Signal(
                ticker="NOW",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.6,
                metadata={"position_action_hint": "probe"},
            ),
            max_position_weight=0.15,
        )

        intents = allocator.generate_rebalance_intents(account, [target], prices={"NOW": 100.0})

        self.assertEqual(len(intents), 1)
        self.assertEqual(intents[0].ticker, "NOW")

    def test_generate_rebalance_intents_keeps_full_positions_on_default_threshold(self):
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="NOW",
                side=OrderSide.BUY,
                quantity=2,
                price=100.0,
                timestamp="2026-03-27T09:30:00Z",
            )
        )
        account.mark_to_market({"NOW": 100.0}, as_of="2026-03-27T16:00:00Z")

        allocator = DeterministicAllocator(
            AllocationConfig(
                min_rebalance_weight_delta=0.01,
                probe_min_rebalance_weight_delta=0.005,
            )
        )
        target = PortfolioTarget(
            ticker="NOW",
            target_weight=0.026,
            signal=Signal(
                ticker="NOW",
                rating=SignalRating.OVERWEIGHT,
                confidence=0.6,
                metadata={"position_action_hint": "full"},
            ),
            max_position_weight=0.15,
        )

        intents = allocator.generate_rebalance_intents(account, [target], prices={"NOW": 100.0})

        self.assertEqual(intents, [])

    def test_generate_targets_penalizes_highly_correlated_candidates(self):
        allocator = DeterministicAllocator(
            AllocationConfig(
                max_positions=2,
                max_position_weight=0.15,
                total_long_exposure=0.30,
                min_confidence=0.6,
            )
        )
        snapshot = AllocationMarketSnapshot(
            avg_dollar_volume_by_ticker={
                "NVDA": 80_000_000.0,
                "MSFT": 70_000_000.0,
                "XOM": 60_000_000.0,
            },
            volatility_by_ticker={"NVDA": 0.02, "MSFT": 0.018, "XOM": 0.017},
            correlation_matrix={
                "NVDA": {"NVDA": 1.0, "MSFT": 0.95, "XOM": 0.15},
                "MSFT": {"NVDA": 0.95, "MSFT": 1.0, "XOM": 0.10},
                "XOM": {"NVDA": 0.15, "MSFT": 0.10, "XOM": 1.0},
            },
        )
        signals = [
            self._signal("NVDA", SignalRating.BUY, confidence=0.90, expected_return=0.020),
            self._signal("MSFT", SignalRating.BUY, confidence=0.89, expected_return=0.019),
            self._signal("XOM", SignalRating.BUY, confidence=0.85, expected_return=0.018),
        ]

        targets = allocator.generate_targets(signals, market_snapshot=snapshot)
        tickers = {target.ticker for target in targets}

        self.assertIn("NVDA", tickers)
        self.assertIn("XOM", tickers)
        self.assertNotIn("MSFT", tickers)

    def test_generate_targets_can_add_inverse_etf_hedge(self):
        allocator = DeterministicAllocator(
            AllocationConfig(
                enable_inverse_etf_hedge=True,
                max_positions=3,
                total_long_exposure=0.30,
                max_inverse_hedge_weight=0.12,
            )
        )
        snapshot = AllocationMarketSnapshot(
            avg_dollar_volume_by_ticker={"SH": 30_000_000.0},
            volatility_by_ticker={"SH": 0.015},
        )
        signals = [
            self._signal("AAPL", SignalRating.UNDERWEIGHT, confidence=0.82, target_weight_hint=0.0),
            self._signal("MSFT", SignalRating.UNDERWEIGHT, confidence=0.78, target_weight_hint=0.0),
            Signal(ticker="NVDA", rating=SignalRating.HOLD, confidence=0.6),
        ]

        targets = allocator.generate_targets(signals, market_snapshot=snapshot)
        target_map = {target.ticker: target for target in targets}

        self.assertIn("SH", target_map)
        self.assertGreater(target_map["SH"].target_weight, 0.0)
        self.assertEqual(target_map["SH"].signal.metadata["source"], "inverse_etf_hedge")

    def test_generate_targets_uses_adaptive_external_override_for_buyish_signal(self):
        allocator = DeterministicAllocator(
            AllocationConfig(
                max_positions=2,
                max_position_weight=0.15,
                total_long_exposure=0.20,
                min_confidence=0.55,
            )
        )
        signal = Signal(
            ticker="INTU",
            rating=SignalRating.OVERWEIGHT,
            confidence=0.6,
            target_weight_hint=0.05,
            metadata={
                "source": "portfolio_manager",
                "learning_context": {
                    "long_case": {
                        "directional_success_probability": 0.19,
                        "expected_return": -0.01,
                    }
                },
                "adaptive_external_override": {
                    "applied": True,
                    "directional_success_probability": 0.61,
                    "expected_return": 0.012,
                    "target_weight_hint": 0.05,
                },
            },
        )

        targets = allocator.generate_targets([signal])
        target_map = {target.ticker: target for target in targets}

        self.assertIn("INTU", target_map)
        self.assertGreater(target_map["INTU"].target_weight, 0.0)

    def test_generate_targets_uses_adaptive_candidate_context_for_buyish_signal(self):
        allocator = DeterministicAllocator(
            AllocationConfig(
                max_positions=2,
                max_position_weight=0.15,
                total_long_exposure=0.20,
                min_confidence=0.55,
            )
        )
        signal = Signal(
            ticker="NOW",
            rating=SignalRating.OVERWEIGHT,
            confidence=0.68,
            target_weight_hint=0.04,
            metadata={
                "source": "portfolio_manager",
                "learning_context": {
                    "long_case": {
                        "directional_success_probability": 0.19,
                        "expected_return": -0.01,
                    }
                },
                "adaptive_candidate_context": {
                    "used": True,
                    "selected_external": True,
                    "selection_score": 0.28,
                    "score": 0.27,
                    "long_directional_probability": 0.63,
                    "long_expected_return": 0.014,
                    "short_directional_probability": 0.31,
                    "short_expected_return": -0.003,
                },
            },
        )

        targets = allocator.generate_targets([signal])
        target_map = {target.ticker: target for target in targets}

        self.assertIn("NOW", target_map)
        self.assertGreater(target_map["NOW"].target_weight, 0.0)

    def test_generate_targets_scales_down_weak_hold_for_existing_position(self):
        allocator = DeterministicAllocator(
            AllocationConfig(
                min_confidence=0.55,
            )
        )
        signal = Signal(
            ticker="NOW",
            rating=SignalRating.HOLD,
            confidence=0.45,
            metadata={
                "source": "portfolio_manager",
                "learning_prediction": {
                    "directional_success_probability": 0.31,
                    "expected_return": -0.002,
                },
                "adaptive_universe": {
                    "selected_external": False,
                },
            },
        )

        targets = allocator.generate_targets([signal], current_weights={"NOW": 0.05})
        target_map = {target.ticker: target for target in targets}

        self.assertIn("NOW", target_map)
        self.assertLess(target_map["NOW"].target_weight, 0.05)
        self.assertGreater(target_map["NOW"].target_weight, 0.0)

    def test_generate_targets_exits_negative_hold_for_existing_position(self):
        allocator = DeterministicAllocator(
            AllocationConfig(
                min_confidence=0.55,
            )
        )
        signal = Signal(
            ticker="NOW",
            rating=SignalRating.HOLD,
            confidence=0.41,
            metadata={
                "source": "portfolio_manager",
                "learning_prediction": {
                    "directional_success_probability": 0.27,
                    "expected_return": -0.02,
                },
                "adaptive_universe": {
                    "selected_external": False,
                },
            },
        )

        targets = allocator.generate_targets([signal], current_weights={"NOW": 0.05})
        target_map = {target.ticker: target for target in targets}

        self.assertIn("NOW", target_map)
        self.assertEqual(target_map["NOW"].target_weight, 0.0)

    def test_generate_targets_can_open_hold_pilot_position(self):
        allocator = DeterministicAllocator(
            AllocationConfig(
                enable_hold_pilot_positions=True,
                min_confidence=0.6,
                hold_pilot_target_weight=0.04,
                hold_pilot_probability_threshold=0.15,
                hold_pilot_expected_return_threshold=0.005,
            )
        )
        signal = Signal(
            ticker="NOW",
            rating=SignalRating.HOLD,
            confidence=0.5,
            entry_timing=EntryTiming.NO_ACTION,
            metadata={
                "source": "portfolio_manager",
                "learning_context": {
                    "preferred_direction": "flat",
                    "long_case": {
                        "directional_success_probability": 0.32,
                        "expected_return": 0.021,
                    },
                },
            },
        )

        targets = allocator.generate_targets([signal])
        target_map = {target.ticker: target for target in targets}

        self.assertIn("NOW", target_map)
        self.assertGreater(target_map["NOW"].target_weight, 0.0)
        self.assertEqual(target_map["NOW"].signal.rating, SignalRating.OVERWEIGHT)
        self.assertEqual(target_map["NOW"].signal.entry_timing, EntryTiming.NEXT_OPEN)
        self.assertTrue(target_map["NOW"].signal.metadata["allocator_hold_pilot"]["applied"])

    def test_generate_targets_does_not_open_hold_pilot_for_short_bias(self):
        allocator = DeterministicAllocator(
            AllocationConfig(
                enable_hold_pilot_positions=True,
                min_confidence=0.6,
                hold_pilot_target_weight=0.04,
            )
        )
        signal = Signal(
            ticker="AMD",
            rating=SignalRating.HOLD,
            confidence=0.52,
            entry_timing=EntryTiming.NO_ACTION,
            metadata={
                "source": "portfolio_manager",
                "learning_context": {
                    "preferred_direction": "short",
                    "long_case": {
                        "directional_success_probability": 0.3,
                        "expected_return": 0.03,
                    },
                },
            },
        )

        targets = allocator.generate_targets([signal])
        target_map = {target.ticker: target for target in targets}

        self.assertIn("AMD", target_map)
        self.assertEqual(target_map["AMD"].target_weight, 0.0)

    def test_generate_targets_can_relax_confidence_for_buyish_positive_edge_signal(self):
        allocator = DeterministicAllocator(
            AllocationConfig(
                min_confidence=0.6,
                buyish_confidence_relief_threshold=0.12,
                buyish_confidence_relief_weight_cap=0.04,
                buyish_confidence_relief_probability_threshold=0.25,
                buyish_confidence_relief_expected_return_threshold=0.005,
                buyish_confidence_relief_min_net_edge=0.002,
            )
        )
        signal = Signal(
            ticker="AMD",
            rating=SignalRating.OVERWEIGHT,
            confidence=0.53,
            target_weight_hint=0.08,
            metadata={
                "source": "portfolio_manager",
                "learning_context": {
                    "preferred_direction": "flat",
                    "long_case": {
                        "directional_success_probability": 0.32,
                        "expected_return": 0.018,
                    },
                },
                "learning_prediction": {
                    "directional_success_probability": 0.32,
                    "expected_return": 0.018,
                },
            },
        )

        targets = allocator.generate_targets([signal])
        target_map = {target.ticker: target for target in targets}

        self.assertIn("AMD", target_map)
        self.assertGreater(target_map["AMD"].target_weight, 0.0)
        self.assertLessEqual(target_map["AMD"].target_weight, 0.04)
        self.assertTrue(
            target_map["AMD"].signal.metadata["allocator_confidence_relief"]["applied"]
        )
        self.assertEqual(target_map["AMD"].signal.metadata["position_action_hint"], "probe")

    def test_generate_targets_can_raise_flat_context_probe_weight_floor(self):
        allocator = DeterministicAllocator(
            AllocationConfig(
                min_confidence=0.58,
                total_long_exposure=0.8,
                max_position_weight=0.18,
                flat_context_probe_target_weight_floor=0.03,
                strong_flat_context_probe_target_weight_floor=0.03,
                buyish_confidence_relief_weight_cap=0.04,
                buyish_confidence_relief_probability_threshold=0.18,
                buyish_confidence_relief_expected_return_threshold=0.01,
                buyish_confidence_relief_min_net_edge=0.002,
            )
        )
        signal = Signal(
            ticker="AMD",
            rating=SignalRating.OVERWEIGHT,
            confidence=0.6,
            target_weight_hint=0.0167,
            metadata={
                "source": "portfolio_manager",
                "flat_context_probe": {
                    "used": True,
                    "quality_tier": "strong",
                },
                "learning_prediction": {
                    "directional_success_probability": 0.21,
                    "expected_return": 0.03,
                },
            },
        )

        targets = allocator.generate_targets([signal])
        target_map = {target.ticker: target for target in targets}

        self.assertIn("AMD", target_map)
        self.assertGreaterEqual(target_map["AMD"].target_weight, 0.03)
        self.assertTrue(
            target_map["AMD"].signal.metadata["allocator_flat_context_probe_weight_floor"]["applied"]
        )

    def test_generate_targets_keeps_standard_flat_context_probe_at_base_floor(self):
        allocator = DeterministicAllocator(
            AllocationConfig(
                min_confidence=0.58,
                total_long_exposure=0.8,
                max_position_weight=0.18,
                flat_context_probe_target_weight_floor=0.02,
                strong_flat_context_probe_target_weight_floor=0.03,
                buyish_confidence_relief_weight_cap=0.04,
                buyish_confidence_relief_probability_threshold=0.18,
                buyish_confidence_relief_expected_return_threshold=0.01,
                buyish_confidence_relief_min_net_edge=0.002,
            )
        )
        signal = Signal(
            ticker="MSFT",
            rating=SignalRating.OVERWEIGHT,
            confidence=0.6,
            target_weight_hint=0.0165,
            metadata={
                "source": "portfolio_manager",
                "flat_context_probe": {
                    "used": True,
                    "quality_tier": "standard",
                },
                "learning_prediction": {
                    "directional_success_probability": 0.21,
                    "expected_return": 0.03,
                },
            },
        )

        targets = allocator.generate_targets([signal])
        target_map = {target.ticker: target for target in targets}

        self.assertIn("MSFT", target_map)
        self.assertGreaterEqual(target_map["MSFT"].target_weight, 0.02)
        self.assertLess(target_map["MSFT"].target_weight, 0.03)
        self.assertEqual(
            target_map["MSFT"].signal.metadata["allocator_flat_context_probe_weight_floor"]["quality_tier"],
            "standard",
        )

    def test_generate_targets_can_upgrade_high_quality_hold_into_main_book_entry(self):
        allocator = DeterministicAllocator(
            AllocationConfig(
                min_confidence=0.58,
                total_long_exposure=0.8,
                max_position_weight=0.18,
                enable_selective_hold_upgrade=True,
                selective_hold_upgrade_target_weight=0.03,
            )
        )
        signal = Signal(
            ticker="AMD",
            rating=SignalRating.HOLD,
            confidence=0.5,
            entry_timing=EntryTiming.NO_ACTION,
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
                    },
                },
            },
        )

        targets = allocator.generate_targets([signal])
        target_map = {target.ticker: target for target in targets}

        self.assertIn("AMD", target_map)
        self.assertGreaterEqual(target_map["AMD"].target_weight, 0.03)
        self.assertEqual(target_map["AMD"].signal.rating, SignalRating.OVERWEIGHT)
        self.assertEqual(target_map["AMD"].signal.entry_timing, EntryTiming.NEXT_OPEN)
        self.assertTrue(
            target_map["AMD"].signal.metadata["allocator_selective_hold_upgrade"]["applied"]
        )
        self.assertEqual(
            target_map["AMD"].signal.metadata["position_action_hint"],
            "full",
        )

    def test_generate_targets_can_open_single_name_short_probe(self):
        allocator = DeterministicAllocator(
            AllocationConfig(
                enable_single_name_short_probe=True,
                total_short_exposure=0.06,
                max_short_positions=2,
                max_short_probe_weight=0.03,
                short_probe_probability_threshold=0.65,
                short_probe_expected_return_threshold=0.015,
                short_probe_confidence_floor=0.55,
                short_probe_min_net_edge=0.003,
            )
        )
        signal = Signal(
            ticker="NVDA",
            rating=SignalRating.UNDERWEIGHT,
            confidence=0.7,
            metadata={
                "source": "portfolio_manager",
                "learning_context": {
                    "preferred_direction": "short",
                    "short_case": {
                        "directional_success_probability": 0.78,
                        "expected_return": 0.028,
                    },
                },
            },
        )

        targets = allocator.generate_targets([signal])
        target_map = {target.ticker: target for target in targets}

        self.assertIn("NVDA", target_map)
        self.assertLess(target_map["NVDA"].target_weight, 0.0)
        self.assertGreaterEqual(target_map["NVDA"].target_weight, -0.03)
        self.assertTrue(target_map["NVDA"].signal.metadata["short_probe"]["applied"])
        self.assertEqual(target_map["NVDA"].signal.metadata["position_action_hint"], "probe")

    def test_single_name_short_probe_offsets_inverse_hedge_weight(self):
        allocator = DeterministicAllocator(
            AllocationConfig(
                enable_single_name_short_probe=True,
                total_short_exposure=0.06,
                max_short_positions=2,
                max_short_probe_weight=0.03,
                short_probe_probability_threshold=0.65,
                short_probe_expected_return_threshold=0.015,
                short_probe_confidence_floor=0.55,
                short_probe_min_net_edge=0.003,
                enable_inverse_etf_hedge=True,
                max_inverse_hedge_weight=0.06,
            )
        )
        snapshot = AllocationMarketSnapshot(
            avg_dollar_volume_by_ticker={"SH": 30_000_000.0},
            volatility_by_ticker={"SH": 0.015},
        )
        signals = [
            Signal(
                ticker="AAPL",
                rating=SignalRating.UNDERWEIGHT,
                confidence=0.8,
                metadata={
                    "source": "portfolio_manager",
                    "learning_context": {
                        "preferred_direction": "short",
                        "short_case": {
                            "directional_success_probability": 0.8,
                            "expected_return": 0.03,
                        },
                    },
                },
            ),
            Signal(
                ticker="MSFT",
                rating=SignalRating.UNDERWEIGHT,
                confidence=0.78,
                metadata={
                    "source": "portfolio_manager",
                    "learning_context": {
                        "preferred_direction": "short",
                        "short_case": {
                            "directional_success_probability": 0.79,
                            "expected_return": 0.028,
                        },
                    },
                },
            ),
        ]

        targets = allocator.generate_targets(signals, market_snapshot=snapshot)
        target_map = {target.ticker: target for target in targets}

        self.assertIn("AAPL", target_map)
        self.assertIn("MSFT", target_map)
        self.assertIn("SH", target_map)
        self.assertLess(target_map["SH"].target_weight, 0.005)
        self.assertTrue(
            target_map["SH"].signal.metadata["hedge_offset_by_single_name_shorts"]["applied"]
        )


if __name__ == "__main__":
    unittest.main()
