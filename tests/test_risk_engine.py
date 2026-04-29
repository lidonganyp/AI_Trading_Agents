import unittest

from tradingagents.portfolio import AccountState, Fill
from tradingagents.risk import DeterministicRiskEngine, RiskConfig
from tradingagents.signals import EntryTiming, OrderSide, PortfolioTarget, Signal, SignalRating


class DeterministicRiskEngineTests(unittest.TestCase):
    def test_apply_target_controls_caps_single_position_and_sector_weight(self):
        engine = DeterministicRiskEngine(
            RiskConfig(
                max_position_weight=0.15,
                max_sector_weight=0.20,
                volatility_target=0.03,
            )
        )
        targets = [
            PortfolioTarget(
                ticker="NVDA",
                target_weight=0.25,
                signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
            ),
            PortfolioTarget(
                ticker="MSFT",
                target_weight=0.15,
                signal=Signal(ticker="MSFT", rating=SignalRating.BUY, confidence=0.8),
            ),
        ]

        adjusted, _beta_runtime = engine.apply_target_controls(
            targets,
            sector_map={"NVDA": "TECH", "MSFT": "TECH"},
            realized_volatility={"NVDA": 0.06, "MSFT": 0.02},
            beta_by_ticker={},
        )
        target_map = {target.ticker: target.target_weight for target in adjusted}

        self.assertLessEqual(target_map["NVDA"], 0.15)
        self.assertLessEqual(sum(target_map.values()), 0.20 + 1e-9)

    def test_apply_target_controls_without_sector_map_does_not_group_all_unknown_names(self):
        engine = DeterministicRiskEngine(
            RiskConfig(
                max_position_weight=0.15,
                max_sector_weight=0.20,
                volatility_target=0.03,
            )
        )
        targets = [
            PortfolioTarget(
                ticker="NVDA",
                target_weight=0.15,
                signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
            ),
            PortfolioTarget(
                ticker="MSFT",
                target_weight=0.15,
                signal=Signal(ticker="MSFT", rating=SignalRating.BUY, confidence=0.8),
            ),
        ]

        adjusted, _beta_runtime = engine.apply_target_controls(
            targets,
            sector_map={},
            realized_volatility={},
            beta_by_ticker={},
        )

        self.assertAlmostEqual(sum(target.target_weight for target in adjusted), 0.30, places=6)

    def test_apply_target_controls_caps_net_portfolio_beta(self):
        engine = DeterministicRiskEngine(
            RiskConfig(
                max_position_weight=0.15,
                max_portfolio_beta=0.18,
            )
        )
        targets = [
            PortfolioTarget(
                ticker="NVDA",
                target_weight=0.15,
                signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
            ),
            PortfolioTarget(
                ticker="MSFT",
                target_weight=0.15,
                signal=Signal(ticker="MSFT", rating=SignalRating.BUY, confidence=0.8),
            ),
            PortfolioTarget(
                ticker="SH",
                target_weight=0.05,
                signal=Signal(
                    ticker="SH",
                    rating=SignalRating.BUY,
                    confidence=0.7,
                    metadata={"source": "inverse_etf_hedge"},
                ),
            ),
        ]

        adjusted, beta_runtime = engine.apply_target_controls(
            targets,
            sector_map={"SH": "HEDGE"},
            realized_volatility={},
            beta_by_ticker={"NVDA": 1.2, "MSFT": 1.1, "SH": -1.0},
        )

        self.assertTrue(beta_runtime["beta_cap_triggered"])
        self.assertLessEqual(beta_runtime["net_beta_after_cap"], 0.18 + 1e-9)
        self.assertLess(
            next(target.target_weight for target in adjusted if target.ticker == "NVDA"),
            0.15,
        )

    def test_evaluate_portfolio_exits_triggers_stop_loss(self):
        engine = DeterministicRiskEngine(RiskConfig(stop_loss_pct=0.08, max_holding_days=20))
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="NVDA",
                side=OrderSide.BUY,
                quantity=10,
                price=100.0,
                timestamp="2026-03-01T09:30:00Z",
            )
        )
        account.mark_to_market({"NVDA": 90.0})

        exits, breaker = engine.evaluate_portfolio_exits(
            account,
            prices={"NVDA": 90.0},
            nav_history=[],
        )

        self.assertFalse(breaker)
        self.assertEqual(len(exits), 1)
        self.assertEqual(exits[0].ticker, "NVDA")
        self.assertEqual(exits[0].side.value, "SELL")

    def test_evaluate_portfolio_exits_triggers_time_stop(self):
        engine = DeterministicRiskEngine(RiskConfig(stop_loss_pct=0.08, max_holding_days=5))
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="AAPL",
                side=OrderSide.BUY,
                quantity=5,
                price=100.0,
                timestamp="2026-03-01T09:30:00Z",
            )
        )
        account.positions["AAPL"].holding_days = 5

        exits, breaker = engine.evaluate_portfolio_exits(
            account,
            prices={"AAPL": 101.0},
            nav_history=[],
        )

        self.assertFalse(breaker)
        self.assertEqual(len(exits), 1)
        self.assertIn("time_stop", exits[0].signal.metadata["risk_reason"])

    def test_drawdown_circuit_breaker_generates_global_exits(self):
        engine = DeterministicRiskEngine(RiskConfig(drawdown_limit=0.10))
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="MSFT",
                side=OrderSide.BUY,
                quantity=5,
                price=100.0,
                timestamp="2026-03-01T09:30:00Z",
            )
        )

        exits, breaker = engine.evaluate_portfolio_exits(
            account,
            prices={"MSFT": 99.0},
            nav_history=[100000, 98000, 90000],
        )

        self.assertTrue(breaker)
        self.assertEqual(len(exits), 1)
        self.assertIn("drawdown_circuit_breaker", exits[0].signal.metadata["risk_reason"])

    def test_evaluate_portfolio_exits_triggers_take_profit_on_signal_fade(self):
        engine = DeterministicRiskEngine(RiskConfig())
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="NOW",
                side=OrderSide.BUY,
                quantity=5,
                price=100.0,
                timestamp="2026-03-01T09:30:00Z",
                metadata={"adaptive_external_entry": True},
            )
        )
        signal = Signal(
            ticker="NOW",
            rating=SignalRating.HOLD,
            confidence=0.46,
            entry_timing=EntryTiming.NO_ACTION,
            take_profit_pct=0.08,
            metadata={"source": "portfolio_manager"},
        )

        exits, breaker = engine.evaluate_portfolio_exits(
            account,
            prices={"NOW": 109.0},
            nav_history=[],
            target_signals={"NOW": signal},
        )

        self.assertFalse(breaker)
        self.assertEqual(len(exits), 1)
        self.assertIn("take_profit_on_signal_fade", exits[0].signal.metadata["risk_reason"])

    def test_evaluate_portfolio_exits_triggers_adaptive_thesis_expiry(self):
        engine = DeterministicRiskEngine(
            RiskConfig(signal_expiry_confidence=0.48, signal_time_decay_days=5)
        )
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="NOW",
                side=OrderSide.BUY,
                quantity=5,
                price=100.0,
                timestamp="2026-03-01T09:30:00Z",
                metadata={"adaptive_external_entry": True},
            )
        )
        account.positions["NOW"].holding_days = 1
        signal = Signal(
            ticker="NOW",
            rating=SignalRating.HOLD,
            confidence=0.45,
            entry_timing=EntryTiming.NO_ACTION,
            metadata={
                "source": "portfolio_manager",
                "adaptive_universe": {"selected_external": False},
                "adaptive_candidate_context": {"selected_external": False},
            },
        )

        exits, breaker = engine.evaluate_portfolio_exits(
            account,
            prices={"NOW": 98.0},
            nav_history=[],
            target_signals={"NOW": signal},
        )

        self.assertFalse(breaker)
        self.assertEqual(len(exits), 1)
        self.assertIn("adaptive_thesis_expired", exits[0].signal.metadata["risk_reason"])

    def test_evaluate_portfolio_exits_does_not_apply_adaptive_thesis_expiry_to_hedge(self):
        engine = DeterministicRiskEngine(
            RiskConfig(signal_expiry_confidence=0.48, signal_time_decay_days=5)
        )
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="SH",
                side=OrderSide.BUY,
                quantity=5,
                price=100.0,
                timestamp="2026-03-01T09:30:00Z",
                metadata={"is_hedge_position": True},
            )
        )
        account.positions["SH"].holding_days = 3
        signal = Signal(
            ticker="SH",
            rating=SignalRating.HOLD,
            confidence=0.40,
            entry_timing=EntryTiming.NO_ACTION,
            metadata={"source": "inverse_etf_hedge"},
        )

        exits, breaker = engine.evaluate_portfolio_exits(
            account,
            prices={"SH": 99.0},
            nav_history=[],
            target_signals={"SH": signal},
        )

        self.assertFalse(breaker)
        self.assertEqual(exits, [])

    def test_evaluate_portfolio_exits_triggers_signal_time_decay_after_horizon(self):
        engine = DeterministicRiskEngine(
            RiskConfig(signal_expiry_confidence=0.48, signal_time_decay_days=5)
        )
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="NOW",
                side=OrderSide.BUY,
                quantity=5,
                price=100.0,
                timestamp="2026-03-01T09:30:00Z",
                metadata={"adaptive_external_entry": True},
            )
        )
        account.positions["NOW"].holding_days = 5
        signal = Signal(
            ticker="NOW",
            rating=SignalRating.HOLD,
            confidence=0.45,
            entry_timing=EntryTiming.NO_ACTION,
            holding_horizon_days=5,
            metadata={"source": "portfolio_manager"},
        )

        exits, breaker = engine.evaluate_portfolio_exits(
            account,
            prices={"NOW": 99.0},
            nav_history=[],
            target_signals={"NOW": signal},
        )

        self.assertFalse(breaker)
        self.assertEqual(len(exits), 1)
        self.assertIn("signal_time_decay", exits[0].signal.metadata["risk_reason"])
        self.assertNotIn("adaptive_thesis_expired", exits[0].signal.metadata["risk_reason"])

    def test_evaluate_portfolio_exits_triggers_cross_sectional_time_stop(self):
        engine = DeterministicRiskEngine(RiskConfig())
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="AMD",
                side=OrderSide.BUY,
                quantity=5,
                price=100.0,
                timestamp="2026-03-01T09:30:00Z",
                metadata={
                    "cross_sectional_entry": True,
                    "cross_sectional_position_action_hint": "full",
                    "cross_sectional_holding_horizon_days": 5,
                    "cross_sectional_stop_loss_pct": 0.03,
                    "cross_sectional_take_profit_pct": 0.08,
                },
            )
        )
        account.positions["AMD"].holding_days = 5

        exits, breaker = engine.evaluate_portfolio_exits(
            account,
            prices={"AMD": 101.0},
            nav_history=[],
        )

        self.assertFalse(breaker)
        self.assertEqual(len(exits), 1)
        self.assertIn("cross_sectional_time_stop", exits[0].signal.metadata["risk_reason"])

    def test_evaluate_portfolio_exits_triggers_cross_sectional_signal_fade(self):
        engine = DeterministicRiskEngine(
            RiskConfig(signal_expiry_confidence=0.48, signal_time_decay_days=5)
        )
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="AVGO",
                side=OrderSide.BUY,
                quantity=5,
                price=100.0,
                timestamp="2026-03-01T09:30:00Z",
                metadata={
                    "cross_sectional_entry": True,
                    "cross_sectional_position_action_hint": "probe",
                    "cross_sectional_holding_horizon_days": 3,
                    "cross_sectional_stop_loss_pct": 0.025,
                    "cross_sectional_take_profit_pct": 0.06,
                },
            )
        )
        account.positions["AVGO"].holding_days = 1
        signal = Signal(
            ticker="AVGO",
            rating=SignalRating.HOLD,
            confidence=0.45,
            entry_timing=EntryTiming.NO_ACTION,
            metadata={"source": "portfolio_manager"},
        )

        exits, breaker = engine.evaluate_portfolio_exits(
            account,
            prices={"AVGO": 101.0},
            nav_history=[],
            target_signals={"AVGO": signal},
        )

        self.assertFalse(breaker)
        self.assertEqual(len(exits), 1)
        self.assertIn("cross_sectional_signal_fade", exits[0].signal.metadata["risk_reason"])

    def test_evaluate_portfolio_exits_triggers_cross_sectional_take_profit(self):
        engine = DeterministicRiskEngine(RiskConfig())
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="MSFT",
                side=OrderSide.BUY,
                quantity=5,
                price=100.0,
                timestamp="2026-03-01T09:30:00Z",
                metadata={
                    "cross_sectional_entry": True,
                    "cross_sectional_position_action_hint": "probe",
                    "cross_sectional_holding_horizon_days": 3,
                    "cross_sectional_stop_loss_pct": 0.025,
                    "cross_sectional_take_profit_pct": 0.06,
                },
            )
        )

        exits, breaker = engine.evaluate_portfolio_exits(
            account,
            prices={"MSFT": 106.5},
            nav_history=[],
        )

        self.assertFalse(breaker)
        self.assertEqual(len(exits), 1)
        self.assertIn("cross_sectional_take_profit", exits[0].signal.metadata["risk_reason"])

    def test_evaluate_portfolio_exits_triggers_generic_probe_time_stop(self):
        engine = DeterministicRiskEngine(RiskConfig())
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="NOW",
                side=OrderSide.BUY,
                quantity=5,
                price=100.0,
                timestamp="2026-03-01T09:30:00Z",
                metadata={
                    "probe_entry": True,
                    "position_action_hint": "probe",
                    "signal_holding_horizon_days": 5,
                    "signal_stop_loss_pct": 0.025,
                    "signal_take_profit_pct": 0.06,
                },
            )
        )
        account.positions["NOW"].holding_days = 5

        exits, breaker = engine.evaluate_portfolio_exits(
            account,
            prices={"NOW": 101.0},
            nav_history=[],
        )

        self.assertFalse(breaker)
        self.assertEqual(len(exits), 1)
        self.assertIn("probe_time_stop", exits[0].signal.metadata["risk_reason"])

    def test_evaluate_portfolio_exits_triggers_generic_probe_take_profit(self):
        engine = DeterministicRiskEngine(RiskConfig())
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="AMD",
                side=OrderSide.BUY,
                quantity=5,
                price=100.0,
                timestamp="2026-03-01T09:30:00Z",
                metadata={
                    "probe_entry": True,
                    "position_action_hint": "probe",
                    "signal_holding_horizon_days": 5,
                    "signal_stop_loss_pct": 0.025,
                    "signal_take_profit_pct": 0.06,
                },
            )
        )

        exits, breaker = engine.evaluate_portfolio_exits(
            account,
            prices={"AMD": 106.5},
            nav_history=[],
        )

        self.assertFalse(breaker)
        self.assertEqual(len(exits), 1)
        self.assertIn("probe_take_profit", exits[0].signal.metadata["risk_reason"])

    def test_evaluate_combines_adjusted_targets_and_forced_exits(self):
        engine = DeterministicRiskEngine()
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="META",
                side=OrderSide.BUY,
                quantity=5,
                price=100.0,
                timestamp="2026-03-01T09:30:00Z",
            )
        )
        account.positions["META"].holding_days = 25

        evaluation = engine.evaluate(
            account,
            targets=[
                PortfolioTarget(
                    ticker="NVDA",
                    target_weight=0.18,
                    signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
                )
            ],
            prices={"META": 105.0, "NVDA": 120.0},
            sector_map={"NVDA": "TECH"},
            realized_volatility={"NVDA": 0.04},
            beta_by_ticker={"NVDA": 1.1},
            nav_history=[100000, 99000, 98000],
        )

        self.assertEqual(len(evaluation.adjusted_targets), 1)
        self.assertLessEqual(evaluation.adjusted_targets[0].target_weight, 0.15)
        self.assertEqual(len(evaluation.forced_exit_intents), 1)


if __name__ == "__main__":
    unittest.main()
