import unittest

from tradingagents.signals import (
    EntryTiming,
    OrderIntent,
    OrderSide,
    PortfolioTarget,
    Signal,
    SignalRating,
    SignalValidationError,
)


class SignalSchemaTests(unittest.TestCase):
    def test_signal_from_dict_normalizes_values(self):
        signal = Signal.from_dict(
            {
                "ticker": " nvda ",
                "rating": "buy",
                "confidence": 0.82,
                "entry_timing": "next_open",
                "target_weight_hint": 0.15,
                "holding_horizon_days": 7,
                "stop_loss_pct": 0.05,
                "take_profit_pct": 0.12,
                "thesis": "Momentum remains favorable.",
            }
        )

        self.assertEqual(signal.ticker, "NVDA")
        self.assertEqual(signal.rating, SignalRating.BUY)
        self.assertEqual(signal.entry_timing, EntryTiming.NEXT_OPEN)
        self.assertEqual(signal.target_weight_hint, 0.15)

    def test_signal_rejects_invalid_confidence(self):
        with self.assertRaises(SignalValidationError):
            Signal.from_dict(
                {
                    "ticker": "NVDA",
                    "rating": "hold",
                    "confidence": 1.5,
                }
            )

    def test_signal_to_dict_serializes_enum_values(self):
        signal = Signal(
            ticker="MSFT",
            rating=SignalRating.HOLD,
            confidence=0.55,
            entry_timing=EntryTiming.NO_ACTION,
        )

        payload = signal.to_dict()

        self.assertEqual(payload["rating"], "HOLD")
        self.assertEqual(payload["entry_timing"], "no_action")

    def test_portfolio_target_validates_weight_bounds(self):
        signal = Signal(ticker="AAPL", rating=SignalRating.OVERWEIGHT, confidence=0.7)

        with self.assertRaises(SignalValidationError):
            PortfolioTarget(
                ticker="AAPL",
                target_weight=1.2,
                signal=signal,
            )

    def test_order_intent_validates_slippage_and_quantity(self):
        signal = Signal(ticker="TSLA", rating=SignalRating.UNDERWEIGHT, confidence=0.6)

        with self.assertRaises(SignalValidationError):
            OrderIntent(
                ticker="TSLA",
                side=OrderSide.SELL,
                target_weight=0.0,
                entry_timing=EntryTiming.NEXT_OPEN,
                signal=signal,
                quantity_hint=-1,
            )

        with self.assertRaises(SignalValidationError):
            OrderIntent(
                ticker="TSLA",
                side=OrderSide.SELL,
                target_weight=0.0,
                entry_timing=EntryTiming.NEXT_OPEN,
                signal=signal,
                max_slippage_bps=-5,
            )

    def test_schema_allows_negative_target_weights_for_short_targets(self):
        signal = Signal(ticker="TSLA", rating=SignalRating.UNDERWEIGHT, confidence=0.6)

        target = PortfolioTarget(
            ticker="TSLA",
            target_weight=-0.03,
            signal=signal,
        )
        intent = OrderIntent(
            ticker="TSLA",
            side=OrderSide.SELL,
            target_weight=-0.03,
            entry_timing=EntryTiming.NEXT_OPEN,
            signal=signal,
            quantity_hint=1,
        )

        self.assertEqual(target.target_weight, -0.03)
        self.assertEqual(intent.target_weight, -0.03)


if __name__ == "__main__":
    unittest.main()
