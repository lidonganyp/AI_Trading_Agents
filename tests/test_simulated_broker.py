import unittest

from tradingagents.portfolio import AccountState
from tradingagents.signals import EntryTiming, OrderIntent, OrderSide, Signal, SignalRating
from tradingagents.sim import BrokerConfig, SimulatedBroker


class SimulatedBrokerTests(unittest.TestCase):
    def test_execute_buy_intent_creates_fill_and_updates_account(self):
        account = AccountState(cash=10_000.0)
        broker = SimulatedBroker(BrokerConfig(default_slippage_bps=10, fee_per_order=1.0))
        signal = Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.8)
        intent = OrderIntent(
            ticker="NVDA",
            side=OrderSide.BUY,
            target_weight=0.1,
            entry_timing=EntryTiming.NEXT_OPEN,
            signal=signal,
            quantity_hint=5,
        )

        results = broker.execute_rebalance(
            account,
            [intent],
            execution_prices={"NVDA": {"open": 100.0, "close": 101.0}},
            timestamp="2026-03-28T09:30:00Z",
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].order.status.value, "filled")
        self.assertIsNotNone(results[0].fill)
        self.assertAlmostEqual(results[0].fill.price, 100.1)
        self.assertAlmostEqual(account.cash, 10_000.0 - (100.1 * 5) - 1.0)

    def test_execute_rejects_missing_price(self):
        account = AccountState(cash=1_000.0)
        broker = SimulatedBroker()
        signal = Signal(ticker="MSFT", rating=SignalRating.BUY, confidence=0.8)
        intent = OrderIntent(
            ticker="MSFT",
            side=OrderSide.BUY,
            target_weight=0.1,
            entry_timing=EntryTiming.NEXT_OPEN,
            signal=signal,
            quantity_hint=1,
        )

        results = broker.execute_rebalance(
            account,
            [intent],
            execution_prices={},
            timestamp="2026-03-28T09:30:00Z",
        )

        self.assertEqual(results[0].order.status.value, "rejected")
        self.assertIsNone(results[0].fill)

    def test_execute_sell_intent_uses_sell_side_slippage(self):
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            fill=__import__("tradingagents.portfolio", fromlist=["Fill"]).Fill(
                ticker="AAPL",
                side=OrderSide.BUY,
                quantity=10,
                price=100.0,
                timestamp="2026-03-27T09:30:00Z",
            )
        )
        broker = SimulatedBroker(BrokerConfig(default_slippage_bps=20, fee_per_order=0.0))
        signal = Signal(ticker="AAPL", rating=SignalRating.SELL, confidence=0.7)
        intent = OrderIntent(
            ticker="AAPL",
            side=OrderSide.SELL,
            target_weight=0.0,
            entry_timing=EntryTiming.NEXT_OPEN,
            signal=signal,
            quantity_hint=4,
        )

        results = broker.execute_rebalance(
            account,
            [intent],
            execution_prices={"AAPL": {"open": 110.0}},
            timestamp="2026-03-28T09:30:00Z",
        )

        self.assertEqual(results[0].order.status.value, "filled")
        self.assertAlmostEqual(results[0].fill.price, 109.78)

    def test_execute_sell_intent_can_open_short_from_flat_account(self):
        account = AccountState(cash=10_000.0)
        broker = SimulatedBroker(BrokerConfig(default_slippage_bps=10, fee_per_order=0.0))
        signal = Signal(ticker="NVDA", rating=SignalRating.UNDERWEIGHT, confidence=0.8)
        intent = OrderIntent(
            ticker="NVDA",
            side=OrderSide.SELL,
            target_weight=-0.03,
            entry_timing=EntryTiming.NEXT_OPEN,
            signal=signal,
            quantity_hint=5,
        )

        results = broker.execute_rebalance(
            account,
            [intent],
            execution_prices={"NVDA": {"open": 100.0}},
            timestamp="2026-03-28T09:30:00Z",
        )

        self.assertEqual(results[0].order.status.value, "filled")
        self.assertAlmostEqual(account.cash, 10_499.5)
        self.assertAlmostEqual(account.positions["NVDA"].quantity, -5.0)

    def test_execute_rejects_missing_quantity_hint_without_crashing(self):
        account = AccountState(cash=1_000.0)
        broker = SimulatedBroker()
        signal = Signal(ticker="AAPL", rating=SignalRating.BUY, confidence=0.9)
        intent = OrderIntent(
            ticker="AAPL",
            side=OrderSide.BUY,
            target_weight=0.1,
            entry_timing=EntryTiming.NEXT_OPEN,
            signal=signal,
            quantity_hint=None,
        )

        results = broker.execute_rebalance(
            account,
            [intent],
            execution_prices={"AAPL": {"open": 10.0}},
            timestamp="2026-03-28T09:30:00Z",
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].order.status.value, "rejected")
        self.assertEqual(results[0].reason, "quantity_below_minimum")
        self.assertEqual(results[0].order.quantity, 0.0)


if __name__ == "__main__":
    unittest.main()
