import unittest

from tradingagents.portfolio import (
    AccountState,
    Fill,
    Order,
    OrderStatus,
    PortfolioValidationError,
)
from tradingagents.signals import EntryTiming, OrderSide


class PortfolioModelTests(unittest.TestCase):
    def test_buy_and_sell_flow_updates_account_state(self):
        account = AccountState(cash=10_000.0)

        buy_fill = Fill(
            ticker="NVDA",
            side=OrderSide.BUY,
            quantity=10,
            price=100.0,
            timestamp="2026-03-27T09:30:00Z",
            fees=1.0,
        )
        realized_after_buy = account.apply_fill(buy_fill)
        self.assertEqual(realized_after_buy, 0.0)
        self.assertAlmostEqual(account.cash, 8_999.0)
        self.assertIn("NVDA", account.positions)
        self.assertAlmostEqual(account.positions["NVDA"].average_cost, 100.1)

        account.mark_to_market({"NVDA": 110.0}, as_of="2026-03-27T16:00:00Z")
        self.assertAlmostEqual(account.market_value, 1_100.0)
        self.assertAlmostEqual(account.unrealized_pnl, 99.0)

        sell_fill = Fill(
            ticker="NVDA",
            side=OrderSide.SELL,
            quantity=4,
            price=120.0,
            timestamp="2026-03-28T09:30:00Z",
            fees=1.0,
        )
        realized_after_sell = account.apply_fill(sell_fill)
        self.assertAlmostEqual(realized_after_sell, 78.6)
        self.assertAlmostEqual(account.realized_pnl, 78.6)
        self.assertAlmostEqual(account.cash, 9_478.0)
        self.assertAlmostEqual(account.positions["NVDA"].quantity, 6)

    def test_account_sell_larger_than_position_can_flip_to_short(self):
        account = AccountState(cash=1_000.0)
        account.apply_fill(
            Fill(
                ticker="AAPL",
                side=OrderSide.BUY,
                quantity=2,
                price=100.0,
                timestamp="2026-03-27T09:30:00Z",
            )
        )

        realized = account.apply_fill(
            Fill(
                ticker="AAPL",
                side=OrderSide.SELL,
                quantity=3,
                price=110.0,
                timestamp="2026-03-27T10:00:00Z",
            )
        )

        self.assertAlmostEqual(realized, 20.0)
        self.assertAlmostEqual(account.positions["AAPL"].quantity, -1.0)
        self.assertAlmostEqual(account.positions["AAPL"].average_cost, 110.0)

    def test_order_remaining_quantity_tracks_fills(self):
        order = Order(
            ticker="MSFT",
            side=OrderSide.BUY,
            quantity=10,
            created_at="2026-03-27T09:00:00Z",
            entry_timing=EntryTiming.NEXT_OPEN,
            filled_quantity=4,
            status=OrderStatus.PARTIALLY_FILLED,
        )

        self.assertEqual(order.remaining_quantity, 6)

    def test_account_rejects_insufficient_cash(self):
        account = AccountState(cash=100.0)

        with self.assertRaises(PortfolioValidationError):
            account.apply_fill(
                Fill(
                    ticker="TSLA",
                    side=OrderSide.BUY,
                    quantity=2,
                    price=60.0,
                    timestamp="2026-03-27T09:30:00Z",
                    fees=1.0,
                )
            )

    def test_increment_holding_days(self):
        account = AccountState(cash=1_000.0)
        account.apply_fill(
            Fill(
                ticker="META",
                side=OrderSide.BUY,
                quantity=1,
                price=100.0,
                timestamp="2026-03-27T09:30:00Z",
            )
        )

        account.increment_holding_days()
        self.assertEqual(account.positions["META"].holding_days, 1)

    def test_account_supports_short_open_and_cover(self):
        account = AccountState(cash=10_000.0)

        short_fill = Fill(
            ticker="NVDA",
            side=OrderSide.SELL,
            quantity=5,
            price=100.0,
            timestamp="2026-03-27T09:30:00Z",
        )
        realized_after_short = account.apply_fill(short_fill)
        self.assertEqual(realized_after_short, 0.0)
        self.assertAlmostEqual(account.cash, 10_500.0)
        self.assertAlmostEqual(account.positions["NVDA"].quantity, -5.0)

        account.mark_to_market({"NVDA": 90.0}, as_of="2026-03-27T16:00:00Z")
        self.assertAlmostEqual(account.market_value, -450.0)
        self.assertAlmostEqual(account.unrealized_pnl, 50.0)

        cover_fill = Fill(
            ticker="NVDA",
            side=OrderSide.BUY,
            quantity=5,
            price=90.0,
            timestamp="2026-03-28T09:30:00Z",
        )
        realized_after_cover = account.apply_fill(cover_fill)
        self.assertAlmostEqual(realized_after_cover, 50.0)
        self.assertAlmostEqual(account.realized_pnl, 50.0)
        self.assertNotIn("NVDA", account.positions)


if __name__ == "__main__":
    unittest.main()
