import unittest

from tradingagents.live import (
    DriftRecord,
    compare_account_snapshots,
    compare_positions,
    summarize_drift,
)
from tradingagents.signals import OrderSide


class LiveReviewTests(unittest.TestCase):
    def test_summarize_drift(self):
        summary = summarize_drift(
            [
                DriftRecord(
                    ticker="NVDA",
                    side=OrderSide.BUY,
                    measured_at="2026-03-27T09:31:00Z",
                    expected_price=100.0,
                    observed_price=101.0,
                    raw_drift_bps=100.0,
                    adverse_drift_bps=100.0,
                ),
                DriftRecord(
                    ticker="AAPL",
                    side=OrderSide.SELL,
                    measured_at="2026-03-27T09:31:00Z",
                    expected_price=200.0,
                    observed_price=198.0,
                    raw_drift_bps=-100.0,
                    adverse_drift_bps=100.0,
                ),
            ]
        )

        self.assertEqual(summary.count, 2)
        self.assertEqual(summary.mean_adverse_drift_bps, 100.0)
        self.assertEqual(summary.worst_adverse_drift_bps, 100.0)

    def test_compare_account_snapshots(self):
        diff = compare_account_snapshots(
            {
                "cash": 10000,
                "market_value": 2000,
                "nav": 12000,
                "realized_pnl": 100,
                "unrealized_pnl": 50,
                "fees_paid": 5,
            },
            {
                "cash": 9950,
                "market_value": 2050,
                "nav": 12000,
                "realized_pnl": 95,
                "unrealized_pnl": 60,
                "fees_paid": 7,
            },
        )

        self.assertEqual(diff.cash_diff, -50.0)
        self.assertEqual(diff.market_value_diff, 50.0)
        self.assertEqual(diff.fees_paid_diff, 2.0)

    def test_compare_positions(self):
        differences = compare_positions(
            [{"ticker": "NVDA", "quantity": 10, "average_cost": 100, "last_price": 105}],
            [
                {"ticker": "NVDA", "quantity": 9, "average_cost": 101, "last_price": 106},
                {"ticker": "MSFT", "quantity": 2, "average_cost": 300, "last_price": 302},
            ],
        )

        diff_map = {item.ticker: item for item in differences}
        self.assertEqual(diff_map["NVDA"].quantity_diff, -1.0)
        self.assertEqual(diff_map["MSFT"].quantity_diff, 2.0)


if __name__ == "__main__":
    unittest.main()
