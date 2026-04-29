import unittest

from tradingagents.live import build_account_state_from_broker_snapshot


class LiveAccountSyncTests(unittest.TestCase):
    def test_build_account_state_from_broker_snapshot_uses_quotes_and_reports_nav_diff(self):
        account, report = build_account_state_from_broker_snapshot(
            {
                "cash": 1000.0,
                "market_value": 500.0,
                "nav": 1500.0,
            },
            [
                {
                    "ticker": "NVDA",
                    "quantity": 2.0,
                    "average_cost": 100.0,
                    "last_price": 101.0,
                    "side": "long",
                }
            ],
            quotes={
                "NVDA": {"price": 110.0},
            },
            as_of="2026-03-29T09:00:00Z",
        )

        self.assertEqual(account.cash, 1000.0)
        self.assertEqual(account.positions["NVDA"].last_price, 110.0)
        self.assertEqual(account.market_value, 220.0)
        self.assertEqual(report.broker_nav, 1500.0)
        self.assertEqual(report.internal_nav, 1220.0)
        self.assertEqual(report.nav_diff, -280.0)

    def test_build_account_state_from_broker_snapshot_rejects_short_positions(self):
        with self.assertRaises(ValueError):
            build_account_state_from_broker_snapshot(
                {"cash": 1000.0},
                [
                    {
                        "ticker": "NVDA",
                        "quantity": 2.0,
                        "average_cost": 100.0,
                        "side": "short",
                    }
                ],
            )

    def test_build_account_state_from_broker_snapshot_preserves_position_metadata(self):
        account, _report = build_account_state_from_broker_snapshot(
            {"cash": 1000.0},
            [
                {
                    "ticker": "NVDA",
                    "quantity": 1.0,
                    "average_cost": 100.0,
                    "side": "long",
                    "metadata": {
                        "signal_id": "sig-1",
                        "adaptive_external_entry": True,
                    },
                    "opened_at": "2026-03-28T09:30:00Z",
                }
            ],
            quotes={"NVDA": {"price": 101.0}},
            position_metadata_by_ticker={"NVDA": {"is_hedge_position": False}},
        )

        self.assertEqual(account.positions["NVDA"].opened_at, "2026-03-28T09:30:00Z")
        self.assertEqual(account.positions["NVDA"].metadata["signal_id"], "sig-1")
        self.assertTrue(account.positions["NVDA"].metadata["adaptive_external_entry"])
        self.assertFalse(account.positions["NVDA"].metadata["is_hedge_position"])


if __name__ == "__main__":
    unittest.main()
