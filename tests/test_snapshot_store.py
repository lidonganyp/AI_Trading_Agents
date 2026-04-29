import os
import tempfile
import unittest

from tradingagents.portfolio import AccountState, Fill
from tradingagents.signals import OrderSide
from tradingagents.storage import SnapshotStore


class SnapshotStoreTests(unittest.TestCase):
    def test_snapshot_store_persists_account_and_positions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "snapshots.db")
            store = SnapshotStore(db_path)

            account = AccountState(cash=10_000.0)
            account.apply_fill(
                Fill(
                    ticker="NVDA",
                    side=OrderSide.BUY,
                    quantity=5,
                    price=100.0,
                    timestamp="2026-03-27T09:30:00Z",
                )
            )
            account.mark_to_market({"NVDA": 105.0}, as_of="2026-03-27T16:00:00Z")

            store.write_account_snapshot("2026-03-27", account)

            equity_curve = store.load_equity_curve()
            positions = store.load_positions_for_date("2026-03-27")

            self.assertEqual(len(equity_curve), 1)
            self.assertEqual(equity_curve[0]["snapshot_date"], "2026-03-27")
            self.assertEqual(len(positions), 1)
            self.assertEqual(positions[0]["ticker"], "NVDA")
            self.assertEqual(positions[0]["quantity"], 5.0)

    def test_snapshot_store_can_restore_latest_account_state(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = os.path.join(temp_dir, "snapshots.db")
            store = SnapshotStore(db_path)

            account = AccountState(cash=10_000.0)
            account.apply_fill(
                Fill(
                    ticker="NVDA",
                    side=OrderSide.BUY,
                    quantity=5,
                    price=100.0,
                    timestamp="2026-03-27T09:30:00Z",
                )
            )
            account.mark_to_market({"NVDA": 105.0}, as_of="2026-03-27T16:00:00Z")

            store.write_account_snapshot("2026-03-27", account)
            restored = store.load_latest_account_state()

            self.assertIsNotNone(restored)
            self.assertEqual(restored.cash, account.cash)
            self.assertIn("NVDA", restored.positions)
            self.assertEqual(restored.positions["NVDA"].quantity, 5)


if __name__ == "__main__":
    unittest.main()
