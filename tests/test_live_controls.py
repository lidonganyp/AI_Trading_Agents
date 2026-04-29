import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from tradingagents.live import (
    AccountStateReadOnlyBroker,
    LiveTradingChecklist,
    ManualApprovalQueue,
)
from tradingagents.live.product_controls import sync_checklist_with_product_controls
from tradingagents.portfolio import AccountState, Fill
from tradingagents.signals import EntryTiming, OrderIntent, OrderSide, Signal, SignalRating


class LiveControlsTests(unittest.TestCase):
    def test_live_trading_checklist_round_trip_and_markdown(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "checklist.json")
            checklist = LiveTradingChecklist.default()
            checklist.mark("risk_limits", completed=True, notes="Reviewed by operator.")
            checklist.write_json(path)

            loaded = LiveTradingChecklist.read_json(path)
            markdown = loaded.to_markdown()

            self.assertIn("risk_limits", markdown)
            self.assertFalse(loaded.is_ready())
            self.assertEqual(loaded.items[0].notes, "Reviewed by operator.")

    def test_account_state_read_only_broker_exposes_snapshot_and_positions(self):
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="NVDA",
                side=OrderSide.BUY,
                quantity=2,
                price=100.0,
                timestamp="2026-03-27T09:30:00Z",
            )
        )
        account.mark_to_market({"NVDA": 101.0}, as_of="2026-03-27")

        broker = AccountStateReadOnlyBroker(account)
        snapshot = broker.get_account_snapshot()
        positions = broker.get_positions()

        self.assertIn("nav", snapshot)
        self.assertEqual(len(positions), 1)
        self.assertEqual(positions[0]["ticker"], "NVDA")

    def test_manual_approval_queue_submit_and_approve(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            queue = ManualApprovalQueue(os.path.join(temp_dir, "approval", "queue.json"))
            intent = OrderIntent(
                ticker="AAPL",
                side=OrderSide.BUY,
                target_weight=0.1,
                entry_timing=EntryTiming.NEXT_OPEN,
                signal=Signal(ticker="AAPL", rating=SignalRating.BUY, confidence=0.8),
                quantity_hint=3,
            )

            request = queue.submit("2026-03-27", [intent], notes="Manual approval required.")
            pending = queue.list_pending()
            approved = queue.approve(request.request_id, notes="Approved by operator.")

            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0].status, "pending")
            self.assertEqual(approved.status, "approved")
            self.assertEqual(approved.notes, "Approved by operator.")

    def test_manual_approval_queue_accepts_plain_filename_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            current = os.getcwd()
            try:
                os.chdir(temp_dir)
                queue = ManualApprovalQueue("queue.json")
                intent = OrderIntent(
                    ticker="MSFT",
                    side=OrderSide.BUY,
                    target_weight=0.1,
                    entry_timing=EntryTiming.NEXT_OPEN,
                    signal=Signal(ticker="MSFT", rating=SignalRating.BUY, confidence=0.8),
                    quantity_hint=2,
                )
                request = queue.submit("2026-03-27", [intent])
                self.assertTrue(os.path.exists("queue.json"))
                self.assertEqual(queue.get(request.request_id).status, "pending")
            finally:
                os.chdir(current)

    def test_sync_checklist_with_product_controls_bootstraps_queue_and_marks_controls(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checklist_path = root / "live_checklist.json"
            checklist = LiveTradingChecklist.default()
            checklist.mark("paper_validation", completed=True, notes="ready")
            checklist.mark("shadow_validation", completed=True, notes="ready")
            checklist.write_json(str(checklist_path))

            queue_path = root / "live_runs" / "low_freq_product_daily" / "approval" / "queue.json"
            approve_script = root / "scripts" / "live_approval_approve.sh"
            reject_script = root / "scripts" / "live_approval_reject.sh"
            sync_script = root / "scripts" / "live_smoke_sync_approval.sh"
            approve_script.parent.mkdir(parents=True, exist_ok=True)
            for script_path in (approve_script, reject_script, sync_script):
                script_path.write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            kill_switch_artifact = root / "results" / "automation_logs" / "kill_switch_test.json"
            kill_switch_artifact.parent.mkdir(parents=True, exist_ok=True)
            kill_switch_artifact.write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "tested_at_utc": "2026-04-10T12:00:00Z",
                        "verified_active": True,
                    }
                ),
                encoding="utf-8",
            )

            controls_path = root / "controls.json"
            controls_path.write_text(
                json.dumps(
                    {
                        "product_name": "low_freq_commercial_core5_v1",
                        "operator_directive": "operator_directive_via_codex",
                        "risk_limits": {
                            "approved": True,
                            "reviewed_by": "operator_directive_via_codex",
                            "reviewed_at_utc": "2026-04-10T12:00:00Z",
                            "max_positions": 5,
                            "max_position_weight": 0.12,
                            "total_long_exposure": 0.6,
                            "total_short_exposure": 0.0,
                            "max_gross_exposure": 0.6,
                            "max_daily_turnover_ratio": 0.25,
                            "max_portfolio_beta": 0.65,
                        },
                        "kill_switch": {
                            "required": True,
                            "test_artifact_path": "./results/automation_logs/kill_switch_test.json",
                            "max_test_age_days": 30,
                        },
                        "capital_limit": {
                            "approved": True,
                            "approved_by": "operator_directive_via_codex",
                            "approved_at_utc": "2026-04-10T12:00:00Z",
                            "max_live_capital_usd": 10000,
                        },
                        "manual_approval": {
                            "enabled": True,
                            "approval_queue_path": "./live_runs/low_freq_product_daily/approval/queue.json",
                            "approval_scripts": [
                                "./scripts/live_approval_approve.sh",
                                "./scripts/live_approval_reject.sh",
                                "./scripts/live_smoke_sync_approval.sh",
                            ],
                        },
                    }
                ),
                encoding="utf-8",
            )
            report_path = root / "results" / "automation_logs" / "checklist_status.json"

            result = sync_checklist_with_product_controls(
                controls_path=controls_path,
                checklist_path=checklist_path,
                report_path=report_path,
                repo_root=root,
                current_time_utc=datetime(2026, 4, 10, 13, 0, 0, tzinfo=timezone.utc),
            )

            loaded = LiveTradingChecklist.read_json(str(checklist_path))
            self.assertTrue(loaded.is_ready())
            self.assertTrue(queue_path.exists())
            self.assertTrue(result["checklist_ready"])
            self.assertTrue(report_path.exists())


if __name__ == "__main__":
    unittest.main()
