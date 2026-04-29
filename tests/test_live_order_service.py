import os
import tempfile
import unittest
from unittest.mock import Mock

from tradingagents.live import (
    ApprovalGatedLiveOrderService,
    AlpacaLiveOrderExecutionAdapter,
    LiveTradingChecklist,
    LiveOrderSubmissionError,
    ManualApprovalQueue,
)
from tradingagents.signals import EntryTiming, OrderIntent, OrderSide, Signal, SignalRating


class LiveOrderServiceTests(unittest.TestCase):
    def test_submit_is_blocked_when_checklist_not_ready(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            queue = ManualApprovalQueue(os.path.join(temp_dir, "approval", "queue.json"))
            request = queue.submit(
                "2026-03-27",
                [
                    OrderIntent(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
                        quantity_hint=1,
                    )
                ],
            )
            queue.approve(request.request_id)
            service = ApprovalGatedLiveOrderService(
                checklist=LiveTradingChecklist.default(),
                approval_queue=queue,
            )

            result = service.submit(request.request_id)

            self.assertEqual(result.status, "blocked")
            self.assertEqual(result.reason, "checklist_not_ready")

    def test_submit_requires_approved_request(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            queue = ManualApprovalQueue(os.path.join(temp_dir, "approval", "queue.json"))
            request = queue.submit(
                "2026-03-27",
                [
                    OrderIntent(
                        ticker="AAPL",
                        side=OrderSide.BUY,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        signal=Signal(ticker="AAPL", rating=SignalRating.BUY, confidence=0.8),
                        quantity_hint=2,
                    )
                ],
            )
            checklist = LiveTradingChecklist.default()
            for item in checklist.items:
                checklist.mark(item.key, completed=True)
            service = ApprovalGatedLiveOrderService(
                checklist=checklist,
                approval_queue=queue,
            )

            blocked = service.submit(request.request_id)
            queue.approve(request.request_id)
            submitted = service.submit(request.request_id)
            duplicate = service.submit(request.request_id)

            self.assertEqual(blocked.status, "blocked")
            self.assertEqual(blocked.reason, "request_status_pending")
            self.assertEqual(submitted.status, "submitted")
            self.assertEqual(submitted.submitted_count, 1)
            self.assertEqual(duplicate.status, "blocked")
            self.assertEqual(duplicate.reason, "request_already_submitted")

    def test_alpaca_execution_adapter_submits_approved_orders(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            queue = ManualApprovalQueue(os.path.join(temp_dir, "approval", "queue.json"))
            request = queue.submit(
                "2026-03-27",
                [
                    OrderIntent(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
                        quantity_hint=1.5,
                    )
                ],
            )
            queue.approve(request.request_id)

            checklist = LiveTradingChecklist.default()
            for item in checklist.items:
                checklist.mark(item.key, completed=True)

            session = Mock()
            response = Mock()
            response.json.return_value = {"id": "order-1", "status": "accepted"}
            response.raise_for_status.return_value = None
            session.post.return_value = response

            service = ApprovalGatedLiveOrderService(
                checklist=checklist,
                approval_queue=queue,
                execution_adapter=AlpacaLiveOrderExecutionAdapter(
                    api_key="key",
                    secret_key="secret",
                    paper=True,
                    session=session,
                ),
            )

            result = service.submit(request.request_id)

            self.assertEqual(result.status, "submitted")
            self.assertEqual(result.submitted_count, 1)
            self.assertTrue(session.post.called)
            _, kwargs = session.post.call_args
            self.assertEqual(kwargs["json"]["symbol"], "NVDA")
            self.assertEqual(kwargs["json"]["side"], "buy")
            self.assertEqual(kwargs["json"]["type"], "market")

    def test_alpaca_execution_adapter_normalizes_base_url_with_v2_suffix(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            queue = ManualApprovalQueue(os.path.join(temp_dir, "approval", "queue.json"))
            request = queue.submit(
                "2026-03-27",
                [
                    OrderIntent(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
                        quantity_hint=1.0,
                    )
                ],
            )
            queue.approve(request.request_id)

            checklist = LiveTradingChecklist.default()
            for item in checklist.items:
                checklist.mark(item.key, completed=True)

            session = Mock()
            response = Mock()
            response.json.return_value = {"id": "order-2", "status": "accepted"}
            response.raise_for_status.return_value = None
            session.post.return_value = response

            service = ApprovalGatedLiveOrderService(
                checklist=checklist,
                approval_queue=queue,
                execution_adapter=AlpacaLiveOrderExecutionAdapter(
                    api_key="key",
                    secret_key="secret",
                    paper=True,
                    base_url="https://paper-api.alpaca.markets/v2",
                    session=session,
                ),
            )

            result = service.submit(request.request_id)

            self.assertEqual(result.status, "submitted")
            args, _kwargs = session.post.call_args
            self.assertEqual(args[0], "https://paper-api.alpaca.markets/v2/orders")

    def test_submit_persists_submission_failure_and_blocks_retry(self):
        class PartialFailureAdapter:
            def submit_approved_orders(self, approval_request: dict) -> list[dict]:
                raise LiveOrderSubmissionError(
                    "first order may have been sent",
                    submissions=[{"ticker": "NVDA", "status": "accepted", "order_id": "ord-1"}],
                )

        with tempfile.TemporaryDirectory() as temp_dir:
            queue = ManualApprovalQueue(os.path.join(temp_dir, "approval", "queue.json"))
            request = queue.submit(
                "2026-03-27",
                [
                    OrderIntent(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
                        quantity_hint=1.0,
                    )
                ],
            )
            queue.approve(request.request_id)

            checklist = LiveTradingChecklist.default()
            for item in checklist.items:
                checklist.mark(item.key, completed=True)

            service = ApprovalGatedLiveOrderService(
                checklist=checklist,
                approval_queue=queue,
                execution_adapter=PartialFailureAdapter(),
            )

            with self.assertRaises(LiveOrderSubmissionError):
                service.submit(request.request_id)

            stored = queue.get(request.request_id)
            self.assertEqual(stored.status, "submission_failed")
            self.assertEqual(stored.submission_records[0]["order_id"], "ord-1")
            self.assertEqual(stored.last_error, "first order may have been sent")

            duplicate = service.submit(request.request_id)
            self.assertEqual(duplicate.status, "blocked")
            self.assertEqual(duplicate.reason, "request_status_submission_failed")

    def test_confirm_submission_after_failure_marks_request_submitted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            queue = ManualApprovalQueue(os.path.join(temp_dir, "approval", "queue.json"))
            request = queue.submit(
                "2026-03-27",
                [
                    OrderIntent(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
                        quantity_hint=1.0,
                    )
                ],
            )
            queue.mark_submission_failed(
                request.request_id,
                submission_records=[{"ticker": "NVDA", "status": "accepted", "order_id": "ord-1"}],
                error_message="timeout",
            )

            confirmed = queue.confirm_submission_after_failure(
                request.request_id,
                notes="operator_confirmed_broker_fill",
            )

            self.assertEqual(confirmed.status, "submitted")
            self.assertEqual(confirmed.notes, "operator_confirmed_broker_fill")
            self.assertEqual(confirmed.submission_records[0]["order_id"], "ord-1")
            self.assertEqual(confirmed.last_error, "timeout")

    def test_reopen_submission_failed_can_limit_retry_orders(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            queue = ManualApprovalQueue(os.path.join(temp_dir, "approval", "queue.json"))
            request = queue.submit(
                "2026-03-27",
                [
                    OrderIntent(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
                        quantity_hint=1.0,
                    ),
                    OrderIntent(
                        ticker="AAPL",
                        side=OrderSide.BUY,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        signal=Signal(ticker="AAPL", rating=SignalRating.BUY, confidence=0.9),
                        quantity_hint=2.0,
                    ),
                ],
            )
            queue.mark_submission_failed(
                request.request_id,
                submission_records=[{"ticker": "NVDA", "status": "accepted", "order_id": "ord-1"}],
                error_message="partial_failure",
            )

            reopened = queue.reopen_submission_failed(
                request.request_id,
                retry_tickers=["AAPL"],
                notes="retry_remaining_only",
            )

            self.assertEqual(reopened.status, "approved")
            self.assertEqual(reopened.notes, "retry_remaining_only")
            self.assertEqual([order["ticker"] for order in reopened.orders], ["AAPL"])
            self.assertEqual(reopened.last_error, "partial_failure")
            self.assertEqual(reopened.submission_records[0]["order_id"], "ord-1")


if __name__ == "__main__":
    unittest.main()
