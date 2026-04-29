from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import os
import requests

from tradingagents.live.alpaca_common import normalize_alpaca_trading_base_url
from tradingagents.live.approval import ManualApprovalQueue
from tradingagents.live.checklist import LiveTradingChecklist


@dataclass(frozen=True)
class LiveOrderResult:
    request_id: str
    submitted_count: int
    status: str
    reason: str | None = None


class LiveOrderSubmissionError(RuntimeError):
    """Raised when live order submission fails after some orders may have been sent."""

    def __init__(self, message: str, *, submissions: list[dict] | None = None) -> None:
        super().__init__(message)
        self.submissions = list(submissions or [])


class LiveOrderExecutionAdapter(ABC):
    """Pluggable interface for live order submission."""

    @abstractmethod
    def submit_approved_orders(self, approval_request: dict) -> list[dict]:
        raise NotImplementedError


class NoOpLiveOrderExecutionAdapter(LiveOrderExecutionAdapter):
    """Default adapter that records the request but does not send any live orders."""

    def submit_approved_orders(self, approval_request: dict) -> list[dict]:
        return [
            {
                "ticker": order["ticker"],
                "status": "simulated_submission",
            }
            for order in approval_request["orders"]
        ]


class AlpacaLiveOrderExecutionAdapter(LiveOrderExecutionAdapter):
    """Minimal Alpaca execution adapter for approved market orders."""

    def __init__(
        self,
        *,
        api_key: str,
        secret_key: str,
        paper: bool = True,
        base_url: str | None = None,
        session: requests.Session | None = None,
    ) -> None:
        resolved_api_key = api_key or os.getenv("APCA_API_KEY_ID")
        resolved_secret_key = secret_key or os.getenv("APCA_API_SECRET_KEY")
        if not resolved_api_key or not resolved_secret_key:
            raise ValueError(
                "Alpaca live order adapter requires APCA_API_KEY_ID and APCA_API_SECRET_KEY."
            )

        self.base_url = normalize_alpaca_trading_base_url(
            base_url
            or ("https://paper-api.alpaca.markets" if paper else "https://api.alpaca.markets")
        )
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "APCA-API-KEY-ID": resolved_api_key,
                "APCA-API-SECRET-KEY": resolved_secret_key,
                "Accept": "application/json",
                "Content-Type": "application/json",
            }
        )

    def submit_approved_orders(self, approval_request: dict) -> list[dict]:
        submissions = []
        for order in approval_request["orders"]:
            quantity = order.get("quantity_hint")
            if quantity is None or float(quantity) <= 0:
                submissions.append(
                    {
                        "ticker": order["ticker"],
                        "status": "skipped_invalid_quantity",
                    }
                )
                continue

            payload = {
                "symbol": order["ticker"],
                "qty": str(quantity),
                "side": str(order["side"]).lower(),
                "type": "market",
                "time_in_force": "day",
            }
            try:
                response = self.session.post(
                    f"{self.base_url}/v2/orders",
                    json=payload,
                    timeout=30,
                )
                response.raise_for_status()
            except Exception as exc:
                raise LiveOrderSubmissionError(
                    f"Failed to submit live order for {order['ticker']}: {exc}",
                    submissions=submissions,
                ) from exc
            data = response.json()
            submissions.append(
                {
                    "ticker": order["ticker"],
                    "status": data.get("status", "accepted"),
                    "order_id": data.get("id"),
                }
            )
        return submissions


class ApprovalGatedLiveOrderService:
    """Only submit live orders if checklist passes and approval status is explicit."""

    def __init__(
        self,
        *,
        checklist: LiveTradingChecklist,
        approval_queue: ManualApprovalQueue,
        execution_adapter: LiveOrderExecutionAdapter | None = None,
    ) -> None:
        self.checklist = checklist
        self.approval_queue = approval_queue
        self.execution_adapter = execution_adapter or NoOpLiveOrderExecutionAdapter()

    def submit(self, request_id: str) -> LiveOrderResult:
        if not self.checklist.is_ready():
            return LiveOrderResult(
                request_id=request_id,
                submitted_count=0,
                status="blocked",
                reason="checklist_not_ready",
            )

        try:
            request = self.approval_queue.get(request_id)
        except KeyError:
            return LiveOrderResult(
                request_id=request_id,
                submitted_count=0,
                status="blocked",
                reason="request_not_found",
            )

        if request.status == "submitted":
            return LiveOrderResult(
                request_id=request_id,
                submitted_count=0,
                status="blocked",
                reason="request_already_submitted",
            )

        if request.status != "approved":
            return LiveOrderResult(
                request_id=request_id,
                submitted_count=0,
                status="blocked",
                reason=f"request_status_{request.status}",
            )

        request = self.approval_queue.mark_submitting(
            request_id,
            notes="submission_started",
        )
        request_payload = {
            "request_id": request.request_id,
            "trade_date": request.trade_date,
            "created_at_utc": request.created_at_utc,
            "status": request.status,
            "orders": request.orders,
            "notes": request.notes,
        }
        try:
            submissions = self.execution_adapter.submit_approved_orders(request_payload)
        except Exception as exc:
            partial_submissions = list(getattr(exc, "submissions", []) or [])
            self.approval_queue.mark_submission_failed(
                request_id,
                notes="submission_failed",
                submission_records=partial_submissions,
                error_message=str(exc),
            )
            raise
        self.approval_queue.mark_submitted(
            request_id,
            notes="submitted_to_execution_adapter",
            submission_records=submissions,
        )
        return LiveOrderResult(
            request_id=request_id,
            submitted_count=len(submissions),
            status="submitted",
        )
