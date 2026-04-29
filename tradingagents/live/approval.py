from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from uuid import uuid4

from tradingagents.signals import OrderIntent, Signal


@dataclass(frozen=True)
class ApprovalRequest:
    request_id: str
    trade_date: str
    created_at_utc: str
    status: str
    orders: list[dict]
    notes: str = ""
    submission_records: list[dict] = field(default_factory=list)
    last_error: str | None = None


class ManualApprovalQueue:
    """Persist pending live-order approval requests before any live placement."""

    def __init__(self, path: str) -> None:
        self.path = path
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

    def submit(self, trade_date: str, intents: list[OrderIntent], *, notes: str = "") -> ApprovalRequest:
        requests = self._load()
        request = ApprovalRequest(
            request_id=uuid4().hex,
            trade_date=trade_date,
            created_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            status="pending",
            orders=[self._serialize_intent(intent) for intent in intents],
            notes=notes,
        )
        requests.append(self._as_dict(request))
        self._write(requests)
        return request

    def approve(self, request_id: str, *, notes: str = "") -> ApprovalRequest:
        return self._transition(request_id, status="approved", notes=notes)

    def reject(self, request_id: str, *, notes: str = "") -> ApprovalRequest:
        return self._transition(request_id, status="rejected", notes=notes)

    def mark_submitting(self, request_id: str, *, notes: str = "") -> ApprovalRequest:
        return self._transition(
            request_id,
            status="submitting",
            notes=notes,
            last_error=None,
        )

    def mark_submitted(
        self,
        request_id: str,
        *,
        notes: str = "",
        submission_records: list[dict] | None = None,
    ) -> ApprovalRequest:
        return self._transition(
            request_id,
            status="submitted",
            notes=notes,
            submission_records=submission_records,
            last_error=None,
        )

    def mark_submission_failed(
        self,
        request_id: str,
        *,
        notes: str = "",
        submission_records: list[dict] | None = None,
        error_message: str | None = None,
    ) -> ApprovalRequest:
        return self._transition(
            request_id,
            status="submission_failed",
            notes=notes,
            submission_records=submission_records,
            last_error=error_message,
        )

    def confirm_submission_after_failure(
        self,
        request_id: str,
        *,
        notes: str = "",
    ) -> ApprovalRequest:
        request = self.get(request_id)
        if request.status != "submission_failed":
            raise ValueError(
                "Only requests in submission_failed status can be manually confirmed."
            )
        return self._transition(
            request_id,
            status="submitted",
            notes=notes or "manually_confirmed_after_submission_failure",
        )

    def reopen_submission_failed(
        self,
        request_id: str,
        *,
        retry_tickers: list[str] | None = None,
        notes: str = "",
    ) -> ApprovalRequest:
        request = self.get(request_id)
        if request.status != "submission_failed":
            raise ValueError(
                "Only requests in submission_failed status can be reopened for retry."
            )

        updated_orders = list(request.orders)
        if retry_tickers is not None:
            normalized_retry_tickers = {
                str(ticker).strip().upper()
                for ticker in retry_tickers
                if str(ticker).strip()
            }
            if not normalized_retry_tickers:
                raise ValueError("retry_tickers must contain at least one ticker.")
            updated_orders = [
                order
                for order in request.orders
                if str(order.get("ticker", "")).strip().upper() in normalized_retry_tickers
            ]
            if not updated_orders:
                raise ValueError("No matching orders found for retry_tickers.")

        return self._transition(
            request_id,
            status="approved",
            notes=notes or "reopened_after_submission_failure",
            orders=updated_orders,
        )

    def list_pending(self) -> list[ApprovalRequest]:
        return [self._from_dict(item) for item in self._load() if item["status"] == "pending"]

    def get(self, request_id: str) -> ApprovalRequest:
        for item in self._load():
            if item["request_id"] == request_id:
                return self._from_dict(item)
        raise KeyError(f"Approval request not found: {request_id}")

    def _transition(
        self,
        request_id: str,
        *,
        status: str,
        notes: str,
        submission_records: list[dict] | None = None,
        last_error: str | None | object = ...,
        orders: list[dict] | None = None,
    ) -> ApprovalRequest:
        requests = self._load()
        for item in requests:
            if item["request_id"] == request_id:
                item["status"] = status
                if notes:
                    item["notes"] = notes
                if submission_records is not None:
                    item["submission_records"] = list(submission_records)
                if last_error is not ...:
                    item["last_error"] = last_error
                if orders is not None:
                    item["orders"] = list(orders)
                self._write(requests)
                return self._from_dict(item)
        raise KeyError(f"Approval request not found: {request_id}")

    def _load(self) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        with open(self.path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def _write(self, requests: list[dict]) -> None:
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump(requests, handle, indent=2, sort_keys=True)

    @staticmethod
    def _serialize_intent(intent: OrderIntent) -> dict:
        return {
            "ticker": intent.ticker,
            "side": intent.side.value,
            "target_weight": intent.target_weight,
            "entry_timing": intent.entry_timing.value,
            "quantity_hint": intent.quantity_hint,
            "max_slippage_bps": intent.max_slippage_bps,
            "signal": intent.signal.to_dict(),
        }

    @staticmethod
    def _as_dict(request: ApprovalRequest) -> dict:
        return {
            "request_id": request.request_id,
            "trade_date": request.trade_date,
            "created_at_utc": request.created_at_utc,
            "status": request.status,
            "orders": request.orders,
            "notes": request.notes,
            "submission_records": list(request.submission_records),
            "last_error": request.last_error,
        }

    @staticmethod
    def _from_dict(payload: dict) -> ApprovalRequest:
        return ApprovalRequest(
            request_id=payload["request_id"],
            trade_date=payload["trade_date"],
            created_at_utc=payload["created_at_utc"],
            status=payload["status"],
            orders=list(payload.get("orders", [])),
            notes=payload.get("notes", ""),
            submission_records=list(payload.get("submission_records", [])),
            last_error=payload.get("last_error"),
        )


def resolve_approval_status(
    queue_path: str | os.PathLike[str] | None,
    request_id: str | None,
    *,
    fallback_status: str | None = None,
) -> str | None:
    if not queue_path or not request_id:
        return fallback_status
    try:
        request = ManualApprovalQueue(str(Path(queue_path))).get(str(request_id))
    except (KeyError, OSError, json.JSONDecodeError, TypeError, ValueError):
        return fallback_status
    return request.status
