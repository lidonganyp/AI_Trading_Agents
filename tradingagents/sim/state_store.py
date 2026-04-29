from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os


@dataclass
class RunState:
    completed_dates: list[str] = field(default_factory=list)
    failed_dates: list[str] = field(default_factory=list)
    reports: dict[str, str] = field(default_factory=dict)
    last_error: str | None = None


class RunStateStore:
    """Persist paper trading run state for resume/recovery behavior."""

    def __init__(self, path: str) -> None:
        self.path = path
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)

    def load(self) -> RunState:
        if not os.path.exists(self.path):
            return RunState()

        with open(self.path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return RunState(
            completed_dates=list(payload.get("completed_dates", [])),
            failed_dates=list(payload.get("failed_dates", [])),
            reports=dict(payload.get("reports", {})),
            last_error=payload.get("last_error"),
        )

    def has_completed(self, trade_date: str) -> bool:
        return trade_date in self.load().completed_dates

    def mark_completed(self, trade_date: str, report_path: str | None = None) -> None:
        state = self.load()
        if trade_date not in state.completed_dates:
            state.completed_dates.append(trade_date)
        state.failed_dates = [date for date in state.failed_dates if date != trade_date]
        state.last_error = None
        if report_path is not None:
            state.reports[trade_date] = report_path
        self._write(state)

    def mark_failed(self, trade_date: str, error_message: str) -> None:
        state = self.load()
        if trade_date not in state.failed_dates:
            state.failed_dates.append(trade_date)
        state.last_error = error_message
        self._write(state)

    def _write(self, state: RunState) -> None:
        payload = {
            "completed_dates": sorted(set(state.completed_dates)),
            "failed_dates": sorted(set(state.failed_dates)),
            "reports": state.reports,
            "last_error": state.last_error,
            "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
