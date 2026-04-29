from __future__ import annotations

import datetime as dt
import time
from collections import defaultdict
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Iterable


DEFAULT_LIFECYCLE_STAGES = (
    "initialize",
    "before_market",
    "generate_signals",
    "post_signal_enrichment",
    "allocate",
    "risk_check",
    "execute",
    "after_market",
    "label_and_learn",
)


@dataclass
class LifecycleStageRecord:
    name: str
    status: str
    started_at_utc: str | None
    duration_seconds: float
    metadata: dict[str, object] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "status": self.status,
            "started_at_utc": self.started_at_utc,
            "duration_seconds": self.duration_seconds,
            "metadata": dict(self.metadata),
            "error": self.error,
        }


class _LifecycleStageContext(AbstractContextManager):
    def __init__(
        self,
        recorder: "StrategyLifecycleRecorder",
        name: str,
        metadata: dict[str, object] | None = None,
    ) -> None:
        self._recorder = recorder
        self._name = name
        self._metadata = dict(metadata or {})
        self._started_at = 0.0
        self._record: LifecycleStageRecord | None = None

    def __enter__(self) -> dict[str, object]:
        self._started_at = time.perf_counter()
        self._record = LifecycleStageRecord(
            name=self._name,
            status="running",
            started_at_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            duration_seconds=0.0,
            metadata=self._metadata,
        )
        self._recorder._records.append(self._record)
        return self._record.metadata

    def __exit__(self, exc_type, exc, exc_tb) -> bool:
        if self._record is None:
            return False
        self._record.duration_seconds = round(time.perf_counter() - self._started_at, 6)
        if exc is None:
            self._record.status = "ok"
        else:
            self._record.status = "error"
            self._record.error = str(exc)
        return False


class StrategyLifecycleRecorder:
    def __init__(
        self,
        *,
        mode: str,
        trade_date: str | None = None,
        stage_order: Iterable[str] | None = None,
    ) -> None:
        self.mode = str(mode).strip().lower()
        self.trade_date = trade_date
        self.stage_order = tuple(stage_order or DEFAULT_LIFECYCLE_STAGES)
        self._records: list[LifecycleStageRecord] = []

    def stage(self, name: str, **metadata) -> _LifecycleStageContext:
        return _LifecycleStageContext(self, name, metadata=metadata)

    def mark_skipped(self, name: str, *, reason: str, **metadata) -> None:
        self._records.append(
            LifecycleStageRecord(
                name=name,
                status="skipped",
                started_at_utc=None,
                duration_seconds=0.0,
                metadata={"reason": reason, **metadata},
                error=None,
            )
        )

    def summary(self) -> dict[str, object]:
        ok_stage_count = 0
        error_stage_count = 0
        skipped_stage_count = 0
        total_duration_seconds = 0.0
        error_stage = None

        for record in self._records:
            total_duration_seconds += float(record.duration_seconds or 0.0)
            if record.status == "ok":
                ok_stage_count += 1
            elif record.status == "error":
                error_stage_count += 1
                error_stage = error_stage or record.name
            elif record.status == "skipped":
                skipped_stage_count += 1

        return {
            "stage_count": len(self._records),
            "ok_stage_count": ok_stage_count,
            "error_stage_count": error_stage_count,
            "skipped_stage_count": skipped_stage_count,
            "error_stage": error_stage,
            "total_duration_seconds": round(total_duration_seconds, 6),
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "trade_date": self.trade_date,
            "stage_order": list(self.stage_order),
            "stages": [record.to_dict() for record in self._records],
            "summary": self.summary(),
        }


def summarize_lifecycle_traces(
    traces: Iterable[dict[str, object] | None],
) -> dict[str, object]:
    run_count = 0
    failed_run_count = 0
    total_duration_seconds = 0.0
    observed_stage_order: list[str] = []
    stage_summary: dict[str, dict[str, object]] = defaultdict(
        lambda: {
            "count": 0,
            "ok_count": 0,
            "error_count": 0,
            "skipped_count": 0,
            "total_duration_seconds": 0.0,
        }
    )

    for trace in traces:
        if not isinstance(trace, dict):
            continue
        run_count += 1
        summary = dict(trace.get("summary", {}) or {})
        total_duration_seconds += float(summary.get("total_duration_seconds", 0.0) or 0.0)
        if summary.get("error_stage"):
            failed_run_count += 1

        for stage_name in list(trace.get("stage_order", []) or []):
            normalized = str(stage_name).strip()
            if normalized and normalized not in observed_stage_order:
                observed_stage_order.append(normalized)

        for record in list(trace.get("stages", []) or []):
            if not isinstance(record, dict):
                continue
            stage_name = str(record.get("name", "")).strip()
            if not stage_name:
                continue
            bucket = stage_summary[stage_name]
            bucket["count"] += 1
            bucket["total_duration_seconds"] += float(record.get("duration_seconds", 0.0) or 0.0)
            status = str(record.get("status", "")).strip().lower()
            if status == "ok":
                bucket["ok_count"] += 1
            elif status == "error":
                bucket["error_count"] += 1
            elif status == "skipped":
                bucket["skipped_count"] += 1

    normalized_stage_summary = {}
    for stage_name, bucket in stage_summary.items():
        count = int(bucket["count"])
        total_stage_duration = float(bucket["total_duration_seconds"])
        normalized_stage_summary[stage_name] = {
            "count": count,
            "ok_count": int(bucket["ok_count"]),
            "error_count": int(bucket["error_count"]),
            "skipped_count": int(bucket["skipped_count"]),
            "avg_duration_seconds": 0.0 if count == 0 else round(total_stage_duration / count, 6),
            "total_duration_seconds": round(total_stage_duration, 6),
        }

    return {
        "run_count": run_count,
        "failed_run_count": failed_run_count,
        "avg_total_duration_seconds": 0.0 if run_count == 0 else round(total_duration_seconds / run_count, 6),
        "stage_order": observed_stage_order,
        "stage_summary": dict(sorted(normalized_stage_summary.items())),
    }
