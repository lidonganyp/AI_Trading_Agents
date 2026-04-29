from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from .shadow import DriftRecord


@dataclass(frozen=True)
class DriftSummary:
    count: int
    mean_adverse_drift_bps: float
    median_adverse_drift_bps: float
    worst_adverse_drift_bps: float


@dataclass(frozen=True)
class SnapshotDifference:
    cash_diff: float
    market_value_diff: float
    nav_diff: float
    realized_pnl_diff: float
    unrealized_pnl_diff: float
    fees_paid_diff: float


@dataclass(frozen=True)
class PositionDifference:
    ticker: str
    quantity_diff: float
    average_cost_diff: float
    last_price_diff: float


def summarize_drift(records: list[DriftRecord]) -> DriftSummary:
    if not records:
        return DriftSummary(
            count=0,
            mean_adverse_drift_bps=0.0,
            median_adverse_drift_bps=0.0,
            worst_adverse_drift_bps=0.0,
        )

    adverse = sorted(record.adverse_drift_bps for record in records)
    midpoint = len(adverse) // 2
    if len(adverse) % 2 == 0:
        median = (adverse[midpoint - 1] + adverse[midpoint]) / 2.0
    else:
        median = adverse[midpoint]

    return DriftSummary(
        count=len(adverse),
        mean_adverse_drift_bps=float(mean(adverse)),
        median_adverse_drift_bps=float(median),
        worst_adverse_drift_bps=float(max(adverse)),
    )


def compare_account_snapshots(paper_snapshot: dict, live_snapshot: dict) -> SnapshotDifference:
    return SnapshotDifference(
        cash_diff=float(live_snapshot.get("cash", 0.0)) - float(paper_snapshot.get("cash", 0.0)),
        market_value_diff=float(live_snapshot.get("market_value", 0.0)) - float(paper_snapshot.get("market_value", 0.0)),
        nav_diff=float(live_snapshot.get("nav", 0.0)) - float(paper_snapshot.get("nav", 0.0)),
        realized_pnl_diff=float(live_snapshot.get("realized_pnl", 0.0)) - float(paper_snapshot.get("realized_pnl", 0.0)),
        unrealized_pnl_diff=float(live_snapshot.get("unrealized_pnl", 0.0)) - float(paper_snapshot.get("unrealized_pnl", 0.0)),
        fees_paid_diff=float(live_snapshot.get("fees_paid", 0.0)) - float(paper_snapshot.get("fees_paid", 0.0)),
    )


def compare_positions(
    paper_positions: list[dict],
    live_positions: list[dict],
) -> list[PositionDifference]:
    paper_map = {position["ticker"].upper(): position for position in paper_positions}
    live_map = {position["ticker"].upper(): position for position in live_positions}
    all_tickers = sorted(set(paper_map) | set(live_map))

    differences: list[PositionDifference] = []
    for ticker in all_tickers:
        paper = paper_map.get(ticker, {})
        live = live_map.get(ticker, {})
        differences.append(
            PositionDifference(
                ticker=ticker,
                quantity_diff=float(live.get("quantity", 0.0)) - float(paper.get("quantity", 0.0)),
                average_cost_diff=float(live.get("average_cost", 0.0)) - float(paper.get("average_cost", 0.0)),
                last_price_diff=float(live.get("last_price", 0.0) or 0.0) - float(paper.get("last_price", 0.0) or 0.0),
            )
        )
    return differences
