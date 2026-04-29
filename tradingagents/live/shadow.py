from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tradingagents.signals import EntryTiming, OrderIntent, OrderSide


@dataclass(frozen=True)
class ShadowOrderProposal:
    ticker: str
    side: OrderSide
    quantity_hint: float
    target_weight: float
    entry_timing: EntryTiming
    generated_at: str
    expected_price: float
    signal_metadata: dict[str, Any]


@dataclass(frozen=True)
class DriftRecord:
    ticker: str
    side: OrderSide
    measured_at: str
    expected_price: float
    observed_price: float
    raw_drift_bps: float
    adverse_drift_bps: float
    generated_at: str | None = None


class ShadowLiveMonitor:
    """Generate shadow order proposals and compare them to observed market prices."""

    def generate_proposals(
        self,
        intents: list[OrderIntent],
        reference_prices: dict[str, Any],
        *,
        generated_at: str,
    ) -> list[ShadowOrderProposal]:
        proposals: list[ShadowOrderProposal] = []
        for intent in intents:
            expected_price = self._resolve_price(intent.entry_timing, intent.ticker, reference_prices)
            if expected_price is None:
                continue
            proposals.append(
                ShadowOrderProposal(
                    ticker=intent.ticker,
                    side=intent.side,
                    quantity_hint=float(intent.quantity_hint or 0.0),
                    target_weight=float(intent.target_weight),
                    entry_timing=intent.entry_timing,
                    generated_at=generated_at,
                    expected_price=expected_price,
                    signal_metadata=dict(intent.signal.metadata),
                )
            )
        return proposals

    def measure_drift(
        self,
        proposals: list[ShadowOrderProposal],
        observed_prices: dict[str, Any],
        *,
        measured_at: str,
    ) -> list[DriftRecord]:
        drifts: list[DriftRecord] = []
        for proposal in proposals:
            observed_price = self._resolve_price(proposal.entry_timing, proposal.ticker, observed_prices)
            if observed_price is None or proposal.expected_price <= 0:
                continue
            raw_drift_bps = ((observed_price / proposal.expected_price) - 1.0) * 10000.0
            adverse_drift_bps = raw_drift_bps if proposal.side == OrderSide.BUY else -raw_drift_bps
            drifts.append(
                DriftRecord(
                    ticker=proposal.ticker,
                    side=proposal.side,
                    measured_at=measured_at,
                    expected_price=proposal.expected_price,
                    observed_price=observed_price,
                    raw_drift_bps=raw_drift_bps,
                    adverse_drift_bps=adverse_drift_bps,
                    generated_at=proposal.generated_at,
                )
            )
        return drifts

    @staticmethod
    def _resolve_price(entry_timing: EntryTiming, ticker: str, price_map: dict[str, Any]) -> float | None:
        payload = price_map.get(ticker)
        if payload is None:
            return None
        if isinstance(payload, (int, float)):
            return float(payload)
        if not isinstance(payload, dict):
            return None

        if entry_timing == EntryTiming.NEXT_OPEN:
            candidate = payload.get("open")
        elif entry_timing == EntryTiming.NEXT_CLOSE:
            candidate = payload.get("close")
        else:
            candidate = payload.get("close") or payload.get("open")
        return None if candidate is None else float(candidate)
