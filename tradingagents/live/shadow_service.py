from __future__ import annotations

from dataclasses import dataclass

from tradingagents.live.market_data import LiveMarketDataFeed
from tradingagents.live.shadow import DriftRecord, ShadowLiveMonitor, ShadowOrderProposal
from tradingagents.sim.notifier import ConsoleNotifier, Notifier
from tradingagents.storage import ShadowStore


@dataclass(frozen=True)
class ShadowLiveRunResult:
    generated_at: str
    proposal_count: int
    drift_count: int


class ShadowLiveService:
    """Orchestrate one shadow-live cycle without placing any real orders."""

    def __init__(
        self,
        *,
        market_data_feed: LiveMarketDataFeed,
        monitor: ShadowLiveMonitor,
        shadow_store: ShadowStore,
        notifier: Notifier | None = None,
    ) -> None:
        self.market_data_feed = market_data_feed
        self.monitor = monitor
        self.shadow_store = shadow_store
        self.notifier = notifier or ConsoleNotifier()

    def run_cycle(
        self,
        *,
        intents: list,
        tickers: list[str],
        generated_at: str,
        measured_at: str | None = None,
    ) -> tuple[ShadowLiveRunResult, list[ShadowOrderProposal], list[DriftRecord]]:
        self.notifier.info(f"Starting shadow-live cycle at {generated_at}.")
        quotes = self.market_data_feed.get_quotes(tickers)
        price_map = {
            ticker: {
                "open": quote.get("open") if quote.get("open") is not None else quote.get("price"),
                "close": quote.get("price"),
            }
            for ticker, quote in quotes.items()
        }

        proposals = self.monitor.generate_proposals(
            intents,
            price_map,
            generated_at=generated_at,
        )
        self.shadow_store.write_proposals(proposals)

        drift_records: list[DriftRecord] = []
        if measured_at is not None:
            observed_quotes = self.market_data_feed.get_quotes(tickers)
            observed_map = {
                ticker: {
                    "open": quote.get("open") if quote.get("open") is not None else quote.get("price"),
                    "close": quote.get("price"),
                }
                for ticker, quote in observed_quotes.items()
            }
            drift_records = self.monitor.measure_drift(
                proposals,
                observed_map,
                measured_at=measured_at,
            )
            self.shadow_store.write_drifts(drift_records)

        self.notifier.success(
            f"Completed shadow-live cycle: proposals={len(proposals)}, drifts={len(drift_records)}"
        )
        return (
            ShadowLiveRunResult(
                generated_at=generated_at,
                proposal_count=len(proposals),
                drift_count=len(drift_records),
            ),
            proposals,
            drift_records,
        )

    def capture_proposals(
        self,
        *,
        intents: list,
        tickers: list[str],
        generated_at: str,
    ) -> tuple[ShadowLiveRunResult, list[ShadowOrderProposal]]:
        self.notifier.info(f"Capturing shadow proposals at {generated_at}.")
        quotes = self.market_data_feed.get_quotes(tickers)
        price_map = {
            ticker: {
                "open": quote.get("open") if quote.get("open") is not None else quote.get("price"),
                "close": quote.get("price"),
            }
            for ticker, quote in quotes.items()
        }
        proposals = self.monitor.generate_proposals(
            intents,
            price_map,
            generated_at=generated_at,
        )
        self.shadow_store.write_proposals(proposals)
        self.notifier.success(f"Captured {len(proposals)} shadow proposals.")
        return (
            ShadowLiveRunResult(
                generated_at=generated_at,
                proposal_count=len(proposals),
                drift_count=0,
            ),
            proposals,
        )

    def measure_saved_drifts(
        self,
        *,
        generated_at: str,
        tickers: list[str],
        measured_at: str,
    ) -> list[DriftRecord]:
        saved = self.shadow_store.load_proposals_for_generated_at(generated_at)
        proposals = [
            ShadowOrderProposal(
                ticker=item["ticker"],
                side=__import__("tradingagents.signals", fromlist=["OrderSide"]).OrderSide(item["side"]),
                quantity_hint=float(item["quantity_hint"]),
                target_weight=float(item["target_weight"]),
                entry_timing=__import__("tradingagents.signals", fromlist=["EntryTiming"]).EntryTiming(item["entry_timing"]),
                generated_at=item["generated_at"],
                expected_price=float(item["expected_price"]),
                signal_metadata={},
            )
            for item in saved
        ]
        observed_quotes = self.market_data_feed.get_quotes(tickers)
        observed_map = {
            ticker: {
                "open": quote.get("open") if quote.get("open") is not None else quote.get("price"),
                "close": quote.get("price"),
            }
            for ticker, quote in observed_quotes.items()
        }
        drifts = self.monitor.measure_drift(
            proposals,
            observed_map,
            measured_at=measured_at,
        )
        self.shadow_store.write_drifts(drifts)
        return drifts
