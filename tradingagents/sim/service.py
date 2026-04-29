from __future__ import annotations

import copy
from dataclasses import dataclass, field
import os

from tradingagents.reporting import build_daily_accounting_summary, build_daily_report
from tradingagents.sim.config import PaperTradingConfig
from tradingagents.sim.notifier import ConsoleNotifier, Notifier
from tradingagents.sim.runner import TradingSimulationRunner
from tradingagents.sim.state_store import RunStateStore


@dataclass(frozen=True)
class PaperTradingServiceResult:
    trade_date: str
    executed: bool
    report_path: str | None
    nav: float | None = None
    skipped_reason: str | None = None
    signal_count: int = 0
    target_count: int = 0
    intent_count: int = 0
    execution_count: int = 0
    total_executed_notional: float = 0.0
    total_fees: float = 0.0
    execution_records: list[dict[str, object]] = field(default_factory=list)
    accounting_summary: dict[str, object] = field(default_factory=dict)


def _execution_records_for_trade_date(
    trade_date: str,
    execution_results,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for item in list(execution_results or []):
        fill = getattr(item, "fill", None)
        if fill is None:
            continue
        notional = float(fill.price) * float(fill.quantity)
        records.append(
            {
                "snapshot_date": trade_date,
                "ticker": fill.ticker,
                "side": fill.side.value,
                "quantity": float(fill.quantity),
                "price": float(fill.price),
                "notional": float(notional),
                "fees": float(fill.fees),
                "slippage_bps": int(fill.slippage_bps),
                "signal_id": (fill.metadata or {}).get("signal_id"),
            }
        )
    return records


class PaperTradingService:
    """Orchestrate one-day paper trading runs with reporting and recovery guards."""

    def __init__(
        self,
        config: PaperTradingConfig,
        *,
        runner: TradingSimulationRunner,
        reports_dir: str,
        state_store: RunStateStore,
        notifier: Notifier | None = None,
    ) -> None:
        self.config = config
        self.runner = runner
        self.reports_dir = reports_dir
        self.state_store = state_store
        self.notifier = notifier or ConsoleNotifier()
        os.makedirs(self.reports_dir, exist_ok=True)

    def run_day(
        self,
        trade_date: str,
        *,
        signal_provider,
        decision_price_provider,
        execution_price_provider,
        allow_rerun: bool = False,
        timestamp_provider=None,
        precomputed_targets=None,
        precomputed_intents=None,
        benchmark_return: float | None = None,
    ) -> PaperTradingServiceResult:
        if self.state_store.has_completed(trade_date) and not allow_rerun:
            message = f"Skipping {trade_date}: already completed."
            self.notifier.info(message)
            return PaperTradingServiceResult(
                trade_date=trade_date,
                executed=False,
                report_path=None,
                skipped_reason="already_completed",
            )

        self.notifier.info(f"Running paper trading day {trade_date} for {self.config.name}.")
        pre_run_account = copy.deepcopy(self.runner.account)
        previous_snapshot = None
        if getattr(self.runner, "snapshot_store", None) is not None:
            previous_snapshot = self.runner.snapshot_store.load_account_state(trade_date)
        try:
            step_result, execution_results = self.runner.run_day(
                trade_date,
                signal_provider=signal_provider,
                decision_price_provider=decision_price_provider,
                execution_price_provider=execution_price_provider,
                timestamp_provider=timestamp_provider,
                precomputed_targets=precomputed_targets,
                precomputed_intents=precomputed_intents,
            )
            accounting_summary = build_daily_accounting_summary(
                opening_nav=float(pre_run_account.nav),
                opening_cash=float(pre_run_account.cash),
                opening_realized_pnl=float(pre_run_account.realized_pnl),
                opening_fees_paid=float(pre_run_account.fees_paid),
                account=self.runner.account,
                execution_results=execution_results,
                benchmark_return=benchmark_return,
            )

            report_text = build_daily_report(
                trade_date,
                self.runner.account,
                step_result,
                execution_results,
                accounting_summary=accounting_summary,
            )
            report_path = os.path.join(self.reports_dir, f"{trade_date}.md")
            with open(report_path, "w", encoding="utf-8") as handle:
                handle.write(report_text)

            self.state_store.mark_completed(trade_date, report_path=report_path)
            self.notifier.success(
                f"Completed paper trading day {trade_date}. NAV={step_result.nav:.2f}"
            )
            return PaperTradingServiceResult(
                trade_date=trade_date,
                executed=True,
                report_path=report_path,
                nav=step_result.nav,
                signal_count=step_result.signal_count,
                target_count=step_result.target_count,
                intent_count=step_result.intent_count,
                execution_count=step_result.execution_count,
                total_executed_notional=round(
                    sum(
                        float(item["notional"])
                        for item in _execution_records_for_trade_date(
                            trade_date,
                            execution_results,
                        )
                    ),
                    6,
                ),
                total_fees=round(
                    sum(
                        float(item["fees"])
                        for item in _execution_records_for_trade_date(
                            trade_date,
                            execution_results,
                        )
                    ),
                    6,
                ),
                execution_records=_execution_records_for_trade_date(
                    trade_date,
                    execution_results,
                ),
                accounting_summary=accounting_summary,
            )
        except Exception as exc:
            self.runner.account = pre_run_account
            if getattr(self.runner, "snapshot_store", None) is not None:
                if previous_snapshot is None:
                    self.runner.snapshot_store.delete_account_snapshot(trade_date)
                else:
                    self.runner.snapshot_store.write_account_snapshot(
                        trade_date, previous_snapshot
                    )
            message = f"Paper trading day {trade_date} failed: {exc}"
            self.state_store.mark_failed(trade_date, str(exc))
            self.notifier.error(message)
            raise
