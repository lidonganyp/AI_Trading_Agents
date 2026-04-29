from __future__ import annotations

from typing import TYPE_CHECKING

from tradingagents.portfolio import AccountState

if TYPE_CHECKING:
    from tradingagents.sim.broker import ExecutionResult
    from tradingagents.sim.runner import SimulationStepResult


def build_daily_accounting_summary(
    *,
    opening_nav: float,
    opening_cash: float,
    opening_realized_pnl: float,
    opening_fees_paid: float,
    account: AccountState,
    execution_results: list["ExecutionResult"],
    benchmark_return: float | None = None,
) -> dict[str, float | None]:
    fills = [
        result.fill
        for result in list(execution_results or [])
        if getattr(result, "fill", None) is not None
    ]
    executed_notional = sum(float(fill.price) * float(fill.quantity) for fill in fills)
    slippage_numerator = sum(
        float(fill.price) * float(fill.quantity) * float(fill.slippage_bps)
        for fill in fills
    )
    closing_nav = float(account.nav)
    account_nav_return = None
    if float(opening_nav) > 0:
        account_nav_return = (closing_nav / float(opening_nav)) - 1.0
    return {
        "opening_nav": round(float(opening_nav), 6),
        "closing_nav": round(closing_nav, 6),
        "account_nav_return": (
            None if account_nav_return is None else round(float(account_nav_return), 6)
        ),
        "after_cost_return": (
            None if account_nav_return is None else round(float(account_nav_return), 6)
        ),
        "benchmark_return": (
            None if benchmark_return is None else round(float(benchmark_return), 6)
        ),
        "excess_return": (
            None
            if benchmark_return is None or account_nav_return is None
            else round(float(account_nav_return) - float(benchmark_return), 6)
        ),
        "opening_cash": round(float(opening_cash), 6),
        "closing_cash": round(float(account.cash), 6),
        "ending_market_value": round(float(account.market_value), 6),
        "realized_pnl_period": round(
            float(account.realized_pnl) - float(opening_realized_pnl),
            6,
        ),
        "realized_pnl_total": round(float(account.realized_pnl), 6),
        "unrealized_pnl_ending": round(float(account.unrealized_pnl), 6),
        "fees_paid_period": round(
            float(account.fees_paid) - float(opening_fees_paid),
            6,
        ),
        "fees_paid_total": round(float(account.fees_paid), 6),
        "executed_notional": round(float(executed_notional), 6),
        "weighted_avg_slippage_bps": round(
            0.0 if executed_notional <= 0 else float(slippage_numerator) / float(executed_notional),
            6,
        ),
    }


def build_daily_report(
    trade_date: str,
    account: AccountState,
    step_result: "SimulationStepResult",
    execution_results: list["ExecutionResult"],
    *,
    accounting_summary: dict[str, float | None] | None = None,
) -> str:
    hedge_tickers = {"SH", "SDS", "SPXU", "PSQ", "QID", "SQQQ", "DOG", "RWM", "TWM", "SOXS", "FAZ"}
    hedge_positions = [
        (ticker, position)
        for ticker, position in sorted(account.positions.items())
        if ticker in hedge_tickers
    ]
    hedge_executions = [
        result
        for result in execution_results
        if result.fill is not None
        and (
            str(((result.order.signal.metadata if result.order.signal is not None else {}).get("source", ""))).strip().lower()
            == "inverse_etf_hedge"
            or result.fill.ticker in hedge_tickers
        )
    ]
    hedge_market_value = sum(position.market_value for _, position in hedge_positions)
    accounting_summary = dict(accounting_summary or {})

    lines = [
        f"# Paper Trading Report: {trade_date}",
        "",
        "## Summary",
        f"- Signals processed: {step_result.signal_count}",
        f"- Targets generated: {step_result.target_count}",
        f"- Order intents: {step_result.intent_count}",
        f"- Executions: {step_result.execution_count}",
        f"- Cash: {account.cash:.2f}",
        f"- Market Value: {account.market_value:.2f}",
        f"- NAV: {account.nav:.2f}",
        f"- Realized PnL: {account.realized_pnl:.2f}",
        f"- Unrealized PnL: {account.unrealized_pnl:.2f}",
        f"- Fees Paid: {account.fees_paid:.2f}",
        f"- Hedge Market Value: {hedge_market_value:.2f}",
        f"- Hedge Position Count: {len(hedge_positions)}",
        f"- Hedge Executions: {len(hedge_executions)}",
        "",
        "## Accounting Truth",
        f"- Opening NAV: {accounting_summary.get('opening_nav')}",
        f"- Closing NAV: {accounting_summary.get('closing_nav')}",
        f"- Account NAV Return: {accounting_summary.get('account_nav_return')}",
        f"- After-Cost Return: {accounting_summary.get('after_cost_return')}",
        f"- Benchmark Return: {accounting_summary.get('benchmark_return')}",
        f"- Excess Return: {accounting_summary.get('excess_return')}",
        f"- Realized PnL This Period: {accounting_summary.get('realized_pnl_period')}",
        f"- Ending Unrealized PnL: {accounting_summary.get('unrealized_pnl_ending')}",
        f"- Fees This Period: {accounting_summary.get('fees_paid_period')}",
        f"- Executed Notional: {accounting_summary.get('executed_notional')}",
        f"- Weighted Avg Slippage Bps: {accounting_summary.get('weighted_avg_slippage_bps')}",
        "",
        "## Holdings",
    ]

    if account.positions:
        for ticker, position in sorted(account.positions.items()):
            last_price = "N/A" if position.last_price is None else f"{position.last_price:.2f}"
            lines.append(
                f"- {ticker}: qty={position.quantity:.4f}, avg_cost={position.average_cost:.2f}, "
                f"last_price={last_price}, holding_days={position.holding_days}"
            )
    else:
        lines.append("- No open positions")

    lines.extend(["", "## Executions"])
    if execution_results:
        for result in execution_results:
            if result.fill is None:
                lines.append(
                    f"- {result.order.ticker} {result.order.side.value}: rejected ({result.reason})"
                )
                continue

            fill = result.fill
            lines.append(
                f"- {fill.ticker} {fill.side.value}: qty={fill.quantity:.4f}, price={fill.price:.4f}, "
                f"fees={fill.fees:.4f}, slippage_bps={fill.slippage_bps}"
            )
    else:
        lines.append("- No executions")

    lines.extend(["", "## Hedge"])
    if hedge_positions:
        for ticker, position in hedge_positions:
            last_price = "N/A" if position.last_price is None else f"{position.last_price:.2f}"
            lines.append(
                f"- {ticker}: qty={position.quantity:.4f}, market_value={position.market_value:.2f}, last_price={last_price}"
            )
    else:
        lines.append("- No hedge positions")

    return "\n".join(lines) + "\n"
