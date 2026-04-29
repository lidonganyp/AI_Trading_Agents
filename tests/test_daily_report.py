import unittest

from tradingagents.portfolio import AccountState, Fill
from tradingagents.reporting import build_daily_report
from tradingagents.signals import OrderSide, Signal, SignalRating
from tradingagents.sim import ExecutionResult, SimulationStepResult


class DailyReportTests(unittest.TestCase):
    def test_build_daily_report_includes_summary_holdings_and_executions(self):
        account = AccountState(cash=10_000.0)
        account.apply_fill(
            Fill(
                ticker="NVDA",
                side=OrderSide.BUY,
                quantity=2,
                price=100.0,
                timestamp="2026-03-27T09:30:00Z",
            )
        )
        account.mark_to_market({"NVDA": 105.0}, as_of="2026-03-27")
        account.apply_fill(
            Fill(
                ticker="SH",
                side=OrderSide.BUY,
                quantity=1,
                price=50.0,
                timestamp="2026-03-27T09:31:00Z",
            )
        )
        account.mark_to_market({"SH": 51.0}, as_of="2026-03-27")

        step_result = SimulationStepResult(
            trade_date="2026-03-27",
            signal_count=1,
            target_count=1,
            intent_count=1,
            execution_count=1,
            nav=account.nav,
        )
        signal = Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.8)
        execution_results = [
            ExecutionResult(
                order=__import__("tradingagents.portfolio", fromlist=["Order"]).Order(
                    ticker="NVDA",
                    side=OrderSide.BUY,
                    quantity=2,
                    created_at="2026-03-27T09:30:00Z",
                    signal=signal,
                ),
                fill=Fill(
                    ticker="NVDA",
                    side=OrderSide.BUY,
                    quantity=2,
                    price=100.0,
                    timestamp="2026-03-27T09:30:00Z",
                ),
            )
            ,
            ExecutionResult(
                order=__import__("tradingagents.portfolio", fromlist=["Order"]).Order(
                    ticker="SH",
                    side=OrderSide.BUY,
                    quantity=1,
                    created_at="2026-03-27T09:31:00Z",
                    signal=Signal(
                        ticker="SH",
                        rating=SignalRating.BUY,
                        confidence=0.7,
                        metadata={"source": "inverse_etf_hedge"},
                    ),
                ),
                fill=Fill(
                    ticker="SH",
                    side=OrderSide.BUY,
                    quantity=1,
                    price=50.0,
                    timestamp="2026-03-27T09:31:00Z",
                ),
            ),
        ]

        report = build_daily_report(
            "2026-03-27",
            account,
            step_result,
            execution_results,
            accounting_summary={
                "opening_nav": 10000.0,
                "closing_nav": account.nav,
                "account_nav_return": 0.0251,
                "after_cost_return": 0.0251,
                "benchmark_return": 0.01,
                "excess_return": 0.0151,
                "realized_pnl_period": 0.0,
                "unrealized_pnl_ending": account.unrealized_pnl,
                "fees_paid_period": account.fees_paid,
                "executed_notional": 250.0,
                "weighted_avg_slippage_bps": 0.0,
            },
        )

        self.assertIn("# Paper Trading Report: 2026-03-27", report)
        self.assertIn("## Summary", report)
        self.assertIn("## Accounting Truth", report)
        self.assertIn("## Holdings", report)
        self.assertIn("## Executions", report)
        self.assertIn("## Hedge", report)
        self.assertIn("Opening NAV", report)
        self.assertIn("Excess Return", report)
        self.assertIn("Hedge Market Value", report)
        self.assertIn("SH", report)
        self.assertIn("NVDA", report)


if __name__ == "__main__":
    unittest.main()
