import unittest

from tradingagents.backtest import (
    compare_to_benchmark,
    compute_performance_summary,
    segment_performance_by_regime,
    stress_transaction_costs,
)


class BacktestAnalyticsTests(unittest.TestCase):
    def setUp(self):
        self.strategy_curve = [
            {"snapshot_date": "2026-03-24", "nav": 100.0},
            {"snapshot_date": "2026-03-25", "nav": 102.0},
            {"snapshot_date": "2026-03-26", "nav": 101.0},
            {"snapshot_date": "2026-03-27", "nav": 105.0},
        ]
        self.benchmark_curve = [
            {"snapshot_date": "2026-03-24", "close": 100.0},
            {"snapshot_date": "2026-03-25", "close": 101.0},
            {"snapshot_date": "2026-03-26", "close": 100.5},
            {"snapshot_date": "2026-03-27", "close": 103.0},
        ]

    def test_compare_to_benchmark_aligns_and_computes_excess_returns(self):
        comparison = compare_to_benchmark(self.strategy_curve, self.benchmark_curve)

        self.assertEqual(len(comparison), 4)
        self.assertIn("excess_return", comparison.columns)
        self.assertAlmostEqual(comparison["excess_return"].iloc[1], 0.02 - 0.01)

    def test_compute_performance_summary_returns_benchmark_metrics(self):
        summary = compute_performance_summary(self.strategy_curve, self.benchmark_curve)

        self.assertEqual(summary.start_date, "2026-03-24")
        self.assertEqual(summary.end_date, "2026-03-27")
        self.assertGreater(summary.total_return, 0)
        self.assertIsNotNone(summary.benchmark_total_return)
        self.assertIsNotNone(summary.excess_total_return)

    def test_segment_performance_by_regime_returns_named_summaries(self):
        summaries = segment_performance_by_regime(
            self.strategy_curve,
            self.benchmark_curve,
            short_window=2,
            long_window=3,
        )

        self.assertIn("bull", summaries)
        self.assertIn("high_volatility", summaries)

    def test_stress_transaction_costs_adjusts_nav_curve(self):
        stressed = stress_transaction_costs(
            self.strategy_curve,
            [
                {"snapshot_date": "2026-03-25", "notional": 1000.0},
                {"snapshot_date": "2026-03-27", "notional": 500.0},
            ],
            extra_slippage_bps=10,
            extra_fee_per_trade=1.0,
        )

        self.assertIn("stressed_nav", stressed.columns)
        self.assertLess(stressed["stressed_nav"].iloc[-1], stressed["nav"].iloc[-1])


if __name__ == "__main__":
    unittest.main()
