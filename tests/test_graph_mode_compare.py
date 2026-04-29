import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from cli.paper_ops import run_live_path_regression
from tradingagents.experiments import GraphModeComparator
from tradingagents.signals import Signal, SignalRating


class _FakeGraph:
    def __init__(self, signal: Signal | None = None, error: Exception | None = None):
        self._signal = signal
        self._error = error

    def propagate_with_signal(self, ticker, trade_date):
        if self._error is not None:
            raise self._error
        return {}, self._signal


class GraphModeCompareTests(unittest.TestCase):
    def test_compare_reports_agreement_metrics(self):
        comparator = GraphModeComparator(
            full_graph_factory=lambda: _FakeGraph(
                Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.8)
            ),
            fast_graph_factory=lambda: _FakeGraph(
                Signal(ticker="NVDA", rating=SignalRating.OVERWEIGHT, confidence=0.7)
            ),
        )

        comparison = comparator.compare(tickers=["NVDA"], trade_dates=["2026-03-27"])

        self.assertEqual(comparison.summary.total_cases, 1)
        self.assertEqual(comparison.summary.comparable_cases, 1)
        self.assertEqual(comparison.summary.exact_rating_agreement_rate, 0.0)
        self.assertEqual(comparison.summary.direction_agreement_rate, 1.0)

    def test_compare_counts_errors(self):
        comparator = GraphModeComparator(
            full_graph_factory=lambda: _FakeGraph(error=RuntimeError("boom")),
            fast_graph_factory=lambda: _FakeGraph(
                Signal(ticker="NVDA", rating=SignalRating.HOLD, confidence=0.6)
            ),
        )

        comparison = comparator.compare(tickers=["NVDA"], trade_dates=["2026-03-27"])

        self.assertEqual(comparison.summary.full_errors, 1)
        self.assertEqual(comparison.summary.fast_errors, 0)
        self.assertEqual(comparison.summary.comparable_cases, 0)

    def test_compare_counts_timeout_messages(self):
        comparator = GraphModeComparator(
            full_graph_factory=lambda: _FakeGraph(error=TimeoutError("Request timed out.")),
            fast_graph_factory=lambda: _FakeGraph(error=TimeoutError("Mode comparison exceeded 120 seconds.")),
        )

        comparison = comparator.compare(tickers=["NVDA"], trade_dates=["2026-03-27"])

        self.assertEqual(comparison.summary.full_timeouts, 1)
        self.assertEqual(comparison.summary.fast_timeouts, 1)

    def test_compare_normalizes_token_invalidated_errors(self):
        comparator = GraphModeComparator(
            full_graph_factory=lambda: _FakeGraph(
                error=RuntimeError("Error code: 500 - token_invalidated")
            ),
            fast_graph_factory=lambda: _FakeGraph(
                Signal(ticker="NVDA", rating=SignalRating.HOLD, confidence=0.6)
            ),
        )

        comparison = comparator.compare(tickers=["NVDA"], trade_dates=["2026-03-27"])

        self.assertEqual(
            comparison.full_results[0].error,
            "Gateway authentication failed (token_invalidated). "
            "Refresh OPENAI_API_KEY or the configured gateway credentials.",
        )

    def test_compare_retries_retryable_gateway_errors(self):
        calls = {"count": 0}

        class _RetryGraph:
            def propagate_with_signal(self, ticker, trade_date):
                calls["count"] += 1
                if calls["count"] < 3:
                    raise RuntimeError("Error code: 500 - 没有可用token")
                return {}, Signal(ticker=ticker, rating=SignalRating.BUY, confidence=0.8)

        comparator = GraphModeComparator(
            full_graph_factory=lambda: _RetryGraph(),
            fast_graph_factory=lambda: _FakeGraph(
                Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.8)
            ),
            transient_error_retries=2,
            retry_backoff_seconds=0,
        )

        with patch("tradingagents.experiments.graph_mode_compare.time.sleep", return_value=None):
            comparison = comparator.compare(tickers=["NVDA"], trade_dates=["2026-03-27"])

        self.assertEqual(calls["count"], 3)
        self.assertIsNone(comparison.full_results[0].error)
        self.assertEqual(comparison.summary.comparable_cases, 1)

    def test_compare_does_not_retry_nonretryable_errors(self):
        calls = {"count": 0}

        class _FailGraph:
            def propagate_with_signal(self, ticker, trade_date):
                calls["count"] += 1
                raise RuntimeError("boom")

        comparator = GraphModeComparator(
            full_graph_factory=lambda: _FailGraph(),
            fast_graph_factory=lambda: _FakeGraph(
                Signal(ticker="NVDA", rating=SignalRating.HOLD, confidence=0.6)
            ),
            transient_error_retries=2,
            retry_backoff_seconds=0,
        )

        with patch("tradingagents.experiments.graph_mode_compare.time.sleep", return_value=None):
            comparison = comparator.compare(tickers=["NVDA"], trade_dates=["2026-03-27"])

        self.assertEqual(calls["count"], 1)
        self.assertEqual(comparison.full_results[0].error, "boom")

    def test_compare_runs_preflight_once_and_short_circuits_modes(self):
        calls = {"count": 0}

        def preflight():
            calls["count"] += 1
            raise RuntimeError("token_invalidated")

        comparator = GraphModeComparator(
            full_graph_factory=lambda: _FakeGraph(
                Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.8)
            ),
            fast_graph_factory=lambda: _FakeGraph(
                Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.8)
            ),
            preflight_check=preflight,
        )

        comparison = comparator.compare(tickers=["NVDA"], trade_dates=["2026-03-27"])

        self.assertEqual(calls["count"], 1)
        self.assertIsNone(comparison.full_results[0].signal)
        self.assertIsNone(comparison.fast_results[0].signal)
        self.assertEqual(comparison.summary.full_errors, 1)
        self.assertEqual(comparison.summary.fast_errors, 1)

    def test_compare_reuses_graph_instances_within_compare_call(self):
        calls = {"full": 0, "fast": 0}

        def make_graph(kind, rating):
            calls[kind] += 1
            return _FakeGraph(
                Signal(ticker="NVDA", rating=rating, confidence=0.8)
            )

        comparator = GraphModeComparator(
            full_graph_factory=lambda: make_graph("full", SignalRating.BUY),
            fast_graph_factory=lambda: make_graph("fast", SignalRating.BUY),
        )

        comparison = comparator.compare(
            tickers=["NVDA", "MSFT"],
            trade_dates=["2026-03-27"],
        )

        self.assertEqual(calls["full"], 1)
        self.assertEqual(calls["fast"], 1)
        self.assertEqual(comparison.summary.total_cases, 2)

    def test_compare_handles_graph_factory_initialization_errors_per_mode(self):
        comparator = GraphModeComparator(
            full_graph_factory=lambda: (_ for _ in ()).throw(RuntimeError("full init failed")),
            fast_graph_factory=lambda: _FakeGraph(
                Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.8)
            ),
        )

        comparison = comparator.compare(tickers=["NVDA"], trade_dates=["2026-03-27"])

        self.assertEqual(comparison.full_results[0].error, "full init failed")
        self.assertEqual(comparison.summary.full_errors, 1)

    def test_run_live_path_regression_writes_named_payload(self):
        comparison = type(
            "_Comparison",
            (),
            {
                "full_results": [
                    type(
                        "_Result",
                        (),
                        {
                            "to_dict": lambda self: {"ticker": "NVDA", "mode": "reference"},
                        },
                    )()
                ],
                "fast_results": [
                    type(
                        "_Result",
                        (),
                        {
                            "to_dict": lambda self: {"ticker": "NVDA", "mode": "optimized"},
                        },
                    )()
                ],
                "summary": type(
                    "_Summary",
                    (),
                    {"to_dict": lambda self: {"total_cases": 1, "comparable_cases": 1}},
                )(),
            },
        )()

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch(
                "tradingagents.experiments.GraphModeComparator",
                return_value=type(
                    "_Comparator",
                    (),
                    {"compare": lambda self, tickers, trade_dates: comparison},
                )(),
            ), patch(
                "cli.paper_ops.validate_runtime_gateway_auth",
                return_value=None,
            ):
                result = run_live_path_regression(
                    tickers=["NVDA"],
                    trade_date="2026-03-29",
                    selected_analysts=["market"],
                    output_dir=Path(temp_dir),
                )
                payload = __import__("json").loads(Path(result["output_path"]).read_text(encoding="utf-8"))

        self.assertEqual(payload["reference_mode_name"], "strict_live_reference")
        self.assertEqual(payload["optimized_mode_name"], "optimized_live")


if __name__ == "__main__":
    unittest.main()
