import unittest
import time
import tempfile
import threading
from datetime import date
from pathlib import Path
from unittest.mock import patch

from tradingagents.signals import Signal, SignalRating, WatchlistGraphSignalProvider


class _FakeGraph:
    def __init__(self, *, should_fail_for=None):
        self.should_fail_for = should_fail_for or set()

    def propagate_with_signal(self, ticker, trade_date):
        if ticker in self.should_fail_for:
            raise RuntimeError(f"failed for {ticker}")
        return (
            {"ticker": ticker, "trade_date": trade_date},
            Signal(
                ticker=ticker,
                rating=SignalRating.BUY,
                confidence=0.8,
                thesis=f"signal for {ticker}",
            ),
        )


class _FakeGraphWithStateOverrides:
    def propagate_with_signal(self, ticker, trade_date, *, state_overrides=None):
        return (
            {"ticker": ticker, "trade_date": trade_date, "state_overrides": state_overrides},
            Signal(
                ticker=ticker,
                rating=SignalRating.BUY,
                confidence=0.8,
                thesis=f"signal for {ticker}",
                metadata={"state_overrides": dict(state_overrides or {})},
            ),
        )


class _SlowGraphFactory:
    def __init__(self, *, delay: float = 2.0, marker_path: str | None = None):
        self.delay = delay
        self.marker_path = marker_path

    def __call__(self):
        delay = self.delay
        marker_path = self.marker_path

        class _Graph:
            def propagate_with_signal(self_inner, ticker, trade_date):
                time.sleep(delay)
                if marker_path:
                    Path(marker_path).write_text(ticker, encoding="utf-8")
                return (
                    {"ticker": ticker, "trade_date": trade_date},
                    Signal(
                        ticker=ticker,
                        rating=SignalRating.BUY,
                        confidence=0.8,
                    ),
                )

        return _Graph()


class WatchlistGraphSignalProviderTests(unittest.TestCase):
    def test_signals_for_date_batches_multiple_tickers(self):
        provider = WatchlistGraphSignalProvider(
            graph_factory=lambda: _FakeGraph(),
            tickers=["NVDA", "MSFT"],
        )

        result = provider.signals_for_date("2026-03-27")

        self.assertEqual(result.trade_date, "2026-03-27")
        self.assertEqual(len(result.signals), 2)
        self.assertEqual(result.errors, {})
        self.assertEqual(result.primary_signal_count, 2)
        self.assertEqual(result.fallback_signal_count, 0)

    def test_signals_for_date_passes_non_empty_state_overrides(self):
        provider = WatchlistGraphSignalProvider(
            graph_factory=lambda: _FakeGraphWithStateOverrides(),
            tickers=["NVDA"],
            ticker_state_overrides_provider=lambda ticker, trade_date: {
                "portfolio_context": {"ticker": ticker, "trade_date": trade_date}
            },
        )

        result = provider.signals_for_date("2026-03-27")

        self.assertEqual(len(result.signals), 1)
        self.assertEqual(
            result.signals[0].metadata["state_overrides"],
            {"portfolio_context": {"ticker": "NVDA", "trade_date": "2026-03-27"}},
        )

    def test_signals_for_date_collects_errors_when_continue_on_error(self):
        provider = WatchlistGraphSignalProvider(
            graph_factory=lambda: _FakeGraph(should_fail_for={"MSFT"}),
            tickers=["NVDA", "MSFT"],
            continue_on_error=True,
        )

        result = provider.signals_for_date("2026-03-27")

        self.assertEqual(len(result.signals), 1)
        self.assertIn("MSFT", result.errors)
        self.assertGreaterEqual(result.signal_generation_duration_seconds, 0.0)

    def test_signals_for_date_raises_when_continue_on_error_disabled(self):
        provider = WatchlistGraphSignalProvider(
            graph_factory=lambda: _FakeGraph(should_fail_for={"MSFT"}),
            tickers=["NVDA", "MSFT"],
            continue_on_error=False,
        )

        with self.assertRaises(RuntimeError):
            provider.signals_for_date("2026-03-27")

    def test_signals_for_date_records_timeout_error(self):
        class _SlowGraph:
            def propagate_with_signal(self, ticker, trade_date):
                import time

                time.sleep(2)
                return (
                    {"ticker": ticker, "trade_date": trade_date},
                    Signal(
                        ticker=ticker,
                        rating=SignalRating.BUY,
                        confidence=0.8,
                    ),
                )

        provider = WatchlistGraphSignalProvider(
            graph_factory=lambda: _SlowGraph(),
            tickers=["NVDA"],
            continue_on_error=True,
            per_ticker_timeout_seconds=1,
        )

        result = provider.signals_for_date("2026-03-27")

        self.assertEqual(result.signals, [])
        self.assertIn("NVDA", result.errors)

    def test_signals_for_date_records_timeout_error_with_concurrency(self):
        provider = WatchlistGraphSignalProvider(
            graph_factory=_SlowGraphFactory(delay=2.0),
            tickers=["NVDA", "MSFT"],
            continue_on_error=True,
            per_ticker_timeout_seconds=1,
            max_concurrency=2,
        )

        started = time.perf_counter()
        result = provider.signals_for_date("2026-03-27")
        duration = time.perf_counter() - started

        self.assertEqual(result.signals, [])
        self.assertIn("NVDA", result.errors)
        self.assertIn("MSFT", result.errors)
        self.assertLess(duration, 1.6)

    def test_signals_for_date_runs_tickers_concurrently_without_timeout(self):
        class _SlowGraph:
            def propagate_with_signal(self, ticker, trade_date):
                time.sleep(0.25)
                return (
                    {"ticker": ticker, "trade_date": trade_date},
                    Signal(
                        ticker=ticker,
                        rating=SignalRating.BUY,
                        confidence=0.8,
                    ),
                )

        provider = WatchlistGraphSignalProvider(
            graph_factory=lambda: _SlowGraph(),
            tickers=["NVDA", "MSFT"],
            continue_on_error=True,
            per_ticker_timeout_seconds=None,
        )

        started = time.perf_counter()
        result = provider.signals_for_date("2026-03-27")
        duration = time.perf_counter() - started

        self.assertEqual(len(result.signals), 2)
        self.assertLess(duration, 0.45)
        self.assertEqual(result.primary_signal_count, 2)

    def test_signals_for_date_prefetches_snapshots_for_current_date(self):
        with patch(
            "tradingagents.agents.utils.snapshot_tools.prefetch_snapshot_dependencies",
            return_value={
                "enabled": True,
                "task_count": 3,
                "completed_count": 3,
                "error_count": 0,
                "errors": {},
                "duration_seconds": 0.12,
            },
        ) as prefetch:
            provider = WatchlistGraphSignalProvider(
                graph_factory=lambda: _FakeGraph(),
                tickers=["NVDA"],
                snapshot_prefetch_analysts=["market", "news", "fundamentals"],
            )

            result = provider.signals_for_date(date.today().strftime("%Y-%m-%d"))

        prefetch.assert_called_once()
        self.assertTrue(result.snapshot_prefetch_summary["enabled"])
        self.assertEqual(result.snapshot_prefetch_summary["task_count"], 3)
        self.assertEqual(result.snapshot_prefetch_summary["completed_count"], 3)

    def test_signals_for_date_skips_prefetch_for_historical_date(self):
        with patch(
            "tradingagents.agents.utils.snapshot_tools.prefetch_snapshot_dependencies",
            side_effect=AssertionError("prefetch should not be called"),
        ):
            provider = WatchlistGraphSignalProvider(
                graph_factory=lambda: _FakeGraph(),
                tickers=["NVDA"],
                snapshot_prefetch_analysts=["market"],
            )

            result = provider.signals_for_date("2026-03-27")

        self.assertFalse(result.snapshot_prefetch_summary["enabled"])
        self.assertEqual(result.snapshot_prefetch_summary["reason"], "historical_trade_date")

    def test_prefetch_summary_for_current_date_does_not_require_macro_phase1_task(self):
        with patch(
            "tradingagents.agents.utils.snapshot_tools.prefetch_snapshot_dependencies",
            return_value={
                "enabled": True,
                "task_count": 4,
                "completed_count": 4,
                "error_count": 0,
                "errors": {},
                "duration_seconds": 0.2,
                "phase1": {"task_count": 3, "completed_count": 3, "error_count": 0, "errors": {}, "duration_seconds": 0.19},
                "phase2": {"task_count": 1, "completed_count": 1, "error_count": 0, "errors": {}, "duration_seconds": 0.01},
            },
        ):
            provider = WatchlistGraphSignalProvider(
                graph_factory=lambda: _FakeGraph(),
                tickers=["NVDA"],
                snapshot_prefetch_analysts=["market", "news", "fundamentals"],
            )

            result = provider.signals_for_date(date.today().strftime("%Y-%m-%d"))

        self.assertEqual(result.snapshot_prefetch_summary["phase1"]["task_count"], 3)
        self.assertEqual(result.snapshot_prefetch_summary["phase2"]["task_count"], 1)

    def test_signals_for_date_reuses_thread_local_graphs_across_calls_without_timeouts(self):
        calls = {"count": 0}
        thread_local = __import__("threading").local()

        class _Graph:
            def propagate_with_signal(self, ticker, trade_date):
                time.sleep(0.05)
                return (
                    {"ticker": ticker, "trade_date": trade_date},
                    Signal(
                        ticker=ticker,
                        rating=SignalRating.BUY,
                        confidence=0.8,
                    ),
                )

        def _factory():
            graph = getattr(thread_local, "graph", None)
            if graph is None:
                calls["count"] += 1
                graph = _Graph()
                thread_local.graph = graph
            return graph

        provider = WatchlistGraphSignalProvider(
            graph_factory=_factory,
            tickers=["NVDA", "MSFT"],
            continue_on_error=True,
            per_ticker_timeout_seconds=None,
            max_concurrency=2,
        )

        first = provider.signals_for_date("2026-03-27")
        second = provider.signals_for_date("2026-03-28")
        provider.close()

        self.assertEqual(len(first.signals), 2)
        self.assertEqual(len(second.signals), 2)
        self.assertEqual(calls["count"], 2)

    def test_signals_for_date_terminates_timed_out_concurrent_runs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            marker_path = Path(temp_dir) / "completed.txt"

            provider = WatchlistGraphSignalProvider(
                graph_factory=_SlowGraphFactory(delay=2.0, marker_path=str(marker_path)),
                tickers=["NVDA", "MSFT"],
                continue_on_error=True,
                per_ticker_timeout_seconds=1,
                max_concurrency=2,
            )

            result = provider.signals_for_date("2026-03-27")
            time.sleep(1.4)
            marker_exists_after_wait = marker_path.exists()

        self.assertEqual(result.signals, [])
        self.assertIn("NVDA", result.errors)
        self.assertIn("MSFT", result.errors)
        self.assertFalse(marker_exists_after_wait)

    def test_signals_for_date_terminates_timed_out_run_inside_worker_thread(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            marker_path = Path(temp_dir) / "completed.txt"
            provider = WatchlistGraphSignalProvider(
                graph_factory=_SlowGraphFactory(delay=2.0, marker_path=str(marker_path)),
                tickers=["NVDA"],
                continue_on_error=True,
                per_ticker_timeout_seconds=1,
                max_concurrency=1,
            )
            result_holder = {}

            def _run():
                result_holder["result"] = provider.signals_for_date("2026-03-27")

            worker = threading.Thread(target=_run)
            worker.start()
            worker.join()
            time.sleep(1.4)
            marker_exists_after_wait = marker_path.exists()

        result = result_holder["result"]
        self.assertEqual(result.signals, [])
        self.assertIn("NVDA", result.errors)
        self.assertFalse(marker_exists_after_wait)



if __name__ == "__main__":
    unittest.main()
