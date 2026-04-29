import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cli.paper_ops import (
    build_bootstrap_date_segments,
    load_ticker_list_from_file,
    resolve_ticker_inputs,
    run_learning_bootstrap,
    run_learning_bootstrap_batches,
)
from tradingagents.signals import Signal, SignalRating


class _FakeBatch:
    def __init__(self, ticker="NVDA"):
        self.signals = [
            Signal(
                ticker=ticker,
                rating=SignalRating.BUY,
                confidence=0.8,
                metadata={"source": "primary_graph"},
            )
        ]
        self.errors = {}


class _FakeProvider:
    def __init__(self, *args, **kwargs):
        pass

    def get_daily_bars(self, symbol, start_date, end_date):
        import pandas as pd

        return pd.DataFrame(
            [
                {"date": pd.Timestamp("2026-03-01")},
                {"date": pd.Timestamp("2026-03-02")},
                {"date": pd.Timestamp("2026-03-03")},
            ]
        )

    def get_next_bar_after(self, symbol, after_date):
        return {"open": 100.0, "close": 101.0}


class _FakeWatchlistGraphSignalProvider:
    def __init__(self, *args, **kwargs):
        self.tickers = kwargs.get("tickers", [])

    def signals_for_date(self, trade_date):
        return _FakeBatch(self.tickers[0] if self.tickers else "NVDA")

    def close(self):
        return None


class _FakeFallbackProvider:
    def __init__(self, *args, **kwargs):
        pass


class _FakeHybridProvider:
    def __init__(self, *, primary_provider, fallback_provider):
        self.primary_provider = primary_provider

    def signals_for_date(self, trade_date):
        return self.primary_provider.signals_for_date(trade_date)

    def close(self):
        close = getattr(self.primary_provider, "close", None)
        if callable(close):
            close()


class LearningBootstrapTests(unittest.TestCase):
    def test_build_bootstrap_date_segments_splits_calendar_range(self):
        windows = build_bootstrap_date_segments(
            start_date="2026-03-01",
            end_date="2026-03-10",
            batch_days=4,
        )

        self.assertEqual(
            windows,
            [
                {"start_date": "2026-03-01", "end_date": "2026-03-04"},
                {"start_date": "2026-03-05", "end_date": "2026-03-08"},
                {"start_date": "2026-03-09", "end_date": "2026-03-10"},
            ],
        )

    def test_load_ticker_list_from_file_supports_comments_and_commas(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tickers.txt"
            path.write_text(
                "# comment\nNVDA, MSFT\nAMD\nMSFT\n\n",
                encoding="utf-8",
            )
            tickers = load_ticker_list_from_file(path)

        self.assertEqual(tickers, ["NVDA", "MSFT", "AMD"])

    def test_resolve_ticker_inputs_merges_direct_and_file_sources(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tickers.txt"
            path.write_text("AMD\nAVGO\n", encoding="utf-8")
            tickers = resolve_ticker_inputs("NVDA,MSFT", path)

        self.assertEqual(tickers, ["NVDA", "MSFT", "AMD", "AVGO"])

    def test_run_learning_bootstrap_writes_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "bootstrap"
            with patch("tradingagents.dataflows.HistoricalDataProvider", _FakeProvider), patch(
                "tradingagents.signals.WatchlistGraphSignalProvider",
                _FakeWatchlistGraphSignalProvider,
            ), patch(
                "tradingagents.signals.fallback.RuleBasedSignalProvider",
                _FakeFallbackProvider,
            ), patch(
                "tradingagents.signals.HybridWatchlistSignalProvider",
                _FakeHybridProvider,
            ), patch(
                "cli.paper_ops._apply_learning_overlay",
                return_value=(
                    [Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.8, metadata={"source": "primary_graph"})],
                    {"status": "ok", "recorded_count": 1},
                ),
            ), patch(
                "cli.paper_ops._refresh_learning_state",
                return_value={"status": "ok", "training": {"status": "trained_candidate_only"}},
            ), patch(
                "cli.paper_ops.build_learning_status",
                return_value={"experience_summary": {"total_experiences": 1}, "online_metrics": {"recent_30d": {}}, "champion": None, "challenger": None},
            ), patch(
                "cli.paper_ops.write_learning_snapshot_artifacts",
                return_value={"learning_metrics_snapshot_json": "a.json", "learning_metrics_snapshot_md": "a.md"},
            ):
                result = run_learning_bootstrap(
                    tickers=["NVDA"],
                    start_date="2026-03-01",
                    end_date="2026-03-03",
                    output_dir=output_dir,
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                    signal_max_concurrency=1,
                    pipeline_prefetch_workers=1,
                    minimum_sample_count=20,
                    horizon_days=[3, 5, 10],
                )
                self.assertTrue(Path(result["report_path"]).exists())
                payload = json.loads(Path(result["report_path"]).read_text(encoding="utf-8"))
                self.assertEqual(payload["status"], "ok")
                self.assertEqual(payload["completed_count"], 3)

    def test_run_learning_bootstrap_accepts_tickers_from_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "bootstrap"
            ticker_file = Path(temp_dir) / "tickers.txt"
            ticker_file.write_text("NVDA\n", encoding="utf-8")
            with patch("tradingagents.dataflows.HistoricalDataProvider", _FakeProvider), patch(
                "tradingagents.signals.WatchlistGraphSignalProvider",
                _FakeWatchlistGraphSignalProvider,
            ), patch(
                "tradingagents.signals.fallback.RuleBasedSignalProvider",
                _FakeFallbackProvider,
            ), patch(
                "tradingagents.signals.HybridWatchlistSignalProvider",
                _FakeHybridProvider,
            ), patch(
                "cli.paper_ops._apply_learning_overlay",
                return_value=(
                    [Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.8, metadata={"source": "primary_graph"})],
                    {"status": "ok", "recorded_count": 1},
                ),
            ), patch(
                "cli.paper_ops._refresh_learning_state",
                return_value={"status": "ok", "training": {"status": "trained_candidate_only"}},
            ), patch(
                "cli.paper_ops.build_learning_status",
                return_value={"experience_summary": {"total_experiences": 1}, "online_metrics": {"recent_30d": {}}, "champion": None, "challenger": None},
            ), patch(
                "cli.paper_ops.write_learning_snapshot_artifacts",
                return_value={"learning_metrics_snapshot_json": "a.json", "learning_metrics_snapshot_md": "a.md"},
            ):
                result = run_learning_bootstrap(
                    tickers=load_ticker_list_from_file(ticker_file),
                    start_date="2026-03-01",
                    end_date="2026-03-03",
                    output_dir=output_dir,
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                    signal_max_concurrency=1,
                    pipeline_prefetch_workers=1,
                    minimum_sample_count=20,
                    horizon_days=[3, 5, 10],
                )
                self.assertTrue(Path(result["report_path"]).exists())

    def test_run_learning_bootstrap_batches_writes_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "bootstrap_batches"
            with patch(
                "cli.paper_ops.run_learning_bootstrap",
                return_value={
                    "summary": {"status": "ok", "completed_count": 3, "error_count": 0},
                    "report_path": str(output_dir / "batch" / "report.json"),
                    "output_dir": str(output_dir / "batch"),
                    "learning_artifact_paths": {},
                },
            ), patch(
                "cli.paper_ops.build_learning_status",
                return_value={"experience_summary": {"total_experiences": 12}},
            ):
                result = run_learning_bootstrap_batches(
                    tickers=["NVDA"],
                    start_date="2026-03-01",
                    end_date="2026-03-10",
                    output_dir=output_dir,
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                    signal_max_concurrency=1,
                    pipeline_prefetch_workers=1,
                    minimum_sample_count=20,
                    horizon_days=[3, 5, 10],
                    batch_days=4,
                )
                self.assertTrue(Path(result["report_path"]).exists())
                payload = json.loads(Path(result["report_path"]).read_text(encoding="utf-8"))
                self.assertEqual(payload["batch_count"], 3)


if __name__ == "__main__":
    unittest.main()
