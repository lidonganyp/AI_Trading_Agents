import json
import os
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from tradingagents.dataflows.historical_provider import (
    HistoricalDataProvider,
    HistoricalDataProviderError,
    NewsItem,
)


def _fake_price_loader(symbol: str, as_of_date: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Date": "2026-03-20", "Open": 10.0, "High": 11.0, "Low": 9.5, "Close": 10.5, "Volume": 1000},
            {"Date": "2026-03-21", "Open": 10.6, "High": 10.9, "Low": 10.2, "Close": 10.4, "Volume": 900},
            {"Date": "2026-03-24", "Open": 10.5, "High": 11.1, "Low": 10.4, "Close": 11.0, "Volume": 1200},
        ]
    )


def _fake_alpha_news_loader(symbol: str, start_date: str, end_date: str) -> str:
    return json.dumps(
        {
            "feed": [
                {
                    "title": "In range article",
                    "summary": "Useful summary",
                    "source": "ExampleWire",
                    "url": "https://example.com/in-range",
                    "time_published": "20260321T103000",
                    "ticker_sentiment": [{"ticker": symbol}],
                },
                {
                    "title": "Future article",
                    "summary": "Should be filtered out",
                    "source": "ExampleWire",
                    "url": "https://example.com/future",
                    "time_published": "20260325T093000",
                    "ticker_sentiment": [{"ticker": symbol}],
                },
            ]
        }
    )


class HistoricalDataProviderTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "data_vendors": {
                "core_stock_apis": "yfinance,alpha_vantage",
                "news_data": "yfinance,alpha_vantage",
            }
        }

    def test_get_bars_until_filters_future_rows(self):
        provider = HistoricalDataProvider(
            config=self.config,
            price_loader=_fake_price_loader,
            news_loader=_fake_alpha_news_loader,
        )

        bars = provider.get_bars_until("NVDA", "2026-03-21", lookback_days=10)

        self.assertEqual(list(bars["date"].dt.strftime("%Y-%m-%d")), ["2026-03-20", "2026-03-21"])
        self.assertTrue((bars["date"] <= pd.Timestamp("2026-03-21")).all())

    def test_get_latest_bar_on_or_before_returns_latest_visible_bar(self):
        provider = HistoricalDataProvider(
            config=self.config,
            price_loader=_fake_price_loader,
            news_loader=_fake_alpha_news_loader,
        )

        latest = provider.get_latest_bar_on_or_before("NVDA", "2026-03-23")

        self.assertEqual(latest["date"].strftime("%Y-%m-%d"), "2026-03-21")
        self.assertEqual(float(latest["close"]), 10.4)

    def test_get_news_items_filters_by_publication_timestamp(self):
        provider = HistoricalDataProvider(
            config=self.config,
            price_loader=_fake_price_loader,
            news_loader=_fake_alpha_news_loader,
        )

        items = provider.get_news_items("NVDA", "2026-03-20", "2026-03-22")

        self.assertEqual(len(items), 1)
        self.assertIsInstance(items[0], NewsItem)
        self.assertEqual(items[0].title, "In range article")
        self.assertEqual(items[0].ticker, "NVDA")

    def test_provider_refuses_unsafe_historical_news_vendor(self):
        provider = HistoricalDataProvider(
            config={
                "data_vendors": {
                    "core_stock_apis": "yfinance",
                    "news_data": "yfinance",
                }
            },
            price_loader=_fake_price_loader,
        )

        with self.assertRaises(HistoricalDataProviderError):
            provider.get_news_items("NVDA", "2026-03-20", "2026-03-22")

    def test_fundamentals_fail_closed_until_point_in_time_support_exists(self):
        provider = HistoricalDataProvider(
            config=self.config,
            price_loader=_fake_price_loader,
            news_loader=_fake_alpha_news_loader,
        )

        with self.assertRaises(HistoricalDataProviderError):
            provider.get_fundamentals_snapshot("NVDA", "2026-03-20")

    def test_get_fundamentals_snapshot_uses_safe_loader_when_available(self):
        provider = HistoricalDataProvider(
            config=self.config,
            price_loader=_fake_price_loader,
            news_loader=_fake_alpha_news_loader,
            fundamentals_loader=lambda symbol, as_of_date: {
                "ticker": symbol,
                "as_of_date": as_of_date,
                "metrics": {"revenue": 123.0},
            },
        )

        snapshot = provider.get_fundamentals_snapshot("NVDA", "2026-03-20")

        self.assertEqual(snapshot["ticker"], "NVDA")
        self.assertEqual(snapshot["metrics"]["revenue"], 123.0)

    def test_get_statement_snapshot_uses_sec_client_when_available(self):
        class _FakeSECClient:
            def get_statement_snapshot(self, symbol, as_of_date, statement_type):
                class _Snapshot:
                    def to_dict(self_inner):
                        return {
                            "ticker": symbol.upper(),
                            "as_of_date": as_of_date,
                            "metrics": {"assets": 5000.0},
                            "statement_type": statement_type,
                        }

                return _Snapshot()

        provider = HistoricalDataProvider(
            config=self.config,
            price_loader=_fake_price_loader,
            news_loader=_fake_alpha_news_loader,
            sec_client=_FakeSECClient(),
        )

        snapshot = provider.get_statement_snapshot("NVDA", "2026-03-20", "balance_sheet")

        self.assertEqual(snapshot["metrics"]["assets"], 5000.0)

    def test_yfinance_price_cache_writes_metadata(self):
        download_frame = pd.DataFrame(
            {
                "Open": [10.0, 10.5],
                "High": [10.8, 10.9],
                "Low": [9.9, 10.2],
                "Close": [10.4, 10.7],
                "Volume": [1000, 1100],
            },
            index=pd.to_datetime(["2026-03-20", "2026-03-21"]),
        )
        download_frame.index.name = "Date"

        with tempfile.TemporaryDirectory() as temp_dir:
            provider = HistoricalDataProvider(
                config={
                    "data_cache_dir": temp_dir,
                    "data_vendors": {
                        "core_stock_apis": "yfinance",
                        "news_data": "yfinance",
                    },
                }
            )

            with patch("tradingagents.dataflows.historical_provider.yf.download", return_value=download_frame):
                bars = provider.get_daily_bars("NVDA", "2026-03-20", "2026-03-21")

            self.assertEqual(len(bars), 2)
            cache_dir = os.path.join(temp_dir, "historical", "yfinance")
            self.assertTrue(os.path.exists(os.path.join(cache_dir, "NVDA-daily.csv")))

            metadata_path = os.path.join(cache_dir, "NVDA-daily.meta.json")
            self.assertTrue(os.path.exists(metadata_path))
            with open(metadata_path, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)

            self.assertEqual(metadata["schema_version"], 1)
            self.assertEqual(metadata["dataset_type"], "daily_bars")
            self.assertEqual(metadata["symbol"], "NVDA")
            self.assertEqual(metadata["start_date"], "2026-03-20")
            self.assertEqual(metadata["end_date"], "2026-03-21")
            self.assertEqual(metadata["record_count"], 2)

    def test_get_next_bar_after_skips_to_next_trading_day(self):
        provider = HistoricalDataProvider(
            config=self.config,
            price_loader=_fake_price_loader,
            news_loader=_fake_alpha_news_loader,
        )

        next_bar = provider.get_next_bar_after("NVDA", "2026-03-21")

        self.assertEqual(next_bar["date"].strftime("%Y-%m-%d"), "2026-03-24")

    def test_get_corporate_actions_and_trading_status(self):
        actions = pd.DataFrame(
            [
                {"Date": "2026-03-20", "Dividends": 0.5, "Stock Splits": 0.0},
                {"Date": "2026-03-25", "Dividends": 0.0, "Stock Splits": 2.0},
            ]
        )
        provider = HistoricalDataProvider(
            config=self.config,
            price_loader=_fake_price_loader,
            news_loader=_fake_alpha_news_loader,
            actions_loader=lambda _symbol: actions,
        )

        corporate_actions = provider.get_corporate_actions("NVDA", "2026-03-19", "2026-03-25")
        trading_status = provider.get_trading_status("NVDA", "2026-03-24")

        self.assertEqual(len(corporate_actions), 2)
        self.assertTrue(trading_status["is_active"])
        self.assertEqual(trading_status["last_trade_date"], "2026-03-24")

    def test_trading_status_can_flag_delisting_suspected(self):
        stale_provider = HistoricalDataProvider(
            config=self.config,
            price_loader=lambda _symbol, _as_of: pd.DataFrame(
                [
                    {"Date": "2026-01-01", "Open": 10.0, "High": 10.0, "Low": 10.0, "Close": 10.0, "Volume": 100},
                ]
            ),
            news_loader=_fake_alpha_news_loader,
        )

        status = stale_provider.get_trading_status("NVDA", "2026-03-24")

        self.assertEqual(status["status"], "delisting_suspected")

    def test_trading_status_can_flag_halt_suspected_when_future_trading_resumes(self):
        halted_provider = HistoricalDataProvider(
            config=self.config,
            price_loader=lambda _symbol, _as_of: pd.DataFrame(
                [
                    {"Date": "2026-01-01", "Open": 10.0, "High": 10.0, "Low": 10.0, "Close": 10.0, "Volume": 100},
                    {"Date": "2026-03-20", "Open": 11.0, "High": 11.0, "Low": 11.0, "Close": 11.0, "Volume": 100},
                ]
            ),
            news_loader=_fake_alpha_news_loader,
        )

        status = halted_provider.get_trading_status("NVDA", "2026-02-01")

        self.assertEqual(status["status"], "halt_suspected")

    def test_news_cache_writes_metadata_sidecar(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            provider = HistoricalDataProvider(
                config={
                    "data_cache_dir": temp_dir,
                    "data_vendors": {
                        "core_stock_apis": "yfinance",
                        "news_data": "alpha_vantage",
                    },
                },
                price_loader=_fake_price_loader,
                news_loader=_fake_alpha_news_loader,
            )

            items = provider.get_news_items("NVDA", "2026-03-20", "2026-03-22")

            self.assertEqual(len(items), 1)
            cache_dir = os.path.join(temp_dir, "historical", "alpha_vantage_news")
            files = os.listdir(cache_dir)
            self.assertTrue(any(name.endswith(".meta.json") for name in files))


if __name__ == "__main__":
    unittest.main()
