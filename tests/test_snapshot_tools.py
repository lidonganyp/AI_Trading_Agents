import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from tradingagents.agents.utils.snapshot_tools import (
    get_combined_news_snapshot,
    get_company_news_snapshot,
    get_fundamentals_snapshot_bundle,
    get_market_snapshot,
)
from tradingagents.dataflows.config import (
    clear_historical_data_provider,
    set_config,
    set_historical_data_provider,
)
from tradingagents.dataflows.historical_provider import HistoricalDataProvider


class SnapshotToolTests(unittest.TestCase):
    def setUp(self):
        set_config({"historical_mode": True})
        provider = HistoricalDataProvider(
            config={"historical_mode": True},
            price_loader=lambda _symbol, _as_of: pd.DataFrame(
                [
                    {"Date": "2025-06-01", "Open": 90, "High": 91, "Low": 89, "Close": 90, "Volume": 1000},
                    {"Date": "2025-07-01", "Open": 95, "High": 96, "Low": 94, "Close": 95, "Volume": 1100},
                    {"Date": "2025-08-01", "Open": 100, "High": 101, "Low": 99, "Close": 100, "Volume": 1200},
                    {"Date": "2025-09-01", "Open": 105, "High": 106, "Low": 104, "Close": 105, "Volume": 1300},
                    {"Date": "2025-10-01", "Open": 110, "High": 111, "Low": 109, "Close": 110, "Volume": 1400},
                    {"Date": "2025-11-01", "Open": 115, "High": 116, "Low": 114, "Close": 115, "Volume": 1500},
                    {"Date": "2025-12-01", "Open": 120, "High": 121, "Low": 119, "Close": 120, "Volume": 1600},
                    {"Date": "2026-01-01", "Open": 125, "High": 126, "Low": 124, "Close": 125, "Volume": 1700},
                    {"Date": "2026-02-01", "Open": 130, "High": 131, "Low": 129, "Close": 130, "Volume": 1800},
                    {"Date": "2026-03-01", "Open": 135, "High": 136, "Low": 134, "Close": 135, "Volume": 1900},
                ]
            ),
            news_loader=lambda symbol, _start, _end: json.dumps(
                {
                    "feed": [
                        {
                            "title": f"{symbol} company headline",
                            "summary": "company summary",
                            "source": "Wire",
                            "url": "https://example.com/company",
                            "time_published": "20260301T103000",
                            "ticker_sentiment": [{"ticker": symbol}],
                        }
                    ]
                }
            ),
            global_news_loader=lambda _date, _lookback, _limit: json.dumps(
                {
                    "feed": [
                        {
                            "title": "macro headline",
                            "summary": "macro summary",
                            "source": "Wire",
                            "url": "https://example.com/macro",
                            "time_published": "20260301T120000",
                            "ticker_sentiment": [],
                        }
                    ]
                }
            ),
            fundamentals_loader=lambda symbol, as_of_date: {
                "ticker": symbol.upper(),
                "as_of_date": as_of_date,
                "metrics": {"revenue": 123.0},
            },
            sec_client=type(
                "_FakeSECClient",
                (),
                {
                    "get_statement_snapshot": lambda self, symbol, as_of_date, statement_type: type(
                        "_Snapshot",
                        (),
                        {
                            "to_dict": lambda self_inner: {
                                "ticker": symbol.upper(),
                                "as_of_date": as_of_date,
                                "metrics": {statement_type: 1.0},
                            }
                        },
                    )()
                },
            )(),
        )
        set_historical_data_provider(provider)

    def tearDown(self):
        clear_historical_data_provider()
        set_config({"historical_mode": False})

    def test_get_market_snapshot_returns_compact_bundle(self):
        payload = json.loads(
            get_market_snapshot.invoke(
                {"symbol": "NVDA", "curr_date": "2026-03-01", "look_back_days": 30}
            )
        )

        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["symbol"], "NVDA")
        self.assertEqual(payload["latest_bar"]["close"], 135.0)

    def test_news_snapshot_tools_return_compact_articles(self):
        company_payload = json.loads(
            get_company_news_snapshot.invoke(
                {"ticker": "NVDA", "curr_date": "2026-03-01", "look_back_days": 7, "limit": 4}
            )
        )
        combined_payload = json.loads(
            get_combined_news_snapshot.invoke(
                {"ticker": "NVDA", "curr_date": "2026-03-01", "look_back_days": 7, "limit": 4}
            )
        )

        self.assertEqual(company_payload["articles"][0]["title"], "NVDA company headline")
        self.assertEqual(combined_payload["company_news"]["articles"][0]["title"], "NVDA company headline")
        self.assertEqual(combined_payload["macro_news"]["articles"][0]["title"], "macro headline")

    def test_company_news_snapshot_filters_vendor_feed_by_ticker_sentiment(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clear_historical_data_provider()
            set_config(
                {
                    "historical_mode": False,
                    "data_cache_dir": str(Path(temp_dir) / "cache"),
                    "company_news_min_relevance_score": 0.65,
                }
            )

            def _route(method, *args):
                if method != "get_news":
                    raise AssertionError("unexpected route")
                return json.dumps(
                    {
                        "feed": [
                            {
                                "title": "NVDA highly relevant headline",
                                "summary": "summary",
                                "source": "Wire",
                                "time_published": "20260301T103000",
                                "overall_sentiment_label": "Bullish",
                                "ticker_sentiment": [{"ticker": "NVDA", "relevance_score": "0.95"}],
                            },
                            {
                                "title": "NVDA relevant headline",
                                "summary": "summary",
                                "source": "Wire",
                                "time_published": "20260301T103100",
                                "overall_sentiment_label": "Bullish",
                                "ticker_sentiment": [{"ticker": "NVDA", "relevance_score": "0.80"}],
                            },
                            {
                                "title": "AAPL unrelated headline",
                                "summary": "summary",
                                "source": "Wire",
                                "time_published": "20260301T103500",
                                "overall_sentiment_label": "Neutral",
                                "ticker_sentiment": [{"ticker": "NVDA", "relevance_score": "0.55"}],
                            },
                        ]
                    }
                )

            with patch(
                "tradingagents.agents.utils.snapshot_tools.route_to_vendor",
                side_effect=_route,
            ):
                payload = json.loads(
                    get_company_news_snapshot.invoke(
                        {"ticker": "NVDA", "curr_date": "2026-03-01", "look_back_days": 7, "limit": 4}
                    )
                )

        self.assertEqual(payload["article_count"], 2)
        self.assertEqual(payload["articles"][0]["title"], "NVDA highly relevant headline")
        self.assertEqual(payload["articles"][1]["title"], "NVDA relevant headline")

    def test_company_news_snapshot_passes_limit_to_vendor(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clear_historical_data_provider()
            set_config(
                {
                    "historical_mode": False,
                    "data_cache_dir": str(Path(temp_dir) / "cache"),
                    "enable_current_date_independent_macro_news": False,
                }
            )
            captured = {}

            def _route(method, *args):
                captured["method"] = method
                captured["args"] = args
                return json.dumps({"feed": []})

            with patch(
                "tradingagents.agents.utils.snapshot_tools.route_to_vendor",
                side_effect=_route,
            ):
                json.loads(
                    get_company_news_snapshot.invoke(
                        {"ticker": "NVDA", "curr_date": "2026-03-01", "look_back_days": 7, "limit": 4}
                    )
                )

        self.assertEqual(captured["method"], "get_news")
        self.assertEqual(captured["args"][-1], 4)

    def test_fundamentals_snapshot_bundle_returns_compact_sections(self):
        payload = json.loads(
            get_fundamentals_snapshot_bundle.invoke(
                {"ticker": "NVDA", "curr_date": "2026-03-01"}
            )
        )

        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["overview"]["metrics"]["revenue"], 123.0)
        self.assertEqual(payload["balance_sheet"]["metrics"]["balance_sheet"], 1.0)

    def test_fundamentals_snapshot_bundle_skips_historical_fast_path_without_sec_user_agent(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clear_historical_data_provider()
            set_config(
                {
                    "historical_mode": False,
                    "sec_api_user_agent": None,
                    "data_cache_dir": str(Path(temp_dir) / "cache"),
                }
            )

            with patch(
                "tradingagents.agents.utils.snapshot_tools.create_historical_data_provider",
                side_effect=AssertionError("unexpected historical fundamentals provider"),
            ), patch(
                "tradingagents.agents.utils.snapshot_tools.route_to_vendor",
                side_effect=[
                    '{"Symbol":"NVDA","MarketCapitalization":"100"}',
                    '{"quarterlyReports":[{"fiscalDateEnding":"2026-01-31","totalAssets":"5000"}]}',
                    '{"quarterlyReports":[{"fiscalDateEnding":"2026-01-31","operatingCashflow":"300"}]}',
                    '{"quarterlyReports":[{"fiscalDateEnding":"2026-01-31","totalRevenue":"123"}]}',
                ],
            ):
                payload = json.loads(
                    get_fundamentals_snapshot_bundle.invoke(
                        {"ticker": "NVDA", "curr_date": "2026-03-01"}
                    )
                )

        self.assertEqual(payload["overview"]["metrics"]["MarketCapitalization"], "100")

    def test_fundamentals_snapshot_bundle_can_use_sec_fast_path_for_current_date(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clear_historical_data_provider()
            set_config(
                {
                    "historical_mode": False,
                    "sec_api_user_agent": "John john@example.com",
                    "data_cache_dir": str(Path(temp_dir) / "cache"),
                }
            )

            class _FastHistoricalProvider:
                def get_fundamentals_snapshot(self, symbol, as_of_date):
                    return {
                        "ticker": symbol.upper(),
                        "as_of_date": as_of_date,
                        "metrics": {"revenue": 123.0},
                    }

                def get_statement_snapshot(self, symbol, as_of_date, statement_type):
                    return {
                        "ticker": symbol.upper(),
                        "as_of_date": as_of_date,
                        "metrics": {statement_type: 1.0},
                    }

            with patch(
                "tradingagents.agents.utils.snapshot_tools.create_historical_data_provider",
                return_value=_FastHistoricalProvider(),
            ), patch(
                "tradingagents.agents.utils.snapshot_tools._load_yfinance_fundamental_bundle",
                side_effect=AssertionError("unexpected yfinance path"),
            ), patch(
                "tradingagents.agents.utils.snapshot_tools.route_to_vendor",
                side_effect=AssertionError("unexpected vendor fallback"),
            ):
                payload = json.loads(
                    get_fundamentals_snapshot_bundle.invoke(
                        {"ticker": "NVDA", "curr_date": "2026-03-29"}
                    )
                )

        self.assertEqual(payload["overview"]["metrics"]["revenue"], 123.0)
        self.assertEqual(payload["balance_sheet"]["metrics"]["balance_sheet"], 1.0)

    def test_past_date_market_snapshot_can_use_historical_fast_path_without_global_provider(self):
        clear_historical_data_provider()
        set_config({"historical_mode": False})

        class _FastHistoricalProvider:
            def get_bars_until(self, symbol, as_of_date, lookback_days):
                return pd.DataFrame(
                    [
                        {
                            "date": pd.Timestamp("2026-02-28"),
                            "open": 100.0,
                            "high": 101.0,
                            "low": 99.0,
                            "close": 100.0,
                            "volume": 1000,
                        },
                        {
                            "date": pd.Timestamp("2026-03-01"),
                            "open": 101.0,
                            "high": 102.0,
                            "low": 100.0,
                            "close": 101.0,
                            "volume": 1100,
                        },
                    ]
                )

        with patch(
            "tradingagents.agents.utils.snapshot_tools._should_use_historical_fast_path",
            return_value=True,
        ), patch(
            "tradingagents.agents.utils.snapshot_tools.create_historical_data_provider",
            return_value=_FastHistoricalProvider(),
        ):
            payload = json.loads(
                get_market_snapshot.invoke(
                    {"symbol": "NVDA", "curr_date": "2026-03-01", "look_back_days": 30}
                )
            )

        self.assertEqual(payload["latest_bar"]["close"], 101.0)

    def test_market_snapshot_uses_disk_cache_on_repeat_calls(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clear_historical_data_provider()
            set_config({"historical_mode": False, "data_cache_dir": str(Path(temp_dir) / "cache")})
            calls = {"count": 0}

            def _fake_payload(symbol, curr_date, look_back_days):
                calls["count"] += 1
                return {
                    "status": "ok",
                    "symbol": symbol,
                    "latest_bar": {"date": curr_date, "close": 101.0},
                }

            with patch(
                "tradingagents.agents.utils.snapshot_tools._market_snapshot_payload",
                side_effect=_fake_payload,
            ), patch(
                "tradingagents.agents.utils.snapshot_tools._should_use_historical_fast_path",
                return_value=True,
            ):
                first = json.loads(
                    get_market_snapshot.invoke(
                        {"symbol": "NVDA", "curr_date": "2026-03-01", "look_back_days": 30}
                    )
                )
                second = json.loads(
                    get_market_snapshot.invoke(
                        {"symbol": "NVDA", "curr_date": "2026-03-01", "look_back_days": 30}
                    )
                )

        self.assertEqual(calls["count"], 1)
        self.assertEqual(first["latest_bar"]["close"], 101.0)
        self.assertEqual(second["latest_bar"]["close"], 101.0)

    def test_combined_news_snapshot_prefers_configured_vendor_route(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clear_historical_data_provider()
            set_config(
                {
                    "historical_mode": False,
                    "data_cache_dir": str(Path(temp_dir) / "cache"),
                    "data_vendors": {"news_data": "alpha_vantage,yfinance"},
                }
            )

            with patch(
                "tradingagents.agents.utils.snapshot_tools.get_news_yfinance",
                side_effect=AssertionError("unexpected yfinance direct path"),
            ), patch(
                "tradingagents.agents.utils.snapshot_tools.get_global_news_yfinance",
                side_effect=AssertionError("unexpected yfinance direct path"),
            ), patch(
                "tradingagents.agents.utils.snapshot_tools.route_to_vendor",
                side_effect=lambda method, *args: (
                    json.dumps(
                        {
                            "feed": [
                                {
                                    "title": "vendor company",
                                    "summary": "summary",
                                    "source": "Wire",
                                    "time_published": "20260301T103000",
                                }
                            ]
                        }
                    )
                    if method == "get_news"
                    else json.dumps(
                        {
                            "feed": [
                                {
                                    "title": "vendor macro",
                                    "summary": "summary",
                                    "source": "Wire",
                                    "time_published": "20260301T120000",
                                }
                            ]
                        }
                    )
                ),
            ):
                payload = json.loads(
                    get_combined_news_snapshot.invoke(
                        {"ticker": "NVDA", "curr_date": "2026-03-01", "look_back_days": 7, "limit": 4}
                    )
                )

        self.assertEqual(payload["company_news"]["articles"][0]["title"], "vendor company")
        self.assertEqual(payload["macro_news"]["articles"][0]["title"], "vendor macro")

    def test_combined_news_snapshot_loads_company_and_macro_in_parallel(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clear_historical_data_provider()
            set_config(
                {
                    "historical_mode": False,
                    "data_cache_dir": str(Path(temp_dir) / "cache"),
                    "enable_current_date_independent_macro_news": False,
                }
            )

            def _slow_company(*args, **kwargs):
                time.sleep(0.25)
                return {"status": "ok", "article_count": 1, "articles": [{"title": "company"}]}

            def _slow_macro(*args, **kwargs):
                time.sleep(0.25)
                return {"status": "ok", "article_count": 1, "articles": [{"title": "macro"}]}

            with patch(
                "tradingagents.agents.utils.snapshot_tools._load_company_news_payload",
                side_effect=_slow_company,
            ), patch(
                "tradingagents.agents.utils.snapshot_tools._load_macro_news_payload",
                side_effect=_slow_macro,
            ), patch(
                "tradingagents.agents.utils.snapshot_tools._should_use_historical_fast_path",
                return_value=True,
            ):
                started = time.perf_counter()
                payload = json.loads(
                    get_combined_news_snapshot.invoke(
                        {"ticker": "NVDA", "curr_date": "2026-03-01", "look_back_days": 7, "limit": 4}
                    )
                )
                duration = time.perf_counter() - started

        self.assertLess(duration, 0.45)
        self.assertEqual(payload["company_news"]["articles"][0]["title"], "company")
        self.assertEqual(payload["macro_news"]["articles"][0]["title"], "macro")

    def test_combined_news_snapshot_reuses_macro_cache_across_tickers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clear_historical_data_provider()
            set_config(
                {
                    "historical_mode": False,
                    "data_cache_dir": str(Path(temp_dir) / "cache"),
                    "enable_current_date_independent_macro_news": False,
                }
            )
            calls = {"company": 0, "macro": 0}

            def _company(ticker, curr_date, look_back_days, limit):
                calls["company"] += 1
                return {
                    "status": "ok",
                    "article_count": 1,
                    "articles": [{"title": f"{ticker}-company"}],
                }

            def _macro(curr_date, look_back_days, limit):
                calls["macro"] += 1
                return {
                    "status": "ok",
                    "article_count": 1,
                    "articles": [{"title": "shared-macro"}],
                }

            with patch(
                "tradingagents.agents.utils.snapshot_tools._load_company_news_payload",
                side_effect=_company,
            ), patch(
                "tradingagents.agents.utils.snapshot_tools._load_macro_news_payload",
                side_effect=_macro,
            ), patch(
                "tradingagents.agents.utils.snapshot_tools._should_use_historical_fast_path",
                return_value=True,
            ):
                first = json.loads(
                    get_combined_news_snapshot.invoke(
                        {"ticker": "NVDA", "curr_date": "2026-03-01", "look_back_days": 7, "limit": 4}
                    )
                )
                second = json.loads(
                    get_combined_news_snapshot.invoke(
                        {"ticker": "MSFT", "curr_date": "2026-03-01", "look_back_days": 7, "limit": 4}
                    )
                )

        self.assertEqual(calls["company"], 2)
        self.assertEqual(calls["macro"], 1)
        self.assertEqual(first["macro_news"]["articles"][0]["title"], "shared-macro")
        self.assertEqual(second["macro_news"]["articles"][0]["title"], "shared-macro")

    def test_current_date_combined_news_derives_macro_from_company_snapshot(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clear_historical_data_provider()
            set_config(
                {
                    "historical_mode": False,
                    "data_cache_dir": str(Path(temp_dir) / "cache"),
                    "enable_current_date_independent_macro_news": False,
                }
            )

            company_snapshot = {
                "status": "ok",
                "article_count": 2,
                "articles": [
                    {
                        "title": "NVIDIA demand stays strong as market volatility rises",
                        "summary": "macro market demand discussion",
                    },
                    {
                        "title": "NVIDIA product launch update",
                        "summary": "company specific summary",
                    },
                ],
                "snapshot_meta": {"kind": "company_news", "cache_status": "fresh", "source": "company_news"},
            }

            with patch(
                "tradingagents.agents.utils.snapshot_tools._get_company_news_snapshot_payload",
                return_value=company_snapshot,
            ), patch(
                "tradingagents.agents.utils.snapshot_tools._get_macro_news_snapshot_payload",
                side_effect=AssertionError("macro snapshot should not be fetched"),
            ), patch(
                "tradingagents.agents.utils.snapshot_tools._should_use_historical_fast_path",
                return_value=False,
            ):
                payload = json.loads(
                    get_combined_news_snapshot.invoke(
                        {"ticker": "NVDA", "curr_date": "2026-03-29", "look_back_days": 7, "limit": 4}
                    )
                )

        self.assertEqual(payload["macro_news"]["snapshot_meta"]["cache_status"], "derived_from_company_news")
        self.assertEqual(payload["macro_news"]["article_count"], 1)

    def test_current_date_combined_news_can_use_independent_macro_source(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clear_historical_data_provider()
            set_config(
                {
                    "historical_mode": False,
                    "data_cache_dir": str(Path(temp_dir) / "cache"),
                    "enable_current_date_independent_macro_news": True,
                }
            )

            company_snapshot = {
                "status": "ok",
                "article_count": 1,
                "articles": [{"title": "company headline", "summary": "summary"}],
                "snapshot_meta": {"kind": "company_news", "cache_status": "fresh", "source": "company_news"},
            }
            macro_snapshot = {
                "status": "ok",
                "article_count": 1,
                "articles": [{"title": "macro headline"}],
                "snapshot_meta": {"kind": "macro_news", "cache_status": "fresh", "source": "macro_news"},
            }

            with patch(
                "tradingagents.agents.utils.snapshot_tools._get_company_news_snapshot_payload",
                return_value=company_snapshot,
            ), patch(
                "tradingagents.agents.utils.snapshot_tools._get_macro_news_snapshot_payload",
                return_value=macro_snapshot,
            ), patch(
                "tradingagents.agents.utils.snapshot_tools._should_use_historical_fast_path",
                return_value=False,
            ):
                payload = json.loads(
                    get_combined_news_snapshot.invoke(
                        {"ticker": "NVDA", "curr_date": "2026-03-29", "look_back_days": 7, "limit": 4}
                    )
                )

        self.assertEqual(payload["macro_news"]["articles"][0]["title"], "macro headline")
        self.assertEqual(payload["macro_news"]["snapshot_meta"]["source"], "macro_news")

    def test_prefetch_company_news_pool_can_populate_related_tickers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clear_historical_data_provider()
            set_config(
                {
                    "historical_mode": False,
                    "data_cache_dir": str(Path(temp_dir) / "cache"),
                    "company_news_min_relevance_score": 0.65,
                }
            )

            raw_payload = json.dumps(
                {
                    "feed": [
                        {
                            "title": "NVIDIA partnership helps AMD and AVGO ecosystem",
                            "summary": "summary",
                            "source": "Wire",
                            "time_published": "20260301T103000",
                            "overall_sentiment_label": "Bullish",
                            "ticker_sentiment": [
                                {"ticker": "NVDA", "relevance_score": "0.95"},
                                {"ticker": "AMD", "relevance_score": "0.81"},
                            ],
                        }
                    ]
                }
            )

            with patch(
                "tradingagents.agents.utils.snapshot_tools.route_to_vendor",
                return_value=raw_payload,
            ):
                from tradingagents.agents.utils.snapshot_tools import (
                    _get_company_news_snapshot_payload,
                    _prefetch_company_news_pool,
                )

                summary = _prefetch_company_news_pool(
                    tickers=["NVDA", "AMD"],
                    curr_date="2026-03-29",
                    look_back_days=7,
                    limit=4,
                )
                amd_payload = _get_company_news_snapshot_payload(
                    "AMD",
                    "2026-03-29",
                    7,
                    4,
                )

        self.assertEqual(summary["request_count"], 1)
        self.assertIn("AMD", summary["populated_tickers"])
        self.assertEqual(amd_payload["article_count"], 1)

    def test_fundamentals_snapshot_uses_stale_cache_when_refresh_fails(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clear_historical_data_provider()
            set_config(
                {
                    "historical_mode": False,
                    "data_cache_dir": str(Path(temp_dir) / "cache"),
                    "fundamentals_snapshot_cache_ttl_seconds": 0,
                }
            )
            calls = {"count": 0}

            def _builder(ticker, curr_date):
                calls["count"] += 1
                if calls["count"] == 1:
                    return {
                        "status": "ok",
                        "overview": {"metrics": {"revenue": 123.0}},
                        "balance_sheet": {"metrics": {"balance_sheet": 1.0}},
                        "cashflow": {"metrics": {"cashflow": 2.0}},
                        "income_statement": {"metrics": {"income_statement": 3.0}},
                    }
                raise RuntimeError("upstream failed")

            with patch(
                "tradingagents.agents.utils.snapshot_tools._load_fundamental_bundle",
                side_effect=_builder,
            ), patch(
                "tradingagents.agents.utils.snapshot_tools._should_use_historical_fast_path",
                return_value=False,
            ):
                first = json.loads(
                    get_fundamentals_snapshot_bundle.invoke(
                        {"ticker": "NVDA", "curr_date": "2026-03-01"}
                    )
                )
                second = json.loads(
                    get_fundamentals_snapshot_bundle.invoke(
                        {"ticker": "NVDA", "curr_date": "2026-03-01"}
                    )
                )

        self.assertEqual(calls["count"], 2)
        self.assertEqual(first["overview"]["metrics"]["revenue"], 123.0)
        self.assertEqual(second["overview"]["metrics"]["revenue"], 123.0)

    def test_fundamentals_snapshot_uses_yfinance_when_no_sec_path_is_available(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            clear_historical_data_provider()
            set_config({"historical_mode": False, "data_cache_dir": str(Path(temp_dir) / "cache")})

            with patch(
                "tradingagents.agents.utils.snapshot_tools._load_yfinance_fundamental_bundle",
                return_value={
                    "status": "ok",
                    "overview": {"metrics": {"Market Cap": 100.0}},
                    "balance_sheet": {"statement": {"totalAssets": 5000.0}},
                    "cashflow": {"statement": {"operatingCashflow": 300.0}},
                    "income_statement": {"statement": {"totalRevenue": 123.0}},
                },
            ), patch(
                "tradingagents.agents.utils.snapshot_tools.route_to_vendor",
                side_effect=AssertionError("unexpected vendor fallback"),
            ):
                payload = json.loads(
                    get_fundamentals_snapshot_bundle.invoke(
                        {"ticker": "NVDA", "curr_date": "2026-03-01"}
                    )
                )

        self.assertEqual(payload["overview"]["metrics"]["Market Cap"], 100.0)


if __name__ == "__main__":
    unittest.main()
