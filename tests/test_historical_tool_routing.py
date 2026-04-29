import unittest
import json

from tradingagents.agents.utils.core_stock_tools import get_stock_data
from tradingagents.agents.utils.fundamental_data_tools import (
    get_balance_sheet,
    get_cashflow,
    get_fundamentals,
    get_income_statement,
)
from tradingagents.agents.utils.news_data_tools import get_global_news, get_news
from tradingagents.agents.utils.technical_indicators_tools import get_indicators
from tradingagents.dataflows.config import (
    clear_historical_data_provider,
    set_config,
    set_historical_data_provider,
)
from tradingagents.dataflows.historical_provider import HistoricalDataProvider


class HistoricalToolRoutingTests(unittest.TestCase):
    def setUp(self):
        set_config(
            {
                "historical_mode": True,
                "data_vendors": {
                    "core_stock_apis": "yfinance",
                    "news_data": "alpha_vantage",
                },
            }
        )
        provider = HistoricalDataProvider(
            config={
                "historical_mode": True,
                "data_vendors": {
                    "core_stock_apis": "yfinance",
                    "news_data": "alpha_vantage",
                },
            },
            price_loader=lambda _symbol, _as_of: __import__("pandas").DataFrame(
                [
                    {"Date": "2026-03-20", "Open": 10.0, "High": 11.0, "Low": 9.5, "Close": 10.5, "Volume": 1000},
                    {"Date": "2026-03-21", "Open": 10.6, "High": 10.9, "Low": 10.2, "Close": 10.4, "Volume": 900},
                ]
            ),
            news_loader=lambda symbol, _start, _end: __import__("json").dumps(
                {
                    "feed": [
                        {
                            "title": f"{symbol} headline",
                            "summary": "summary",
                            "source": "Wire",
                            "url": "https://example.com",
                            "time_published": "20260321T103000",
                            "ticker_sentiment": [{"ticker": symbol}],
                        }
                    ]
                }
            ),
            global_news_loader=lambda _date, _lookback, _limit: __import__("json").dumps(
                {
                    "feed": [
                        {
                            "title": "macro headline",
                            "summary": "macro summary",
                            "source": "Wire",
                            "url": "https://example.com/macro",
                            "time_published": "20260321T120000",
                            "ticker_sentiment": [],
                        }
                    ]
                }
            ),
            fundamentals_loader=lambda symbol, as_of_date: {
                "ticker": symbol.upper(),
                "as_of_date": as_of_date,
                "company_name": "Test Corp",
                "cik": "0000000001",
                "filing": {"form": "10-Q", "filed": "2026-02-15", "report_date": "2026-01-31"},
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
                                "metrics": {
                                    "balance_sheet": {"assets": 5000.0},
                                    "cashflow": {"operating_cash_flow": 300.0},
                                    "income_statement": {"revenue": 123.0},
                                }[statement_type],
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

    def test_stock_news_and_fundamentals_tools_use_historical_provider(self):
        stock_output = get_stock_data.invoke(
            {"symbol": "NVDA", "start_date": "2026-03-20", "end_date": "2026-03-21"}
        )
        news_output = get_news.invoke(
            {"ticker": "NVDA", "start_date": "2026-03-20", "end_date": "2026-03-21"}
        )
        global_news_output = get_global_news.invoke(
            {"curr_date": "2026-03-21", "look_back_days": 7, "limit": 5}
        )
        fundamentals_output = get_fundamentals.invoke(
            {"ticker": "NVDA", "curr_date": "2026-03-21"}
        )

        stock_payload = json.loads(stock_output)
        news_payload = json.loads(news_output)
        global_news_payload = json.loads(global_news_output)
        fundamentals_payload = json.loads(fundamentals_output)

        self.assertEqual(stock_payload["status"], "ok")
        self.assertEqual(stock_payload["bar_count"], 2)
        self.assertEqual(news_payload["articles"][0]["title"], "NVDA headline")
        self.assertEqual(global_news_payload["articles"][0]["title"], "macro headline")
        self.assertEqual(fundamentals_payload["metrics"]["revenue"], 123.0)

    def test_indicator_and_unsafe_statement_tools_respect_historical_mode(self):
        indicator_output = get_indicators.invoke(
            {
                "symbol": "NVDA",
                "indicator": "rsi",
                "curr_date": "2026-03-21",
                "look_back_days": 2,
            }
        )
        balance_sheet_output = get_balance_sheet.invoke(
            {"ticker": "NVDA", "freq": "quarterly", "curr_date": "2026-03-21"}
        )
        cashflow_output = get_cashflow.invoke(
            {"ticker": "NVDA", "freq": "quarterly", "curr_date": "2026-03-21"}
        )
        income_statement_output = get_income_statement.invoke(
            {"ticker": "NVDA", "freq": "quarterly", "curr_date": "2026-03-21"}
        )

        indicator_payload = json.loads(indicator_output)
        balance_sheet_payload = json.loads(balance_sheet_output)
        cashflow_payload = json.loads(cashflow_output)
        income_statement_payload = json.loads(income_statement_output)

        self.assertEqual(indicator_payload["indicator"], "rsi")
        self.assertEqual(balance_sheet_payload["statement"]["assets"], 5000.0)
        self.assertEqual(cashflow_payload["statement"]["operating_cash_flow"], 300.0)
        self.assertEqual(income_statement_payload["statement"]["revenue"], 123.0)


if __name__ == "__main__":
    unittest.main()
