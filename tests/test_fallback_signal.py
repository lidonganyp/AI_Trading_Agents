import unittest

import pandas as pd

from tradingagents.dataflows import HistoricalDataProvider
from tradingagents.signals.fallback import RuleBasedSignalProvider


def _uptrend_price_loader(_symbol: str, _as_of: str) -> pd.DataFrame:
    rows = []
    price = 100.0
    for idx in range(80):
        rows.append(
            {
                "Date": (pd.Timestamp("2026-01-01") + pd.Timedelta(days=idx)).strftime("%Y-%m-%d"),
                "Open": price,
                "High": price + 1,
                "Low": price - 1,
                "Close": price + 0.5,
                "Volume": 1000,
            }
        )
        price += 0.5
    return pd.DataFrame(rows)


def _downtrend_price_loader(_symbol: str, _as_of: str) -> pd.DataFrame:
    rows = []
    price = 140.0
    for idx in range(80):
        rows.append(
            {
                "Date": (pd.Timestamp("2026-01-01") + pd.Timedelta(days=idx)).strftime("%Y-%m-%d"),
                "Open": price,
                "High": price + 1,
                "Low": price - 1,
                "Close": price - 0.5,
                "Volume": 1000,
            }
        )
        price -= 0.5
    return pd.DataFrame(rows)


class FallbackSignalProviderTests(unittest.TestCase):
    def test_uptrend_generates_buy_signal(self):
        provider = RuleBasedSignalProvider(
            historical_provider_factory=lambda: HistoricalDataProvider(
                config={"data_vendors": {"core_stock_apis": "yfinance", "news_data": "alpha_vantage"}},
                price_loader=_uptrend_price_loader,
                news_loader=lambda *_args: "{}",
            )
        )

        signal = provider.signal_for_date("NVDA", "2026-03-20")

        self.assertEqual(signal.rating.value, "BUY")
        self.assertEqual(signal.metadata["source"], "fallback_rule")

    def test_downtrend_generates_sell_signal(self):
        provider = RuleBasedSignalProvider(
            historical_provider_factory=lambda: HistoricalDataProvider(
                config={"data_vendors": {"core_stock_apis": "yfinance", "news_data": "alpha_vantage"}},
                price_loader=_downtrend_price_loader,
                news_loader=lambda *_args: "{}",
            )
        )

        signal = provider.signal_for_date("NVDA", "2026-03-20")

        self.assertEqual(signal.rating.value, "SELL")


if __name__ == "__main__":
    unittest.main()
