import unittest

from tradingagents.live import YFinanceLiveMarketDataFeed


class LiveMarketDataTests(unittest.TestCase):
    def test_get_quotes_normalizes_yfinance_payload(self):
        feed = YFinanceLiveMarketDataFeed(
            quote_loader=lambda symbol: {
                "lastPrice": 123.45 if symbol == "NVDA" else 99.9,
                "open": 120.0,
                "previousClose": 121.0,
            }
        )

        quotes = feed.get_quotes(["nvda"])

        self.assertIn("NVDA", quotes)
        self.assertEqual(quotes["NVDA"]["symbol"], "NVDA")
        self.assertEqual(quotes["NVDA"]["price"], 123.45)
        self.assertEqual(quotes["NVDA"]["open"], 120.0)
        self.assertEqual(quotes["NVDA"]["previous_close"], 121.0)

    def test_get_quotes_requires_price(self):
        feed = YFinanceLiveMarketDataFeed(quote_loader=lambda _symbol: {"open": 100.0})

        with self.assertRaises(ValueError):
            feed.get_quotes(["AAPL"])


if __name__ == "__main__":
    unittest.main()
