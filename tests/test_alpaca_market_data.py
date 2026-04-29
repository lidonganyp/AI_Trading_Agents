import unittest

from tradingagents.live import AlpacaLiveMarketDataFeed


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, payload):
        self.headers = {}
        self.payload = payload

    def get(self, url, params=None, timeout=30):
        return _FakeResponse(self.payload)


class AlpacaLiveMarketDataTests(unittest.TestCase):
    def test_get_quotes_normalizes_snapshot_payload(self):
        payload = {
            "snapshots": {
                "NVDA": {
                    "latestTrade": {"p": 910.5},
                    "dailyBar": {"o": 900.0, "c": 912.0},
                    "prevDailyBar": {"c": 895.0},
                }
            }
        }
        feed = AlpacaLiveMarketDataFeed(
            api_key="key",
            secret_key="secret",
            session=_FakeSession(payload),
        )

        quotes = feed.get_quotes(["NVDA"])

        self.assertEqual(quotes["NVDA"]["price"], 910.5)
        self.assertEqual(quotes["NVDA"]["open"], 900.0)
        self.assertEqual(quotes["NVDA"]["previous_close"], 895.0)


if __name__ == "__main__":
    unittest.main()
