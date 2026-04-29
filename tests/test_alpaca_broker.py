import unittest

from tradingagents.live import AlpacaReadOnlyBroker


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self):
        self.headers = {}
        self.responses = {}

    def get(self, url, timeout=30):
        return _FakeResponse(self.responses[url])


class AlpacaReadOnlyBrokerTests(unittest.TestCase):
    def test_get_account_snapshot_and_positions(self):
        session = _FakeSession()
        session.responses["https://paper-api.alpaca.markets/v2/account"] = {
            "account_number": "ABC123",
            "status": "ACTIVE",
            "cash": "10000",
            "equity": "12000",
            "portfolio_value": "12000",
            "long_market_value": "2000",
            "buying_power": "15000",
            "daytrade_count": 1,
            "trading_blocked": False,
        }
        session.responses["https://paper-api.alpaca.markets/v2/positions"] = [
            {
                "symbol": "NVDA",
                "qty": "5",
                "avg_entry_price": "100",
                "current_price": "110",
                "market_value": "550",
                "unrealized_pl": "50",
                "side": "long",
                "exchange": "NASDAQ",
                "asset_class": "us_equity",
            }
        ]

        broker = AlpacaReadOnlyBroker(
            api_key="key",
            secret_key="secret",
            session=session,
        )

        snapshot = broker.get_account_snapshot()
        positions = broker.get_positions()

        self.assertEqual(snapshot["account_number"], "ABC123")
        self.assertEqual(snapshot["nav"], 12000.0)
        self.assertEqual(len(positions), 1)
        self.assertEqual(positions[0]["ticker"], "NVDA")
        self.assertEqual(positions[0]["quantity"], 5.0)

    def test_base_url_accepts_trailing_v2_suffix(self):
        session = _FakeSession()
        session.responses["https://paper-api.alpaca.markets/v2/account"] = {
            "account_number": "ABC123",
            "status": "ACTIVE",
            "cash": "10000",
            "equity": "10000",
            "portfolio_value": "10000",
            "long_market_value": "0",
            "buying_power": "10000",
            "daytrade_count": 0,
            "trading_blocked": False,
        }
        session.responses["https://paper-api.alpaca.markets/v2/positions"] = []

        broker = AlpacaReadOnlyBroker(
            api_key="key",
            secret_key="secret",
            base_url="https://paper-api.alpaca.markets/v2",
            session=session,
        )

        snapshot = broker.get_account_snapshot()
        positions = broker.get_positions()

        self.assertEqual(snapshot["nav"], 10000.0)
        self.assertEqual(positions, [])


if __name__ == "__main__":
    unittest.main()
