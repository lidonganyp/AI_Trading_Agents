import os
import tempfile
import unittest

from tradingagents.sim import PaperTradingConfigError, load_paper_trading_config


class PaperTradingConfigTests(unittest.TestCase):
    def test_load_paper_trading_config_from_toml(self):
        payload = """
name = "demo-paper"
tickers = ["nvda", "msft"]
starting_cash = 100000
max_positions = 5
max_position_weight = 0.2
total_long_exposure = 0.8
min_confidence = 0.6

[schedule]
run_after_market_close = true
execution_timing = "next_open"
timezone = "America/New_York"
"""

        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "paper.toml")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(payload)

            config = load_paper_trading_config(path)

        self.assertEqual(config.name, "demo-paper")
        self.assertEqual(config.tickers, ["NVDA", "MSFT"])
        self.assertEqual(config.starting_cash, 100000.0)
        self.assertEqual(config.schedule.execution_timing, "next_open")

    def test_invalid_config_raises(self):
        payload = """
name = ""
tickers = []
starting_cash = 0
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "paper.toml")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(payload)

            with self.assertRaises(PaperTradingConfigError):
                load_paper_trading_config(path)


if __name__ == "__main__":
    unittest.main()
