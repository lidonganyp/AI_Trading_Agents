import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tradingagents.dataflows.alpha_vantage_stock import load_daily_stock_data


class AlphaVantageStockTests(unittest.TestCase):
    def test_load_daily_stock_data_refreshes_existing_cache_with_compact_updates(self):
        cached_csv = """Date,Open,High,Low,Close,Volume
2026-03-21,100,101,99,100.5,1000
2026-03-24,101,102,100,101.5,1100
"""
        compact_csv = """timestamp,open,high,low,close,volume
2026-03-25,102,103,101,102.5,1200
2026-03-26,103,104,102,103.5,1300
"""

        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            cache_path = cache_dir / "NVDA-AlphaVantage-daily-full.csv"
            cache_path.write_text(cached_csv, encoding="utf-8")

            with patch(
                "tradingagents.dataflows.alpha_vantage_stock.get_config",
                return_value={"data_cache_dir": str(cache_dir)},
            ), patch(
                "tradingagents.dataflows.alpha_vantage_stock._cache_refreshed_today",
                return_value=False,
            ), patch(
                "tradingagents.dataflows.alpha_vantage_stock._make_api_request",
                return_value=compact_csv,
            ):
                frame = load_daily_stock_data("NVDA")

            self.assertEqual(frame["Date"].iloc[-1].strftime("%Y-%m-%d"), "2026-03-26")
            self.assertEqual(len(frame), 4)
            self.assertIn("2026-03-26", cache_path.read_text(encoding="utf-8"))

    def test_load_daily_stock_data_falls_back_to_compact_when_full_is_premium_only(self):
        compact_csv = """timestamp,open,high,low,close,volume
2026-03-24,101,102,100,101.5,1100
2026-03-25,102,103,101,102.5,1200
"""

        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)

            with patch(
                "tradingagents.dataflows.alpha_vantage_stock.get_config",
                return_value={"data_cache_dir": str(cache_dir)},
            ), patch(
                "tradingagents.dataflows.alpha_vantage_stock._make_api_request",
                side_effect=[
                    ValueError("Alpha Vantage info response: outputsize=full is a premium feature"),
                    compact_csv,
                ],
            ):
                frame = load_daily_stock_data("NVDA")

            self.assertEqual(len(frame), 2)
            self.assertEqual(frame["Date"].iloc[-1].strftime("%Y-%m-%d"), "2026-03-25")

    def test_load_daily_stock_data_can_skip_stale_refresh_when_cache_exists(self):
        cached_csv = """Date,Open,High,Low,Close,Volume
2026-03-21,100,101,99,100.5,1000
2026-03-24,101,102,100,101.5,1100
"""

        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir)
            cache_path = cache_dir / "NVDA-AlphaVantage-daily-full.csv"
            cache_path.write_text(cached_csv, encoding="utf-8")

            with patch(
                "tradingagents.dataflows.alpha_vantage_stock.get_config",
                return_value={"data_cache_dir": str(cache_dir)},
            ), patch(
                "tradingagents.dataflows.alpha_vantage_stock._cache_refreshed_today",
                return_value=False,
            ), patch(
                "tradingagents.dataflows.alpha_vantage_stock._make_api_request",
            ) as mock_request:
                frame = load_daily_stock_data("NVDA", refresh_if_stale=False)

            self.assertEqual(len(frame), 2)
            self.assertEqual(frame["Date"].iloc[-1].strftime("%Y-%m-%d"), "2026-03-24")
            mock_request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
