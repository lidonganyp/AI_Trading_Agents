import unittest

from cli.utils import normalize_ticker_symbol
from tradingagents.agents.utils.agent_utils import build_instrument_context
from tradingagents.dataflows.ticker_utils import normalize_vendor_args, normalize_vendor_ticker


class TickerSymbolHandlingTests(unittest.TestCase):
    def test_normalize_ticker_symbol_preserves_exchange_suffix(self):
        self.assertEqual(normalize_ticker_symbol(" cnc.to "), "CNC.TO")

    def test_normalize_ticker_symbol_compacts_exchange_prefix_spacing(self):
        self.assertEqual(normalize_ticker_symbol(" xshe: 300454 "), "XSHE:300454")

    def test_build_instrument_context_mentions_exact_symbol(self):
        context = build_instrument_context("7203.T")
        self.assertIn("7203.T", context)
        self.assertIn("exchange suffix", context)

    def test_normalize_vendor_ticker_for_shenzhen_exchange_prefix(self):
        self.assertEqual(normalize_vendor_ticker("XSHE:300454", "yfinance"), "300454.SZ")
        self.assertEqual(normalize_vendor_ticker("XSHE:300454", "alpha_vantage"), "300454.SZ")

    def test_normalize_vendor_ticker_for_shanghai_exchange_prefix(self):
        self.assertEqual(normalize_vendor_ticker("XSHG:600519", "yfinance"), "600519.SS")
        self.assertEqual(normalize_vendor_ticker("XSHG:600519", "alpha_vantage"), "600519.SS")

    def test_normalize_vendor_args_only_rewrites_ticker_methods(self):
        self.assertEqual(
            normalize_vendor_args("get_stock_data", "yfinance", ("XSHE:300454", "2026-03-01", "2026-03-25")),
            ("300454.SZ", "2026-03-01", "2026-03-25"),
        )
        self.assertEqual(
            normalize_vendor_args("get_global_news", "yfinance", ("2026-03-25", 7, 5)),
            ("2026-03-25", 7, 5),
        )


if __name__ == "__main__":
    unittest.main()
