import unittest
from unittest.mock import patch

from tradingagents.dataflows import interface


class DataflowInterfaceTests(unittest.TestCase):
    def test_route_to_vendor_raises_when_all_vendors_fail(self):
        original = interface.VENDOR_METHODS["get_stock_data"]
        try:
            interface.VENDOR_METHODS["get_stock_data"] = {
                "alpha_vantage": lambda *args, **kwargs: (_ for _ in ()).throw(
                    RuntimeError("av failed")
                ),
                "yfinance": lambda *args, **kwargs: (_ for _ in ()).throw(
                    RuntimeError("yf failed")
                ),
            }
            with patch(
                "tradingagents.dataflows.interface.get_config",
                return_value={
                    "data_vendors": {"core_stock_apis": "alpha_vantage,yfinance"},
                    "tool_vendors": {},
                },
            ):
                with self.assertRaises(interface.DataVendorError) as ctx:
                    interface.route_to_vendor(
                        "get_stock_data",
                        "NVDA",
                        "2026-03-01",
                        "2026-03-27",
                    )
        finally:
            interface.VENDOR_METHODS["get_stock_data"] = original

        message = str(ctx.exception)
        self.assertIn("av failed", message)
        self.assertIn("yf failed", message)


if __name__ == "__main__":
    unittest.main()
