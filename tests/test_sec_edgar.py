import unittest

from tradingagents.dataflows.sec_edgar import SECEdgarClient


class SECEdgarTests(unittest.TestCase):
    def test_get_fundamentals_snapshot_uses_filing_date_filtered_facts(self):
        company_tickers = {
            "0": {"ticker": "NVDA", "cik_str": 1045810, "title": "NVIDIA CORP"}
        }
        submissions = {
            "filings": {
                "recent": {
                    "form": ["10-Q", "10-Q"],
                    "filingDate": ["2026-02-15", "2026-05-15"],
                    "reportDate": ["2026-01-31", "2026-04-30"],
                    "accessionNumber": ["0001", "0002"],
                }
            }
        }
        companyfacts = {
            "facts": {
                "us-gaap": {
                    "Revenues": {
                        "units": {
                            "USD": [
                                {"val": 1000, "filed": "2026-02-15", "end": "2026-01-31", "form": "10-Q"},
                                {"val": 1500, "filed": "2026-05-15", "end": "2026-04-30", "form": "10-Q"},
                            ]
                        }
                    },
                    "NetIncomeLoss": {
                        "units": {
                            "USD": [
                                {"val": 250, "filed": "2026-02-15", "end": "2026-01-31", "form": "10-Q"},
                                {"val": 400, "filed": "2026-05-15", "end": "2026-04-30", "form": "10-Q"},
                            ]
                        }
                    },
                }
            }
        }

        payloads = {
            "https://www.sec.gov/files/company_tickers.json": company_tickers,
            "https://data.sec.gov/submissions/CIK0001045810.json": submissions,
            "https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json": companyfacts,
        }
        client = SECEdgarClient(
            cache_dir="/tmp/tradingagents-sec-edgar-test",
            user_agent="TradingAgentsTest/1.0 contact@example.com",
            get_json=lambda url: payloads[url],
        )

        snapshot = client.get_fundamentals_snapshot("NVDA", "2026-03-01")

        self.assertEqual(snapshot.ticker, "NVDA")
        self.assertEqual(snapshot.filing.filed, "2026-02-15")
        self.assertEqual(snapshot.metrics["revenue"], 1000.0)
        self.assertEqual(snapshot.metrics["net_income"], 250.0)

    def test_get_statement_snapshot_filters_metrics_by_statement_type(self):
        company_tickers = {
            "0": {"ticker": "NVDA", "cik_str": 1045810, "title": "NVIDIA CORP"}
        }
        submissions = {
            "filings": {
                "recent": {
                    "form": ["10-Q"],
                    "filingDate": ["2026-02-15"],
                    "reportDate": ["2026-01-31"],
                    "accessionNumber": ["0001"],
                }
            }
        }
        companyfacts = {
            "facts": {
                "us-gaap": {
                    "Assets": {"units": {"USD": [{"val": 5000, "filed": "2026-02-15", "end": "2026-01-31", "form": "10-Q"}]}},
                    "Liabilities": {"units": {"USD": [{"val": 2000, "filed": "2026-02-15", "end": "2026-01-31", "form": "10-Q"}]}},
                    "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": [{"val": 300, "filed": "2026-02-15", "end": "2026-01-31", "form": "10-Q"}]}},
                    "PaymentsToAcquirePropertyPlantAndEquipment": {"units": {"USD": [{"val": -50, "filed": "2026-02-15", "end": "2026-01-31", "form": "10-Q"}]}},
                }
            }
        }
        payloads = {
            "https://www.sec.gov/files/company_tickers.json": company_tickers,
            "https://data.sec.gov/submissions/CIK0001045810.json": submissions,
            "https://data.sec.gov/api/xbrl/companyfacts/CIK0001045810.json": companyfacts,
        }
        client = SECEdgarClient(
            cache_dir="/tmp/tradingagents-sec-edgar-test-statements",
            user_agent="TradingAgentsTest/1.0 contact@example.com",
            get_json=lambda url: payloads[url],
        )

        balance_sheet = client.get_statement_snapshot("NVDA", "2026-03-01", "balance_sheet")
        cashflow = client.get_statement_snapshot("NVDA", "2026-03-01", "cashflow")

        self.assertIn("assets", balance_sheet.metrics)
        self.assertNotIn("operating_cash_flow", balance_sheet.metrics)
        self.assertIn("operating_cash_flow", cashflow.metrics)
        self.assertIn("free_cash_flow", cashflow.metrics)


if __name__ == "__main__":
    unittest.main()
