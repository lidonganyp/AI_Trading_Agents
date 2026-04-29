import json
import unittest

from tradingagents.agents.utils.tool_compaction import (
    compact_fundamentals_output,
    compact_indicator_output,
    compact_news_output,
    compact_statement_output,
    compact_stock_data_output,
)


class ToolCompactionTests(unittest.TestCase):
    def test_compact_stock_data_output_returns_summary_json(self):
        raw = (
            "# Stock data for NVDA from 2026-03-20 to 2026-03-21\n\n"
            "Date,Open,High,Low,Close,Volume\n"
            "2026-03-20,100,110,95,105,1000\n"
            "2026-03-21,106,112,104,111,1200\n"
        )
        payload = json.loads(compact_stock_data_output(raw))

        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["bar_count"], 2)
        self.assertEqual(payload["latest_bar"]["close"], 111.0)

    def test_compact_indicator_output_returns_latest_and_recent(self):
        raw = (
            "## rsi values from 2026-03-19 to 2026-03-21:\n\n"
            "2026-03-19: 50.0\n"
            "2026-03-20: 55.0\n"
            "2026-03-21: 60.0\n\n"
            "RSI description"
        )
        payload = json.loads(compact_indicator_output(raw))

        self.assertEqual(payload["indicator"], "rsi")
        self.assertEqual(payload["latest"]["value"], 60.0)
        self.assertEqual(len(payload["recent"]), 3)

    def test_compact_news_output_parses_alpha_vantage_json(self):
        raw = json.dumps(
            {
                "feed": [
                    {
                        "title": "Headline",
                        "time_published": "20260321T120000",
                        "source": "Wire",
                        "summary": "Summary",
                        "overall_sentiment_label": "Neutral",
                    }
                ]
            }
        )
        payload = json.loads(compact_news_output(raw))

        self.assertEqual(payload["article_count"], 1)
        self.assertEqual(payload["articles"][0]["title"], "Headline")

    def test_compact_fundamentals_output_parses_key_value_text(self):
        raw = (
            "# Company Fundamentals for NVDA\n\n"
            "Name: NVIDIA\n"
            "Market Cap: 100\n"
            "Revenue (TTM): 50\n"
        )
        payload = json.loads(compact_fundamentals_output(raw))

        self.assertEqual(payload["metrics"]["Name"], "NVIDIA")
        self.assertEqual(payload["metrics"]["Market Cap"], 100.0)

    def test_compact_statement_output_parses_json_report(self):
        raw = json.dumps(
            {
                "quarterlyReports": [
                    {
                        "fiscalDateEnding": "2026-01-31",
                        "totalAssets": "5000",
                        "totalLiabilities": "1000",
                    }
                ]
            }
        )
        payload = json.loads(compact_statement_output(raw))

        self.assertEqual(payload["statement"]["fiscalDateEnding"], "2026-01-31")
        self.assertEqual(payload["statement"]["totalAssets"], "5000")


if __name__ == "__main__":
    unittest.main()
