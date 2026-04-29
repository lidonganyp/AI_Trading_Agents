import unittest

from tradingagents.graph.trading_graph import TradingAgentsGraph


class TradingGraphSignalOutputTests(unittest.TestCase):
    def test_get_structured_signal_uses_existing_payload(self):
        graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
        graph.graph_execution_mode = "full"

        signal = graph.get_structured_signal(
            {
                "company_of_interest": "NVDA",
                "final_trade_decision": "Narrative text",
                "final_trade_signal": {
                    "ticker": "NVDA",
                    "rating": "BUY",
                    "confidence": 0.81,
                    "entry_timing": "next_open",
                    "target_weight_hint": 0.12,
                    "holding_horizon_days": 5,
                    "stop_loss_pct": 0.05,
                    "take_profit_pct": 0.12,
                    "thesis": "Breakout setup",
                    "metadata": {"source": "portfolio_manager"},
                },
                "execution_profile": {
                    "mode": "full_staged",
                    "analyst_stage_duration_seconds": 1.23,
                    "total_duration_seconds": 4.56,
                },
                "learning_context": {
                    "available": True,
                    "preferred_direction": "long",
                    "summary": "preferred=long",
                },
            }
        )

        self.assertEqual(signal.ticker, "NVDA")
        self.assertEqual(signal.rating.value, "BUY")
        self.assertEqual(signal.metadata["source"], "portfolio_manager")
        self.assertEqual(signal.metadata["graph_execution_mode"], "full")
        self.assertEqual(
            signal.metadata["execution_profile"]["total_duration_seconds"],
            4.56,
        )
        self.assertEqual(signal.metadata["learning_context"]["preferred_direction"], "long")

    def test_get_structured_signal_falls_back_to_text_rating(self):
        graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
        graph.graph_execution_mode = "compressed"
        graph.process_signal = lambda full_signal, signal_payload=None: "SELL"

        signal = graph.get_structured_signal(
            {
                "company_of_interest": "TSLA",
                "final_trade_decision": "Text-only decision",
                "final_trade_signal": {},
            }
        )

        self.assertEqual(signal.ticker, "TSLA")
        self.assertEqual(signal.rating.value, "SELL")
        self.assertEqual(signal.metadata["source"], "fallback_from_text")
        self.assertEqual(signal.metadata["graph_execution_mode"], "compressed")


if __name__ == "__main__":
    unittest.main()
