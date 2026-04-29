import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from tradingagents.agents.utils.agent_states import InvestDebateState, RiskDebateState
from tradingagents.graph.conditional_logic import ConditionalLogic
from tradingagents.graph.propagation import Propagator
from tradingagents.graph.setup import GraphSetup


class GraphCompressedModeTests(unittest.TestCase):
    def test_compressed_mode_skips_research_and_risk_debators(self):
        calls = {
            "market": 0,
            "research_manager": 0,
            "trader": 0,
            "portfolio_manager": 0,
            "bull": 0,
            "bear": 0,
            "aggressive": 0,
            "conservative": 0,
            "neutral": 0,
        }

        def market_node(_state):
            calls["market"] += 1
            return {"messages": [AIMessage(content="market")], "market_report": "market"}

        def clear_node(_state):
            return {"messages": [AIMessage(content="continue")]}

        def research_manager_node(state):
            calls["research_manager"] += 1
            return {
                "investment_debate_state": {
                    **state["investment_debate_state"],
                    "judge_decision": "buy",
                    "current_response": "buy",
                },
                "investment_plan": "plan",
            }

        def trader_node(_state):
            calls["trader"] += 1
            return {
                "messages": [AIMessage(content="trader")],
                "trader_investment_plan": "trader plan",
                "trader_signal": {},
                "sender": "Trader",
            }

        def portfolio_manager_node(state):
            calls["portfolio_manager"] += 1
            return {
                "risk_debate_state": {
                    **state["risk_debate_state"],
                    "judge_decision": "buy",
                },
                "final_trade_decision": "buy",
                "final_trade_signal": {},
            }

        def _unexpected(name):
            def node(_state):
                calls[name] += 1
                return {}

            return node

        with patch("tradingagents.graph.setup.create_market_analyst", return_value=market_node), patch(
            "tradingagents.graph.setup.create_msg_delete", return_value=clear_node
        ), patch(
            "tradingagents.graph.setup.create_research_manager", return_value=research_manager_node
        ), patch(
            "tradingagents.graph.setup.create_trader", return_value=trader_node
        ), patch(
            "tradingagents.graph.setup.create_portfolio_manager", return_value=portfolio_manager_node
        ), patch(
            "tradingagents.graph.setup.create_bull_researcher", return_value=_unexpected("bull")
        ), patch(
            "tradingagents.graph.setup.create_bear_researcher", return_value=_unexpected("bear")
        ), patch(
            "tradingagents.graph.setup.create_aggressive_debator", return_value=_unexpected("aggressive")
        ), patch(
            "tradingagents.graph.setup.create_conservative_debator", return_value=_unexpected("conservative")
        ), patch(
            "tradingagents.graph.setup.create_neutral_debator", return_value=_unexpected("neutral")
        ):
            setup = GraphSetup(
                quick_thinking_llm=object(),
                deep_thinking_llm=object(),
                tool_nodes={"market": (lambda _state: {"messages": [AIMessage(content="tool")]})},
                bull_memory=None,
                bear_memory=None,
                trader_memory=None,
                invest_judge_memory=None,
                portfolio_manager_memory=None,
                conditional_logic=ConditionalLogic(max_debate_rounds=0, max_risk_discuss_rounds=0),
                graph_execution_mode="compressed",
            )
            graph = setup.setup_graph(selected_analysts=["market"])
            state = Propagator().create_initial_state("NVDA", "2026-03-27")
            result = graph.invoke(state, {"recursion_limit": 20})

        self.assertEqual(calls["market"], 1)
        self.assertEqual(calls["research_manager"], 1)
        self.assertEqual(calls["trader"], 1)
        self.assertEqual(calls["portfolio_manager"], 1)
        self.assertEqual(calls["bull"], 0)
        self.assertEqual(calls["bear"], 0)
        self.assertEqual(calls["aggressive"], 0)
        self.assertEqual(calls["conservative"], 0)
        self.assertEqual(calls["neutral"], 0)
        self.assertEqual(result["final_trade_decision"], "buy")


if __name__ == "__main__":
    unittest.main()
