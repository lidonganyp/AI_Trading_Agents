import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from tradingagents.graph.conditional_logic import ConditionalLogic
from tradingagents.graph.propagation import Propagator
from tradingagents.graph.setup import GraphSetup


class GraphDirectModeTests(unittest.TestCase):
    def test_direct_mode_routes_from_analysts_to_direct_portfolio_manager(self):
        calls = {"market": 0, "direct_pm": 0, "research_manager": 0, "trader": 0}

        def market_node(_state):
            calls["market"] += 1
            return {"messages": [AIMessage(content="market")], "market_report": "market"}

        def clear_node(_state):
            return {"messages": [AIMessage(content="continue")]}

        def direct_pm_node(state):
            calls["direct_pm"] += 1
            return {
                "final_trade_decision": "buy",
                "final_trade_signal": {},
                "risk_debate_state": {
                    **state["risk_debate_state"],
                    "judge_decision": "buy",
                },
            }

        def _unused(name):
            def node(_state):
                calls[name] += 1
                return {}

            return node

        with patch("tradingagents.graph.setup.create_market_analyst", return_value=market_node), patch(
            "tradingagents.graph.setup.create_msg_delete", return_value=clear_node
        ), patch(
            "tradingagents.graph.setup.create_direct_portfolio_manager", return_value=direct_pm_node
        ), patch(
            "tradingagents.graph.setup.create_research_manager", return_value=_unused("research_manager")
        ), patch(
            "tradingagents.graph.setup.create_trader", return_value=_unused("trader")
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
                graph_execution_mode="direct",
            )
            graph = setup.setup_graph(selected_analysts=["market"])
            state = Propagator().create_initial_state("NVDA", "2026-03-27")
            result = graph.invoke(state, {"recursion_limit": 20})

        self.assertEqual(calls["market"], 1)
        self.assertEqual(calls["direct_pm"], 1)
        self.assertEqual(calls["research_manager"], 0)
        self.assertEqual(calls["trader"], 0)
        self.assertEqual(result["final_trade_decision"], "buy")
        self.assertEqual(result["investment_plan"], "")
        self.assertEqual(result["trader_investment_plan"], "")
