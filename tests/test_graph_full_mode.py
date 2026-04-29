import tempfile
import time
import unittest
from datetime import date
from pathlib import Path
from types import MethodType
from unittest.mock import patch

from langchain_core.messages import AIMessage

from tradingagents.dataflows.utils import get_current_date
from tradingagents.graph.conditional_logic import ConditionalLogic
from tradingagents.graph.propagation import Propagator
from tradingagents.graph.setup import GraphSetup
from tradingagents.graph.trading_graph import TradingAgentsGraph


class GraphFullModeTests(unittest.TestCase):
    def test_full_mode_routes_through_bull_bear_and_risk_stages(self):
        calls = {
            "market": 0,
            "bull": 0,
            "bear": 0,
            "research_manager": 0,
            "trader": 0,
            "aggressive": 0,
            "portfolio_manager": 0,
        }

        def market_node(_state):
            calls["market"] += 1
            return {"messages": [AIMessage(content="market")], "market_report": "market"}

        def clear_node(_state):
            return {"messages": [AIMessage(content="continue")]}

        def bull_node(state):
            calls["bull"] += 1
            return {
                "investment_debate_state": {
                    **state["investment_debate_state"],
                    "history": "bull",
                    "bull_history": "bull",
                    "current_response": "Bull case",
                    "count": state["investment_debate_state"]["count"] + 1,
                }
            }

        def bear_node(state):
            calls["bear"] += 1
            return {
                "investment_debate_state": {
                    **state["investment_debate_state"],
                    "history": "bull\nbear",
                    "bear_history": "bear",
                    "current_response": "Bear case",
                    "count": state["investment_debate_state"]["count"] + 1,
                }
            }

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

        def aggressive_node(state):
            calls["aggressive"] += 1
            return {
                "risk_debate_state": {
                    **state["risk_debate_state"],
                    "history": "risk",
                    "aggressive_history": "risk",
                    "latest_speaker": "Aggressive",
                    "current_aggressive_response": "risk",
                    "count": state["risk_debate_state"]["count"] + 1,
                }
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

        def _unused(_state):
            return {}

        with patch("tradingagents.graph.setup.create_market_analyst", return_value=market_node), patch(
            "tradingagents.graph.setup.create_msg_delete", return_value=clear_node
        ), patch(
            "tradingagents.graph.setup.create_bull_researcher", return_value=bull_node
        ), patch(
            "tradingagents.graph.setup.create_bear_researcher", return_value=bear_node
        ), patch(
            "tradingagents.graph.setup.create_research_manager", return_value=research_manager_node
        ), patch(
            "tradingagents.graph.setup.create_trader", return_value=trader_node
        ), patch(
            "tradingagents.graph.setup.create_aggressive_debator", return_value=aggressive_node
        ), patch(
            "tradingagents.graph.setup.create_conservative_debator", return_value=_unused
        ), patch(
            "tradingagents.graph.setup.create_neutral_debator", return_value=_unused
        ), patch(
            "tradingagents.graph.setup.create_portfolio_manager", return_value=portfolio_manager_node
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
                conditional_logic=ConditionalLogic(max_debate_rounds=1, max_risk_discuss_rounds=0),
                graph_execution_mode="full",
            )
            graph = setup.setup_graph(selected_analysts=["market"])
            state = Propagator().create_initial_state("NVDA", "2026-03-29")
            result = graph.invoke(state, {"recursion_limit": 20})

        self.assertEqual(calls["market"], 1)
        self.assertEqual(calls["bull"], 1)
        self.assertEqual(calls["bear"], 1)
        self.assertEqual(calls["research_manager"], 1)
        self.assertEqual(calls["trader"], 1)
        self.assertEqual(calls["aggressive"], 1)
        self.assertEqual(calls["portfolio_manager"], 1)
        self.assertEqual(result["final_trade_decision"], "buy")

    def test_run_parallel_analysts_uses_checkpoint_and_parallelism(self):
        graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
        graph.selected_analysts = ["market", "news"]
        graph.graph_execution_mode = "full"

        with tempfile.TemporaryDirectory() as temp_dir:
            graph.config = {
                "project_dir": str(Path(temp_dir) / "tradingagents"),
                "results_dir": str(Path(temp_dir) / "results"),
                "llm_provider": "openai",
                "deep_think_llm": "deep",
                "quick_think_llm": "quick",
                "max_debate_rounds": 1,
                "max_risk_discuss_rounds": 1,
            }
            calls: list[str] = []

            def fake_run_single_analyst(self, analyst_type, company_name, trade_date):
                calls.append(analyst_type)
                time.sleep(0.25)
                field = "market_report" if analyst_type == "market" else "news_report"
                return {field: f"{analyst_type}:{company_name}:{trade_date}"}

            graph._run_single_analyst = MethodType(fake_run_single_analyst, graph)
            state = Propagator().create_initial_state("NVDA", "2026-03-29")
            profile = {}

            started = time.perf_counter()
            TradingAgentsGraph._run_parallel_analysts(
                graph, state, "NVDA", "2026-03-27", profile
            )
            duration = time.perf_counter() - started

            checkpoint = TradingAgentsGraph._load_stage_checkpoint(
                graph, "NVDA", "2026-03-27"
            )

            self.assertLess(duration, 0.45)
            self.assertCountEqual(calls, ["market", "news"])
            self.assertEqual(state["market_report"], "market:NVDA:2026-03-27")
            self.assertEqual(state["news_report"], "news:NVDA:2026-03-27")
            self.assertEqual(
                checkpoint["market_report"],
                "market:NVDA:2026-03-27",
            )
            self.assertEqual(
                checkpoint["news_report"],
                "news:NVDA:2026-03-27",
            )
            self.assertIn("analyst_stage_duration_seconds", profile)
            self.assertIn("analyst_stages", profile)
            self.assertFalse(profile["analyst_stages"]["market"]["checkpoint_hit"])
            self.assertIn("snapshot_cache_status_counts", profile)

            resumed_state = Propagator().create_initial_state("NVDA", "2026-03-27")
            resumed_state.update(checkpoint)
            resumed_profile = {}

            def fail_if_called(self, analyst_type, company_name, trade_date):
                raise AssertionError(f"unexpected rerun for {analyst_type}")

            graph._run_single_analyst = MethodType(fail_if_called, graph)
            TradingAgentsGraph._run_parallel_analysts(
                graph, resumed_state, "NVDA", "2026-03-27", resumed_profile
            )
            self.assertTrue(resumed_profile["analyst_stages"]["market"]["checkpoint_hit"])
            self.assertEqual(resumed_profile["analyst_stage_duration_seconds"], 0.0)

    def test_single_round_investment_debate_runs_openers_in_parallel(self):
        graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
        graph.selected_analysts = ["market", "social", "news", "fundamentals"]
        graph.graph_execution_mode = "full"
        graph.conditional_logic = ConditionalLogic(max_debate_rounds=1, max_risk_discuss_rounds=1)
        graph.quick_thinking_llm = object()
        graph.deep_thinking_llm = object()
        graph.bull_memory = object()
        graph.bear_memory = object()
        graph.invest_judge_memory = object()

        with tempfile.TemporaryDirectory() as temp_dir:
            graph.config = {
                "project_dir": str(Path(temp_dir) / "tradingagents"),
                "results_dir": str(Path(temp_dir) / "results"),
                "llm_provider": "openai",
                "deep_think_llm": "deep",
                "quick_think_llm": "quick",
                "max_debate_rounds": 1,
                "max_risk_discuss_rounds": 1,
            }
            state = Propagator().create_initial_state("NVDA", "2026-03-29")
            state["market_report"] = '{"bias":"bearish"}'
            state["analysis_packet"] = '{"market":{"bias":"bearish"}}'
            profile = {}

            def bull_node(_state):
                time.sleep(0.25)
                return {
                    "investment_debate_state": {
                        "history": "bull",
                        "bull_history": "bull",
                        "bear_history": "",
                        "current_response": "Bull Analyst JSON: bull",
                        "judge_decision": "",
                        "count": 1,
                    }
                }

            def bear_node(_state):
                time.sleep(0.25)
                return {
                    "investment_debate_state": {
                        "history": "bear",
                        "bull_history": "",
                        "bear_history": "bear",
                        "current_response": "Bear Analyst JSON: bear",
                        "judge_decision": "",
                        "count": 1,
                    }
                }

            def research_manager_node(state):
                return {
                    "investment_debate_state": {
                        **state["investment_debate_state"],
                        "judge_decision": "manager",
                    },
                    "investment_plan": "manager",
                }

            with patch("tradingagents.graph.trading_graph.create_bull_researcher", return_value=bull_node), patch(
                "tradingagents.graph.trading_graph.create_bear_researcher", return_value=bear_node
            ), patch(
                "tradingagents.graph.trading_graph.create_research_manager", return_value=research_manager_node
            ):
                started = time.perf_counter()
                TradingAgentsGraph._run_investment_debate_stage(
                    graph, state, "NVDA", "2026-03-29", profile
                )
                duration = time.perf_counter() - started

            self.assertLess(duration, 0.45)
            self.assertEqual(state["investment_plan"], "manager")
            self.assertIn("Bull Analyst JSON: bull", state["investment_debate_state"]["history"])
            self.assertIn("Bear Analyst JSON: bear", state["investment_debate_state"]["history"])

    def test_investment_stage_short_circuits_hold_when_analysis_packet_is_structured(self):
        graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
        graph.selected_analysts = ["market", "news", "fundamentals"]
        graph.graph_execution_mode = "full"
        graph.conditional_logic = ConditionalLogic(max_debate_rounds=1, max_risk_discuss_rounds=1)
        graph.quick_thinking_llm = object()
        graph.deep_thinking_llm = object()
        graph.bull_memory = object()
        graph.bear_memory = object()
        graph.invest_judge_memory = object()

        with tempfile.TemporaryDirectory() as temp_dir:
            graph.config = {
                "project_dir": str(Path(temp_dir) / "tradingagents"),
                "results_dir": str(Path(temp_dir) / "results"),
                "llm_provider": "openai",
                "deep_think_llm": "deep",
                "quick_think_llm": "quick",
                "max_debate_rounds": 1,
                "max_risk_discuss_rounds": 1,
            }
            current_trade_date = get_current_date()
            state = Propagator().create_initial_state("NVDA", current_trade_date)
            state["market_report"] = (
                '{"bias":"bearish","confidence":0.45,"action":"underweight",'
                '"signals":["Weak RSI"],"risks":["trend weak"]}'
            )
            state["news_report"] = (
                '{"bias":"bullish","confidence":0.55,"action":"watch",'
                '"company_drivers":["steady demand"],"risks":["macro uncertainty"]}'
            )
            state["fundamentals_report"] = """```json
{
  "bias": "bullish",
  "confidence": 0.8,
  "strengths": ["Strong revenue growth"],
  "weaknesses": ["High valuation"],
  "key_metrics": ["Revenue TTM: $100B"],
  "balance_sheet_view": "strong",
  "action": "hold"
}
```"""
            profile = {}

            with patch(
                "tradingagents.graph.trading_graph.create_bull_researcher",
                side_effect=AssertionError("bull researcher should not be called"),
            ), patch(
                "tradingagents.graph.trading_graph.create_bear_researcher",
                side_effect=AssertionError("bear researcher should not be called"),
            ), patch(
                "tradingagents.graph.trading_graph.create_research_manager",
                side_effect=AssertionError("research manager should not be called"),
            ):
                TradingAgentsGraph._run_investment_debate_stage(
                    graph, state, "NVDA", current_trade_date, profile
                )

            self.assertIn('"rating":"HOLD"', state["investment_plan"])
            self.assertEqual(profile["investment_short_circuit"], "analysis_packet_hold")

    def test_investment_stage_can_disable_current_date_short_circuit_via_config(self):
        graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
        graph.selected_analysts = ["market", "news", "fundamentals"]
        graph.graph_execution_mode = "full"
        graph.conditional_logic = ConditionalLogic(max_debate_rounds=0, max_risk_discuss_rounds=1)
        graph.quick_thinking_llm = object()
        graph.deep_thinking_llm = object()
        graph.bull_memory = object()
        graph.bear_memory = object()
        graph.invest_judge_memory = object()

        with tempfile.TemporaryDirectory() as temp_dir:
            graph.config = {
                "project_dir": str(Path(temp_dir) / "tradingagents"),
                "results_dir": str(Path(temp_dir) / "results"),
                "llm_provider": "openai",
                "deep_think_llm": "deep",
                "quick_think_llm": "quick",
                "max_debate_rounds": 0,
                "max_risk_discuss_rounds": 1,
                "enable_current_date_investment_short_circuit": False,
            }
            current_trade_date = get_current_date()
            state = Propagator().create_initial_state("NVDA", current_trade_date)
            state["market_report"] = '{"bias":"bearish","confidence":0.7,"action":"sell"}'
            state["news_report"] = '{"bias":"neutral","confidence":0.4,"action":"hold"}'
            state["fundamentals_report"] = '{"bias":"bullish","confidence":0.9,"action":"hold"}'
            profile = {}

            with patch(
                "tradingagents.graph.trading_graph.create_research_manager",
                return_value=lambda _state: {"investment_plan": "manager"},
            ):
                TradingAgentsGraph._run_investment_debate_stage(
                    graph, state, "NVDA", current_trade_date, profile
                )

            self.assertEqual(state["investment_plan"], "manager")
            self.assertNotIn("investment_short_circuit", profile)

    def test_single_round_risk_stage_runs_openers_in_parallel(self):
        graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
        graph.selected_analysts = ["market", "social", "news", "fundamentals"]
        graph.graph_execution_mode = "full"
        graph.conditional_logic = ConditionalLogic(max_debate_rounds=1, max_risk_discuss_rounds=1)
        graph.quick_thinking_llm = object()
        graph.deep_thinking_llm = object()
        graph.portfolio_manager_memory = object()

        with tempfile.TemporaryDirectory() as temp_dir:
            graph.config = {
                "project_dir": str(Path(temp_dir) / "tradingagents"),
                "results_dir": str(Path(temp_dir) / "results"),
                "llm_provider": "openai",
                "deep_think_llm": "deep",
                "quick_think_llm": "quick",
                "max_debate_rounds": 1,
                "max_risk_discuss_rounds": 1,
            }
            state = Propagator().create_initial_state("NVDA", "2026-03-27")
            state["analysis_packet"] = '{"market":{"bias":"bearish"}}'
            state["investment_plan"] = '{"rating":"SELL"}'
            state["trader_investment_plan"] = '{"rating":"SELL"}'
            profile = {}

            def aggressive_node(_state):
                time.sleep(0.25)
                return {
                    "risk_debate_state": {
                        "history": "agg",
                        "aggressive_history": "agg",
                        "conservative_history": "",
                        "neutral_history": "",
                        "latest_speaker": "Aggressive",
                        "current_aggressive_response": "Aggressive Analyst JSON: agg",
                        "current_conservative_response": "",
                        "current_neutral_response": "",
                        "judge_decision": "",
                        "count": 1,
                    }
                }

            def conservative_node(_state):
                time.sleep(0.25)
                return {
                    "risk_debate_state": {
                        "history": "con",
                        "aggressive_history": "",
                        "conservative_history": "con",
                        "neutral_history": "",
                        "latest_speaker": "Conservative",
                        "current_aggressive_response": "",
                        "current_conservative_response": "Conservative Analyst JSON: con",
                        "current_neutral_response": "",
                        "judge_decision": "",
                        "count": 1,
                    }
                }

            def neutral_node(_state):
                time.sleep(0.25)
                return {
                    "risk_debate_state": {
                        "history": "neu",
                        "aggressive_history": "",
                        "conservative_history": "",
                        "neutral_history": "neu",
                        "latest_speaker": "Neutral",
                        "current_aggressive_response": "",
                        "current_conservative_response": "",
                        "current_neutral_response": "Neutral Analyst JSON: neu",
                        "judge_decision": "",
                        "count": 1,
                    }
                }

            def portfolio_manager_node(state):
                return {
                    "risk_debate_state": {
                        **state["risk_debate_state"],
                        "judge_decision": "pm",
                    },
                    "final_trade_decision": "pm",
                    "final_trade_signal": {},
                }

            with patch("tradingagents.graph.trading_graph.create_aggressive_debator", return_value=aggressive_node), patch(
                "tradingagents.graph.trading_graph.create_conservative_debator", return_value=conservative_node
            ), patch(
                "tradingagents.graph.trading_graph.create_neutral_debator", return_value=neutral_node
            ), patch(
                "tradingagents.graph.trading_graph.create_portfolio_manager", return_value=portfolio_manager_node
            ):
                started = time.perf_counter()
                TradingAgentsGraph._run_risk_stage(
                    graph, state, "NVDA", "2026-03-27", profile
                )
                duration = time.perf_counter() - started

            self.assertLess(duration, 0.45)
            self.assertEqual(state["final_trade_decision"], "pm")
            self.assertIn("Aggressive Analyst JSON: agg", state["risk_debate_state"]["history"])
            self.assertIn("Conservative Analyst JSON: con", state["risk_debate_state"]["history"])
            self.assertIn("Neutral Analyst JSON: neu", state["risk_debate_state"]["history"])

    def test_risk_stage_short_circuits_when_trader_signal_is_hold(self):
        graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
        graph.selected_analysts = ["market", "news", "fundamentals"]
        graph.graph_execution_mode = "full"
        graph.conditional_logic = ConditionalLogic(max_debate_rounds=1, max_risk_discuss_rounds=1)
        graph.quick_thinking_llm = object()
        graph.deep_thinking_llm = object()
        graph.portfolio_manager_memory = object()

        with tempfile.TemporaryDirectory() as temp_dir:
            graph.config = {
                "project_dir": str(Path(temp_dir) / "tradingagents"),
                "results_dir": str(Path(temp_dir) / "results"),
                "llm_provider": "openai",
                "deep_think_llm": "deep",
                "quick_think_llm": "quick",
                "max_debate_rounds": 1,
                "max_risk_discuss_rounds": 1,
            }
            state = Propagator().create_initial_state("NVDA", "2026-03-27")
            state["snapshot_meta"] = {"market": {"cache_status": "hit"}}
            state["trader_signal"] = {
                "ticker": "NVDA",
                "rating": "HOLD",
                "confidence": 0.74,
                "entry_timing": "no_action",
                "thesis": "No edge",
                "metadata": {"source": "trader"},
            }
            state["trader_investment_plan"] = '{"rating":"HOLD","confidence":0.74,"thesis":"No edge"}'
            profile = {}

            with patch(
                "tradingagents.graph.trading_graph.create_portfolio_manager",
                side_effect=AssertionError("portfolio manager should not be called"),
            ), patch(
                "tradingagents.graph.trading_graph.create_aggressive_debator",
                side_effect=AssertionError("aggressive debator should not be called"),
            ), patch(
                "tradingagents.graph.trading_graph.create_conservative_debator",
                side_effect=AssertionError("conservative debator should not be called"),
            ), patch(
                "tradingagents.graph.trading_graph.create_neutral_debator",
                side_effect=AssertionError("neutral debator should not be called"),
            ):
                TradingAgentsGraph._run_risk_stage(
                    graph, state, "NVDA", "2026-03-27", profile
                )

            self.assertEqual(state["final_trade_signal"]["rating"], "HOLD")
            self.assertEqual(
                state["final_trade_signal"]["metadata"]["mode"],
                "deterministic_from_trader_hold",
            )
            self.assertEqual(profile["risk_short_circuit"], "trader_hold")

    def test_risk_stage_can_disable_current_date_short_circuit_via_config(self):
        graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
        graph.selected_analysts = ["market", "news", "fundamentals"]
        graph.graph_execution_mode = "full"
        graph.conditional_logic = ConditionalLogic(max_debate_rounds=1, max_risk_discuss_rounds=0)
        graph.quick_thinking_llm = object()
        graph.deep_thinking_llm = object()
        graph.portfolio_manager_memory = object()

        with tempfile.TemporaryDirectory() as temp_dir:
            graph.config = {
                "project_dir": str(Path(temp_dir) / "tradingagents"),
                "results_dir": str(Path(temp_dir) / "results"),
                "llm_provider": "openai",
                "deep_think_llm": "deep",
                "quick_think_llm": "quick",
                "max_debate_rounds": 1,
                "max_risk_discuss_rounds": 0,
                "enable_current_date_risk_short_circuit": False,
            }
            state = Propagator().create_initial_state("NVDA", date.today().strftime("%Y-%m-%d"))
            state["trader_signal"] = {
                "ticker": "NVDA",
                "rating": "HOLD",
                "confidence": 0.74,
                "entry_timing": "no_action",
                "thesis": "No edge",
            }
            state["trader_investment_plan"] = '{"rating":"HOLD","confidence":0.74,"thesis":"No edge"}'
            profile = {}

            with patch(
                "tradingagents.graph.trading_graph.create_portfolio_manager",
                return_value=lambda _state: {
                    "final_trade_decision": "pm",
                    "final_trade_signal": {},
                },
            ):
                TradingAgentsGraph._run_risk_stage(
                    graph, state, "NVDA", date.today().strftime("%Y-%m-%d"), profile
                )

            self.assertEqual(state["final_trade_decision"], "pm")
            self.assertNotIn("risk_short_circuit", profile)

    def test_risk_stage_short_circuit_preserves_learning_driven_underweight(self):
        graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
        graph.selected_analysts = ["market", "news", "fundamentals"]
        graph.graph_execution_mode = "full"
        graph.conditional_logic = ConditionalLogic(max_debate_rounds=1, max_risk_discuss_rounds=0)
        graph.quick_thinking_llm = object()
        graph.deep_thinking_llm = object()
        graph.portfolio_manager_memory = object()

        with tempfile.TemporaryDirectory() as temp_dir:
            graph.config = {
                "project_dir": str(Path(temp_dir) / "tradingagents"),
                "results_dir": str(Path(temp_dir) / "results"),
                "llm_provider": "openai",
                "deep_think_llm": "deep",
                "quick_think_llm": "quick",
                "max_debate_rounds": 1,
                "max_risk_discuss_rounds": 0,
                "enable_current_date_risk_short_circuit": True,
            }
            state = Propagator().create_initial_state("AMD", date.today().strftime("%Y-%m-%d"))
            state["trader_signal"] = {
                "ticker": "AMD",
                "rating": "HOLD",
                "confidence": 0.5,
                "entry_timing": "no_action",
                "thesis": "Trader remains neutral.",
                "metadata": {"source": "trader"},
            }
            state["trader_investment_plan"] = '{"rating":"HOLD","confidence":0.5,"thesis":"Trader remains neutral."}'
            state["learning_context"] = {
                "available": True,
                "preferred_direction": "short",
                "summary": "preferred=short",
                "long_case": {
                    "directional_success_probability": 0.02,
                    "expected_return": -0.03,
                },
                "short_case": {
                    "directional_success_probability": 0.67,
                    "expected_return": 0.04,
                },
            }
            profile = {}

            with patch(
                "tradingagents.graph.trading_graph.create_portfolio_manager",
                side_effect=AssertionError("portfolio manager should not be called"),
            ):
                TradingAgentsGraph._run_risk_stage(
                    graph, state, "AMD", date.today().strftime("%Y-%m-%d"), profile
                )

            self.assertEqual(state["final_trade_signal"]["rating"], "UNDERWEIGHT")
            self.assertEqual(state["final_trade_signal"]["target_weight_hint"], 0.0)
            self.assertEqual(
                state["final_trade_signal"]["metadata"]["mode"],
                "deterministic_from_trader_hold",
            )
            self.assertIn(
                "hold_downgraded_to_underweight_by_learning_context",
                state["final_trade_signal"]["metadata"]["learning_context"]["notes"],
            )
            self.assertEqual(profile["risk_short_circuit"], "trader_hold")

    def test_invoke_staged_mode_routes_direct_mode_through_direct_portfolio_stage(self):
        graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
        graph.selected_analysts = ["market", "news"]
        graph.graph_execution_mode = "direct"

        with tempfile.TemporaryDirectory() as temp_dir:
            graph.config = {
                "project_dir": str(Path(temp_dir) / "tradingagents"),
                "results_dir": str(Path(temp_dir) / "results"),
                "llm_provider": "openai",
                "deep_think_llm": "deep",
                "quick_think_llm": "quick",
                "max_debate_rounds": 0,
                "max_risk_discuss_rounds": 0,
            }
            calls: list[str] = []

            def fake_parallel(self, state, company_name, trade_date, profile):
                calls.append("analysts")
                state["market_report"] = "market"

            def fake_direct(self, state, company_name, trade_date, profile):
                calls.append("direct")
                state["final_trade_decision"] = "buy"

            def fail_if_called(*args, **kwargs):
                raise AssertionError("unexpected stage call")

            graph._run_parallel_analysts = MethodType(fake_parallel, graph)
            graph._run_direct_portfolio_stage = MethodType(fake_direct, graph)
            graph._run_investment_debate_stage = MethodType(fail_if_called, graph)
            graph._run_trader_stage = MethodType(fail_if_called, graph)
            graph._run_risk_stage = MethodType(fail_if_called, graph)

            state = Propagator().create_initial_state("NVDA", "2026-03-27")
            result = TradingAgentsGraph._invoke_staged_mode(graph, state)

        self.assertEqual(calls, ["analysts", "direct"])
        self.assertEqual(result["final_trade_decision"], "buy")
        self.assertEqual(result["execution_profile"]["mode"], "direct_staged")

    def test_invoke_staged_mode_routes_minimal_mode_without_trader_stage(self):
        graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
        graph.selected_analysts = ["market", "news"]
        graph.graph_execution_mode = "minimal"

        with tempfile.TemporaryDirectory() as temp_dir:
            graph.config = {
                "project_dir": str(Path(temp_dir) / "tradingagents"),
                "results_dir": str(Path(temp_dir) / "results"),
                "llm_provider": "openai",
                "deep_think_llm": "deep",
                "quick_think_llm": "quick",
                "max_debate_rounds": 0,
                "max_risk_discuss_rounds": 0,
            }
            calls: list[str] = []

            def fake_parallel(self, state, company_name, trade_date, profile):
                calls.append("analysts")
                state["market_report"] = "market"

            def fake_investment(self, state, company_name, trade_date, profile):
                calls.append("investment")
                state["investment_plan"] = "plan"

            def fake_minimal(self, state, company_name, trade_date, profile):
                calls.append("minimal_portfolio")
                state["final_trade_decision"] = "buy"

            def fail_if_called(*args, **kwargs):
                raise AssertionError("unexpected stage call")

            graph._run_parallel_analysts = MethodType(fake_parallel, graph)
            graph._run_investment_debate_stage = MethodType(fake_investment, graph)
            graph._run_minimal_portfolio_stage = MethodType(fake_minimal, graph)
            graph._run_trader_stage = MethodType(fail_if_called, graph)
            graph._run_risk_stage = MethodType(fail_if_called, graph)

            state = Propagator().create_initial_state("NVDA", "2026-03-27")
            result = TradingAgentsGraph._invoke_staged_mode(graph, state)

        self.assertEqual(calls, ["analysts", "investment", "minimal_portfolio"])
        self.assertEqual(result["final_trade_decision"], "buy")
        self.assertEqual(result["execution_profile"]["mode"], "minimal_staged")


if __name__ == "__main__":
    unittest.main()
