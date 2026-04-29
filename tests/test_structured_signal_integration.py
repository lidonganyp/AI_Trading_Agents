import json
import unittest
from datetime import date
from unittest.mock import patch

from tradingagents.agents.analysts.fundamentals_analyst import create_fundamentals_analyst
from tradingagents.agents.analysts.market_analyst import create_market_analyst
from tradingagents.agents.analysts.news_analyst import create_news_analyst
from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.managers.research_manager import (
    build_hold_plan_from_analysis_packet,
    create_research_manager,
)
from tradingagents.agents.trader.trader import create_trader


class _FakeLLMResponse:
    def __init__(self, content: str):
        self.content = content


class _FakeLLM:
    def __init__(self, content: str):
        self._content = content
        self.last_messages = None

    def invoke(self, _messages):
        self.last_messages = _messages
        return _FakeLLMResponse(self._content)


class _FakeMemory:
    def get_memories(self, _situation, n_matches=2):
        return []


class _FailLLM:
    def invoke(self, _messages):
        raise AssertionError("LLM should not be used")


class _FakeTool:
    def __init__(self, payload: str):
        self._payload = payload

    def invoke(self, _args):
        return self._payload


class StructuredSignalIntegrationTests(unittest.TestCase):
    def test_trader_extracts_structured_signal_and_keeps_narrative(self):
        trader = create_trader(
            _FakeLLM(
                "Narrative analysis.\n"
                "<SIGNAL_JSON>\n"
                '{"ticker":"NVDA","rating":"BUY","confidence":0.8,"entry_timing":"next_open","target_weight_hint":0.12,"holding_horizon_days":5,"stop_loss_pct":0.05,"take_profit_pct":0.12,"thesis":"Momentum setup.","metadata":{"source":"trader"}}\n'
                "</SIGNAL_JSON>"
            ),
            _FakeMemory(),
        )

        result = trader(
            {
                "company_of_interest": "NVDA",
                "investment_plan": "Buy the breakout.",
                "market_report": "Market report",
                "sentiment_report": "Sentiment report",
                "news_report": "News report",
                "fundamentals_report": "Fundamentals report",
            }
        )

        self.assertEqual(result["trader_investment_plan"], "Narrative analysis.")
        self.assertEqual(result["trader_signal"]["ticker"], "NVDA")
        self.assertEqual(result["trader_signal"]["rating"], "BUY")

    def test_trader_can_build_signal_deterministically_from_investment_plan_json(self):
        trader = create_trader(_FakeLLM("should not be used"), _FakeMemory())

        result = trader(
            {
                "company_of_interest": "NVDA",
                "investment_plan": (
                    '{"rating":"SELL","confidence":0.67,"thesis":"Weak tape.","execution":["Sell into failed bounce"],'
                    '"risk_flags":["Reclaim above resistance invalidates thesis"]}'
                ),
                "market_report": '{"bias":"bearish"}',
                "sentiment_report": '{"bias":"bearish"}',
                "news_report": '{"bias":"neutral"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "analysis_packet": '{"market":{"bias":"bearish"}}',
            }
        )

        self.assertIn('"rating":"SELL"', result["trader_investment_plan"])
        self.assertEqual(result["trader_signal"]["ticker"], "NVDA")
        self.assertEqual(result["trader_signal"]["rating"], "SELL")
        self.assertEqual(result["trader_signal"]["metadata"]["mode"], "deterministic_from_investment_plan")

    def test_trader_fast_path_can_downgrade_buy_when_learning_context_prefers_short(self):
        trader = create_trader(_FakeLLM("should not be used"), _FakeMemory())

        result = trader(
            {
                "company_of_interest": "NVDA",
                "investment_plan": (
                    '{"rating":"BUY","confidence":0.74,"thesis":"Momentum breakout.","execution":["Buy open"],'
                    '"risk_flags":["Breakdown invalidates setup"]}'
                ),
                "market_report": '{"bias":"bullish"}',
                "sentiment_report": '{"bias":"bullish"}',
                "news_report": '{"bias":"neutral"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "analysis_packet": '{"market":{"bias":"bullish"}}',
                "learning_context": {
                    "available": True,
                    "preferred_direction": "short",
                    "summary": "preferred=short long_p=0.31 short_p=0.67",
                    "long_case": {"directional_success_probability": 0.31},
                    "short_case": {"directional_success_probability": 0.67},
                },
            }
        )

        self.assertIn('"rating":"HOLD"', result["trader_investment_plan"])
        self.assertEqual(result["trader_signal"]["rating"], "HOLD")
        self.assertEqual(
            result["trader_signal"]["metadata"]["learning_context"]["preferred_direction"],
            "short",
        )

    def test_trader_fast_path_can_upgrade_hold_when_adaptive_candidate_context_is_strong(self):
        trader = create_trader(_FakeLLM("should not be used"), _FakeMemory())

        result = trader(
            {
                "company_of_interest": "INTU",
                "investment_plan": (
                    '{"rating":"HOLD","confidence":0.52,"thesis":"wait for confirmation","execution":["stand aside"],'
                    '"risk_flags":["valuation"]}'
                ),
                "market_report": '{"bias":"neutral"}',
                "sentiment_report": '{"bias":"neutral"}',
                "news_report": '{"bias":"neutral"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "analysis_packet": '{"market":{"bias":"neutral"}}',
                "learning_context": {
                    "available": True,
                    "preferred_direction": "flat",
                    "summary": "preferred=flat long_p=0.19 short_p=0.17",
                    "long_case": {"directional_success_probability": 0.19, "expected_return": -0.009},
                    "short_case": {"directional_success_probability": 0.17, "expected_return": -0.003},
                },
                "adaptive_candidate_context": {
                    "selected_external": True,
                    "selected_rank": 1,
                    "score": 0.25,
                    "selection_score": 0.29,
                    "distance_from_high_20": -0.05,
                    "return_10d": -0.02,
                    "volatility_20": 0.03,
                    "learning_calibration": {
                        "preferred_direction": "flat",
                        "long_directional_probability": 0.19,
                        "long_expected_return": 0.009,
                        "short_directional_probability": 0.17,
                        "short_expected_return": -0.003,
                    },
                },
            }
        )

        self.assertIn('"rating":"BUY"', result["trader_investment_plan"])
        self.assertEqual(result["trader_signal"]["rating"], "BUY")
        self.assertEqual(
            result["trader_signal"]["metadata"]["adaptive_candidate_context"]["selected_external"],
            True,
        )
        self.assertEqual(
            result["trader_signal"]["metadata"]["adaptive_candidate_context"]["long_directional_probability"],
            0.19,
        )

    def test_trader_fast_path_can_downgrade_buy_when_adaptive_candidate_context_is_overextended(self):
        trader = create_trader(_FakeLLM("should not be used"), _FakeMemory())

        result = trader(
            {
                "company_of_interest": "NOW",
                "investment_plan": (
                    '{"rating":"BUY","confidence":0.67,"thesis":"momentum follow-through","execution":["buy open"],'
                    '"risk_flags":["extension"]}'
                ),
                "market_report": '{"bias":"neutral"}',
                "sentiment_report": '{"bias":"neutral"}',
                "news_report": '{"bias":"neutral"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "analysis_packet": '{"market":{"bias":"neutral"}}',
                "adaptive_candidate_context": {
                    "selected_external": True,
                    "selected_rank": 1,
                    "score": 0.31,
                    "selection_score": 0.31,
                    "distance_from_high_20": 0.0,
                    "return_10d": 0.13,
                    "volatility_20": 0.033596,
                    "learning_calibration": {
                        "preferred_direction": "flat",
                        "long_directional_probability": 0.10,
                        "long_expected_return": 0.035,
                        "short_directional_probability": 0.12,
                        "short_expected_return": 0.046,
                    },
                },
            }
        )

        self.assertIn('"rating":"HOLD"', result["trader_investment_plan"])
        self.assertEqual(result["trader_signal"]["rating"], "HOLD")
        self.assertIn(
            "buy_downgraded_to_hold_by_adaptive_candidate_context",
            result["trader_signal"]["metadata"]["adaptive_candidate_context"]["notes"],
        )

    def test_portfolio_manager_extracts_structured_signal_and_keeps_narrative(self):
        portfolio_manager = create_portfolio_manager(
            _FakeLLM(
                "Final decision narrative.\n"
                "<SIGNAL_JSON>\n"
                '{"ticker":"NVDA","rating":"OVERWEIGHT","confidence":0.74,"entry_timing":"next_open","target_weight_hint":0.15,"holding_horizon_days":10,"stop_loss_pct":0.06,"take_profit_pct":0.14,"thesis":"Risk-adjusted upside remains favorable.","metadata":{"source":"portfolio_manager"}}\n'
                "</SIGNAL_JSON>"
            ),
            _FakeMemory(),
        )

        result = portfolio_manager(
            {
                "company_of_interest": "NVDA",
                "risk_debate_state": {
                    "history": "Risk debate history",
                    "aggressive_history": "",
                    "conservative_history": "",
                    "neutral_history": "",
                    "latest_speaker": "Judge",
                    "current_aggressive_response": "",
                    "current_conservative_response": "",
                    "current_neutral_response": "",
                    "judge_decision": "",
                    "count": 1,
                },
                "market_report": "Market report",
                "news_report": "News report",
                "fundamentals_report": "Fundamentals report",
                "sentiment_report": "Sentiment report",
                "investment_plan": "Trader plan",
            }
        )

        self.assertEqual(result["final_trade_decision"], "Final decision narrative.")
        self.assertEqual(result["final_trade_signal"]["ticker"], "NVDA")
        self.assertEqual(result["final_trade_signal"]["rating"], "OVERWEIGHT")

    def test_portfolio_manager_can_build_signal_deterministically_from_risk_debate(self):
        portfolio_manager = create_portfolio_manager(_FakeLLM("should not be used"), _FakeMemory())

        result = portfolio_manager(
            {
                "company_of_interest": "NVDA",
                "risk_debate_state": {
                    "history": "risk debate",
                    "aggressive_history": "agg",
                    "conservative_history": "con",
                    "neutral_history": "neu",
                    "latest_speaker": "Neutral",
                    "current_aggressive_response": (
                        'Aggressive Analyst JSON: {"rating_hint":"BUY","confidence":0.8,"position":"upside intact",'
                        '"upside_case":["growth"],"rebuttal":[],"adjustments":["small starter"]}'
                    ),
                    "current_conservative_response": (
                        'Conservative Analyst JSON: {"rating_hint":"HOLD","confidence":0.7,"position":"valuation rich",'
                        '"downside_case":["valuation"],"rebuttal":[],"adjustments":["wait for pullback"]}'
                    ),
                    "current_neutral_response": (
                        'Neutral Analyst JSON: {"rating_hint":"HOLD","confidence":0.75,"position":"mixed setup",'
                        '"balanced_view":["mixed"],"rebuttal":[],"adjustments":["hold for confirmation"]}'
                    ),
                    "judge_decision": "",
                    "count": 3,
                },
                "market_report": '{"bias":"neutral"}',
                "news_report": '{"bias":"neutral"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "sentiment_report": '{"bias":"neutral"}',
                "analysis_packet": '{"market":{"bias":"neutral"}}',
                "investment_plan": (
                    '{"rating":"BUY","confidence":0.74,"thesis":"AI moat","execution":["starter"],'
                    '"risk_flags":["valuation"]}'
                ),
            }
        )

        self.assertIn('"rating":"OVERWEIGHT"', result["final_trade_decision"])
        self.assertEqual(result["final_trade_signal"]["ticker"], "NVDA")
        self.assertEqual(result["final_trade_signal"]["rating"], "OVERWEIGHT")
        self.assertEqual(
            result["final_trade_signal"]["metadata"]["mode"],
            "deterministic_from_risk_debate",
        )

    def test_portfolio_manager_fast_path_uses_learning_context(self):
        portfolio_manager = create_portfolio_manager(_FakeLLM("should not be used"), _FakeMemory())

        result = portfolio_manager(
            {
                "company_of_interest": "NVDA",
                "risk_debate_state": {
                    "history": "risk debate",
                    "aggressive_history": "agg",
                    "conservative_history": "con",
                    "neutral_history": "neu",
                    "latest_speaker": "Neutral",
                    "current_aggressive_response": (
                        'Aggressive Analyst JSON: {"rating_hint":"BUY","confidence":0.8,"position":"upside intact",'
                        '"upside_case":["growth"],"rebuttal":[],"adjustments":["small starter"]}'
                    ),
                    "current_conservative_response": (
                        'Conservative Analyst JSON: {"rating_hint":"SELL","confidence":0.7,"position":"downtrend",'
                        '"downside_case":["trend weak"],"rebuttal":[],"adjustments":["cut risk"]}'
                    ),
                    "current_neutral_response": (
                        'Neutral Analyst JSON: {"rating_hint":"HOLD","confidence":0.75,"position":"mixed setup",'
                        '"balanced_view":["mixed"],"rebuttal":[],"adjustments":["wait"]}'
                    ),
                    "judge_decision": "",
                    "count": 3,
                },
                "market_report": '{"bias":"neutral"}',
                "news_report": '{"bias":"neutral"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "sentiment_report": '{"bias":"neutral"}',
                "analysis_packet": '{"market":{"bias":"neutral"}}',
                "investment_plan": (
                    '{"rating":"BUY","confidence":0.74,"thesis":"AI moat","execution":["starter"],'
                    '"risk_flags":["valuation"]}'
                ),
                "learning_context": {
                    "available": True,
                    "preferred_direction": "long",
                    "summary": "preferred=long long_p=0.72 short_p=0.29",
                    "long_case": {"directional_success_probability": 0.72},
                    "short_case": {"directional_success_probability": 0.29},
                },
            }
        )

        self.assertEqual(
            result["final_trade_signal"]["metadata"]["learning_context"]["preferred_direction"],
            "long",
        )
        self.assertIn(
            "learning_context",
            result["final_trade_signal"]["metadata"],
        )

    def test_portfolio_manager_attaches_native_long_quality_metadata_for_buyish_signal(self):
        portfolio_manager = create_portfolio_manager(_FakeLLM("should not be used"), _FakeMemory())

        result = portfolio_manager(
            {
                "company_of_interest": "MSFT",
                "risk_debate_state": {
                    "history": "",
                    "aggressive_history": "",
                    "conservative_history": "",
                    "neutral_history": "",
                    "latest_speaker": "",
                    "current_aggressive_response": "",
                    "current_conservative_response": "",
                    "current_neutral_response": "",
                    "judge_decision": "",
                    "count": 0,
                },
                "market_report": '{"bias":"neutral"}',
                "news_report": '{"bias":"neutral"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "sentiment_report": '{"bias":"neutral"}',
                "analysis_packet": '{"market":{"bias":"neutral"}}',
                "trader_investment_plan": (
                    '{"rating":"BUY","confidence":0.69,"thesis":"Strong fundamentals and AI-driven catalysts, despite weak near-term technicals.","execution":["buy dips"],'
                    '"risk_limits":["watch trend"]}'
                ),
                "learning_context": {
                    "available": True,
                    "preferred_direction": "flat",
                    "summary": "preferred=flat long_p=0.06 short_p=0.27 long_er=0.0068 short_er=-0.0015",
                    "long_case": {
                        "directional_success_probability": 0.0603,
                        "expected_return": 0.0068,
                        "horizon_predictions": {
                            "5": {"expected_return": -0.0037},
                            "10": {"expected_return": 0.0600},
                        },
                    },
                    "short_case": {
                        "directional_success_probability": 0.2687,
                        "expected_return": -0.0015,
                        "horizon_predictions": {
                            "5": {"expected_return": -0.0195},
                            "10": {"expected_return": 0.0619},
                        },
                    },
                },
            }
        )

        quality = result["final_trade_signal"]["metadata"]["native_long_quality"]
        self.assertTrue(quality["used"])
        self.assertIn(quality["tier"], {"strong", "neutral", "fragile"})
        self.assertIn("score", quality)

    def test_portfolio_manager_fast_path_uses_adaptive_candidate_context(self):
        portfolio_manager = create_portfolio_manager(_FakeLLM("should not be used"), _FakeMemory())

        result = portfolio_manager(
            {
                "company_of_interest": "INTU",
                "risk_debate_state": {
                    "history": "risk debate",
                    "aggressive_history": "agg",
                    "conservative_history": "con",
                    "neutral_history": "neu",
                    "latest_speaker": "Neutral",
                    "current_aggressive_response": (
                        'Aggressive Analyst JSON: {"rating_hint":"HOLD","confidence":0.7,"position":"quality name",'
                        '"upside_case":["momentum"],"rebuttal":[],"adjustments":["watch"]}'
                    ),
                    "current_conservative_response": (
                        'Conservative Analyst JSON: {"rating_hint":"HOLD","confidence":0.7,"position":"valuation rich",'
                        '"downside_case":["valuation"],"rebuttal":[],"adjustments":["wait"]}'
                    ),
                    "current_neutral_response": (
                        'Neutral Analyst JSON: {"rating_hint":"HOLD","confidence":0.7,"position":"balanced",'
                        '"balanced_view":["balanced"],"rebuttal":[],"adjustments":["hold"]}'
                    ),
                    "judge_decision": "",
                    "count": 3,
                },
                "market_report": '{"bias":"neutral"}',
                "news_report": '{"bias":"neutral"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "sentiment_report": '{"bias":"neutral"}',
                "analysis_packet": '{"market":{"bias":"neutral"}}',
                "investment_plan": (
                    '{"rating":"HOLD","confidence":0.52,"thesis":"quality but waiting","execution":["wait"],'
                    '"risk_flags":["valuation"]}'
                ),
                "learning_context": {
                    "available": True,
                    "preferred_direction": "flat",
                    "summary": "preferred=flat long_p=0.19 short_p=0.17",
                    "long_case": {"directional_success_probability": 0.19, "expected_return": -0.009},
                    "short_case": {"directional_success_probability": 0.17, "expected_return": -0.003},
                },
                "adaptive_candidate_context": {
                    "selected_external": True,
                    "selected_rank": 1,
                    "score": 0.25,
                    "selection_score": 0.29,
                    "distance_from_high_20": -0.05,
                    "return_10d": -0.02,
                    "volatility_20": 0.03,
                    "learning_calibration": {
                        "preferred_direction": "flat",
                        "long_directional_probability": 0.19,
                        "long_expected_return": 0.009,
                        "short_directional_probability": 0.17,
                        "short_expected_return": -0.003,
                    },
                },
            }
        )

        self.assertEqual(result["final_trade_signal"]["rating"], "OVERWEIGHT")
        self.assertEqual(
            result["final_trade_signal"]["metadata"]["adaptive_candidate_context"]["selected_external"],
            True,
        )
        self.assertEqual(
            result["final_trade_signal"]["metadata"]["adaptive_candidate_context"]["long_directional_probability"],
            0.19,
        )
        self.assertEqual(result["final_trade_signal"]["target_weight_hint"], 0.04)

    def test_portfolio_manager_fast_path_can_downgrade_buyish_external_candidate_when_overextended(self):
        portfolio_manager = create_portfolio_manager(_FakeLLM("should not be used"), _FakeMemory())

        result = portfolio_manager(
            {
                "company_of_interest": "NOW",
                "risk_debate_state": {
                    "history": "risk debate",
                    "aggressive_history": "agg",
                    "conservative_history": "con",
                    "neutral_history": "neu",
                    "latest_speaker": "Neutral",
                    "current_aggressive_response": (
                        'Aggressive Analyst JSON: {"rating_hint":"BUY","confidence":0.7,"position":"momentum strong",'
                        '"upside_case":["trend"],"rebuttal":[],"adjustments":["buy"]}'
                    ),
                    "current_conservative_response": (
                        'Conservative Analyst JSON: {"rating_hint":"HOLD","confidence":0.7,"position":"extension",'
                        '"downside_case":["extension"],"rebuttal":[],"adjustments":["wait"]}'
                    ),
                    "current_neutral_response": (
                        'Neutral Analyst JSON: {"rating_hint":"HOLD","confidence":0.7,"position":"mixed",'
                        '"balanced_view":["mixed"],"rebuttal":[],"adjustments":["hold"]}'
                    ),
                    "judge_decision": "",
                    "count": 3,
                },
                "market_report": '{"bias":"neutral"}',
                "news_report": '{"bias":"neutral"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "sentiment_report": '{"bias":"neutral"}',
                "analysis_packet": '{"market":{"bias":"neutral"}}',
                "trader_investment_plan": (
                    '{"rating":"BUY","confidence":0.67,"thesis":"follow-through","execution":["buy"],'
                    '"risk_limits":["extension"]}'
                ),
                "adaptive_candidate_context": {
                    "selected_external": True,
                    "selected_rank": 1,
                    "score": 0.31,
                    "selection_score": 0.31,
                    "distance_from_high_20": 0.0,
                    "return_10d": 0.13,
                    "volatility_20": 0.033596,
                    "learning_calibration": {
                        "preferred_direction": "flat",
                        "long_directional_probability": 0.10,
                        "long_expected_return": 0.035,
                        "short_directional_probability": 0.12,
                        "short_expected_return": 0.046,
                    },
                },
            }
        )

        self.assertEqual(result["final_trade_signal"]["rating"], "HOLD")
        self.assertIn(
            "buyish_downgraded_to_hold_by_adaptive_candidate_context",
            result["final_trade_signal"]["metadata"]["adaptive_candidate_context"]["notes"],
        )

    def test_portfolio_manager_fast_path_caps_but_does_not_block_moderately_extended_external_candidate(self):
        portfolio_manager = create_portfolio_manager(_FakeLLM("should not be used"), _FakeMemory())

        result = portfolio_manager(
            {
                "company_of_interest": "NOW",
                "risk_debate_state": {
                    "history": "risk debate",
                    "aggressive_history": "agg",
                    "conservative_history": "con",
                    "neutral_history": "neu",
                    "latest_speaker": "Neutral",
                    "current_aggressive_response": (
                        'Aggressive Analyst JSON: {"rating_hint":"BUY","confidence":0.7,"position":"momentum strong",'
                        '"upside_case":["trend"],"rebuttal":[],"adjustments":["buy"]}'
                    ),
                    "current_conservative_response": (
                        'Conservative Analyst JSON: {"rating_hint":"HOLD","confidence":0.7,"position":"extension",'
                        '"downside_case":["extension"],"rebuttal":[],"adjustments":["wait"]}'
                    ),
                    "current_neutral_response": (
                        'Neutral Analyst JSON: {"rating_hint":"HOLD","confidence":0.7,"position":"mixed",'
                        '"balanced_view":["mixed"],"rebuttal":[],"adjustments":["hold"]}'
                    ),
                    "judge_decision": "",
                    "count": 3,
                },
                "market_report": '{"bias":"neutral"}',
                "news_report": '{"bias":"neutral"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "sentiment_report": '{"bias":"neutral"}',
                "analysis_packet": '{"market":{"bias":"neutral"}}',
                "trader_investment_plan": (
                    '{"rating":"BUY","confidence":0.67,"thesis":"follow-through","execution":["buy"],'
                    '"risk_limits":["extension"]}'
                ),
                "adaptive_candidate_context": {
                    "selected_external": True,
                    "selected_rank": 1,
                    "score": 0.269826,
                    "selection_score": 0.281183,
                    "distance_from_high_20": 0.0,
                    "return_10d": 0.12117,
                    "volatility_20": 0.033596,
                    "learning_calibration": {
                        "preferred_direction": "flat",
                        "long_directional_probability": 0.14442,
                        "long_expected_return": 0.044172,
                        "short_directional_probability": 0.124979,
                        "short_expected_return": 0.050624,
                    },
                },
            }
        )

        self.assertEqual(result["final_trade_signal"]["rating"], "OVERWEIGHT")
        self.assertEqual(result["final_trade_signal"]["target_weight_hint"], 0.025)
        self.assertIn(
            "external_candidate_capped_by_overextension",
            result["final_trade_signal"]["metadata"]["adaptive_candidate_context"]["notes"],
        )

    def test_portfolio_manager_fast_path_can_upgrade_preferred_recovery_external_candidate(self):
        portfolio_manager = create_portfolio_manager(_FakeLLM("should not be used"), _FakeMemory())

        result = portfolio_manager(
            {
                "company_of_interest": "INTU",
                "risk_debate_state": {
                    "history": "risk debate",
                    "aggressive_history": "agg",
                    "conservative_history": "con",
                    "neutral_history": "neu",
                    "latest_speaker": "Neutral",
                    "current_aggressive_response": (
                        'Aggressive Analyst JSON: {"rating_hint":"HOLD","confidence":0.64,"position":"recovery setup",'
                        '"upside_case":["rebound"],"rebuttal":[],"adjustments":["watch"]}'
                    ),
                    "current_conservative_response": (
                        'Conservative Analyst JSON: {"rating_hint":"HOLD","confidence":0.68,"position":"still cautious",'
                        '"downside_case":["bear market"],"rebuttal":[],"adjustments":["wait"]}'
                    ),
                    "current_neutral_response": (
                        'Neutral Analyst JSON: {"rating_hint":"HOLD","confidence":0.66,"position":"pullback stabilizing",'
                        '"balanced_view":["stabilizing"],"rebuttal":[],"adjustments":["hold"]}'
                    ),
                    "judge_decision": "",
                    "count": 3,
                },
                "market_report": '{"bias":"neutral"}',
                "news_report": '{"bias":"neutral"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "sentiment_report": '{"bias":"neutral"}',
                "analysis_packet": '{"market":{"bias":"neutral"}}',
                "trader_investment_plan": (
                    '{"rating":"HOLD","confidence":0.64,"thesis":"recovery but unconfirmed","execution":["wait"],'
                    '"risk_limits":["bear market"]}'
                ),
                "adaptive_candidate_context": {
                    "selected_external": True,
                    "selected_rank": 1,
                    "score": 0.193091,
                    "selection_score": 0.187857,
                    "distance_from_high_20": -0.101253,
                    "return_10d": -0.047362,
                    "volatility_20": 0.031096,
                    "preferred_recovery": True,
                    "recent_posterior": {
                        "sample_count": 20,
                        "avg_after_cost_return": -0.002,
                        "win_rate": 0.45,
                        "selection_adjustment": -0.01,
                    },
                    "learning_calibration": {
                        "preferred_direction": "flat",
                        "long_directional_probability": 0.157919,
                        "long_expected_return": 0.01141,
                        "short_directional_probability": 0.119766,
                        "short_expected_return": 0.017862,
                    },
                },
            }
        )

        self.assertEqual(result["final_trade_signal"]["rating"], "OVERWEIGHT")
        self.assertIn(
            "preferred_recovery_candidate_upgraded_to_overweight",
            result["final_trade_signal"]["metadata"]["adaptive_candidate_context"]["notes"],
        )

    def test_portfolio_manager_fast_path_prefers_trader_investment_plan(self):
        portfolio_manager = create_portfolio_manager(_FakeLLM("should not be used"), _FakeMemory())

        result = portfolio_manager(
            {
                "company_of_interest": "NVDA",
                "risk_debate_state": {
                    "history": "risk debate",
                    "aggressive_history": "agg",
                    "conservative_history": "con",
                    "neutral_history": "neu",
                    "latest_speaker": "Neutral",
                    "current_aggressive_response": (
                        'Aggressive Analyst JSON: {"rating_hint":"BUY","confidence":0.8,"position":"upside intact",'
                        '"upside_case":["growth"],"rebuttal":[],"adjustments":["small starter"]}'
                    ),
                    "current_conservative_response": (
                        'Conservative Analyst JSON: {"rating_hint":"BUY","confidence":0.7,"position":"trend improving",'
                        '"downside_case":["valuation"],"rebuttal":[],"adjustments":["buy dips"]}'
                    ),
                    "current_neutral_response": (
                        'Neutral Analyst JSON: {"rating_hint":"HOLD","confidence":0.75,"position":"mixed setup",'
                        '"balanced_view":["mixed"],"rebuttal":[],"adjustments":["wait"]}'
                    ),
                    "judge_decision": "",
                    "count": 3,
                },
                "market_report": '{"bias":"neutral"}',
                "news_report": '{"bias":"neutral"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "sentiment_report": '{"bias":"neutral"}',
                "analysis_packet": '{"market":{"bias":"neutral"}}',
                "investment_plan": (
                    '{"rating":"SELL","confidence":0.20,"thesis":"stale research manager plan","execution":["ignore"],'
                    '"risk_flags":["ignore"]}'
                ),
                "trader_investment_plan": (
                    '{"rating":"BUY","confidence":0.74,"thesis":"fresh trader plan","execution":["starter"],'
                    '"risk_limits":["valuation"]}'
                ),
            }
        )

        self.assertIn('"rating":"BUY"', result["final_trade_decision"])
        self.assertNotIn("stale research manager plan", result["final_trade_decision"])

    def test_portfolio_manager_can_build_directional_signal_from_trader_plan_without_risk_payloads(self):
        portfolio_manager = create_portfolio_manager(_FakeLLM("should not be used"), _FakeMemory())

        result = portfolio_manager(
            {
                "company_of_interest": "NVDA",
                "risk_debate_state": {
                    "history": "",
                    "aggressive_history": "",
                    "conservative_history": "",
                    "neutral_history": "",
                    "latest_speaker": "",
                    "current_aggressive_response": "",
                    "current_conservative_response": "",
                    "current_neutral_response": "",
                    "judge_decision": "",
                    "count": 0,
                },
                "market_report": '{"bias":"bearish"}',
                "news_report": '{"bias":"bullish"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "sentiment_report": '{"bias":"neutral"}',
                "analysis_packet": '{"market":{"bias":"bearish"}}',
                "trader_investment_plan": (
                    '{"rating":"BUY","confidence":0.82,"thesis":"fresh trader plan","execution":["add on strength"],'
                    '"risk_limits":["watch support"]}'
                ),
            }
        )

        self.assertTrue(
            any(token in result["final_trade_decision"] for token in ['"rating":"BUY"', '"rating":"OVERWEIGHT"'])
        )
        self.assertIn(
            result["final_trade_signal"]["rating"],
            {"BUY", "OVERWEIGHT"},
        )
        self.assertEqual(
            result["final_trade_signal"]["metadata"]["mode"],
            "deterministic_from_trader_plan",
        )

    def test_portfolio_manager_can_upgrade_hold_to_overweight_with_strong_learning_long_bias(self):
        portfolio_manager = create_portfolio_manager(_FakeLLM("should not be used"), _FakeMemory())

        result = portfolio_manager(
            {
                "company_of_interest": "NVDA",
                "risk_debate_state": {
                    "history": "",
                    "aggressive_history": "",
                    "conservative_history": "",
                    "neutral_history": "",
                    "latest_speaker": "",
                    "current_aggressive_response": "",
                    "current_conservative_response": "",
                    "current_neutral_response": "",
                    "judge_decision": "",
                    "count": 0,
                },
                "market_report": '{"bias":"neutral"}',
                "news_report": '{"bias":"bullish"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "sentiment_report": '{"bias":"neutral"}',
                "analysis_packet": '{"market":{"bias":"neutral"}}',
                "trader_investment_plan": (
                    '{"rating":"HOLD","confidence":0.71,"thesis":"wait for confirmation","execution":["stay patient"],'
                    '"risk_limits":["watch support"]}'
                ),
                "learning_context": {
                    "available": True,
                    "preferred_direction": "long",
                    "summary": "preferred=long long_p=0.78 short_p=0.41",
                    "long_case": {
                        "directional_success_probability": 0.78,
                        "expected_return": 0.018,
                    },
                    "short_case": {
                        "directional_success_probability": 0.41,
                        "expected_return": 0.002,
                    },
                },
            }
        )

        self.assertEqual(result["final_trade_signal"]["rating"], "OVERWEIGHT")
        self.assertIn(
            "hold_upgraded_to_overweight_by_learning_context",
            result["final_trade_signal"]["metadata"]["learning_context"]["notes"],
        )

    def test_portfolio_manager_can_upgrade_high_quality_flat_hold_to_probe_overweight(self):
        portfolio_manager = create_portfolio_manager(_FakeLLM("should not be used"), _FakeMemory())

        result = portfolio_manager(
            {
                "company_of_interest": "AMD",
                "risk_debate_state": {
                    "history": "",
                    "aggressive_history": "",
                    "conservative_history": "",
                    "neutral_history": "",
                    "latest_speaker": "",
                    "current_aggressive_response": "",
                    "current_conservative_response": "",
                    "current_neutral_response": "",
                    "judge_decision": "",
                    "count": 0,
                },
                "market_report": '{"bias":"neutral"}',
                "news_report": '{"bias":"bullish"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "sentiment_report": '{"bias":"neutral"}',
                "analysis_packet": '{"market":{"bias":"neutral"}}',
                "trader_investment_plan": (
                    '{"rating":"HOLD","confidence":0.64,"thesis":"Strong AI-led fundamentals, but weak technicals and macro risk limit entry now.",'
                    '"execution":["stay patient"],"risk_limits":["watch resistance"]}'
                ),
                "learning_context": {
                    "available": True,
                    "preferred_direction": "flat",
                    "summary": "preferred=flat long_p=0.31 short_p=0.26 long_er=0.0138 short_er=0.0203",
                    "long_case": {
                        "directional_success_probability": 0.308,
                        "expected_return": 0.0138,
                        "horizon_predictions": {
                            "3": {
                                "directional_success_probability": 0.0895,
                                "expected_return": 0.0246,
                            },
                            "5": {
                                "directional_success_probability": 0.4387,
                                "expected_return": 0.0233,
                            },
                        },
                    },
                    "short_case": {
                        "directional_success_probability": 0.263,
                        "expected_return": 0.0203,
                        "horizon_predictions": {
                            "3": {
                                "directional_success_probability": 0.2708,
                                "expected_return": 0.0208,
                            },
                            "5": {
                                "directional_success_probability": 0.2700,
                                "expected_return": 0.0295,
                            },
                        },
                    },
                },
            }
        )

        self.assertEqual(result["final_trade_signal"]["rating"], "OVERWEIGHT")
        self.assertEqual(result["final_trade_signal"]["target_weight_hint"], 0.02)
        self.assertIn(
            "flat_context_long_probe_upgraded_to_overweight",
            result["final_trade_signal"]["metadata"]["flat_context_probe"]["notes"],
        )

    def test_portfolio_manager_can_downgrade_hold_to_underweight_with_strong_learning_short_bias(self):
        portfolio_manager = create_portfolio_manager(_FakeLLM("should not be used"), _FakeMemory())

        result = portfolio_manager(
            {
                "company_of_interest": "NVDA",
                "risk_debate_state": {
                    "history": "",
                    "aggressive_history": "",
                    "conservative_history": "",
                    "neutral_history": "",
                    "latest_speaker": "",
                    "current_aggressive_response": "",
                    "current_conservative_response": "",
                    "current_neutral_response": "",
                    "judge_decision": "",
                    "count": 0,
                },
                "market_report": '{"bias":"bearish"}',
                "news_report": '{"bias":"neutral"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "sentiment_report": '{"bias":"neutral"}',
                "analysis_packet": '{"market":{"bias":"bearish"}}',
                "trader_investment_plan": (
                    '{"rating":"HOLD","confidence":0.69,"thesis":"mixed setup","execution":["stand aside"],'
                    '"risk_limits":["macro risk"]}'
                ),
                "learning_context": {
                    "available": True,
                    "preferred_direction": "short",
                    "summary": "preferred=short long_p=0.30 short_p=0.76",
                    "long_case": {
                        "directional_success_probability": 0.30,
                        "expected_return": -0.01,
                    },
                    "short_case": {
                        "directional_success_probability": 0.76,
                        "expected_return": 0.02,
                    },
                },
            }
        )

        self.assertEqual(result["final_trade_signal"]["rating"], "UNDERWEIGHT")
        self.assertIn(
            "hold_downgraded_to_underweight_by_learning_context",
            result["final_trade_signal"]["metadata"]["learning_context"]["notes"],
        )

    def test_portfolio_manager_canonicalizes_weak_underweight_to_hold(self):
        portfolio_manager = create_portfolio_manager(_FakeLLM("should not be used"), _FakeMemory())

        result = portfolio_manager(
            {
                "company_of_interest": "MSFT",
                "risk_debate_state": {
                    "history": "risk debate",
                    "aggressive_history": "agg",
                    "conservative_history": "con",
                    "neutral_history": "neu",
                    "latest_speaker": "Neutral",
                    "current_aggressive_response": (
                        'Aggressive Analyst JSON: {"rating_hint":"SELL","confidence":0.58,"position":"trend weakening",'
                        '"downside_case":["trend weak"],"rebuttal":[],"adjustments":["trim risk"]}'
                    ),
                    "current_conservative_response": (
                        'Conservative Analyst JSON: {"rating_hint":"HOLD","confidence":0.56,"position":"not compelling",'
                        '"downside_case":["mixed"],"rebuttal":[],"adjustments":["wait"]}'
                    ),
                    "current_neutral_response": (
                        'Neutral Analyst JSON: {"rating_hint":"HOLD","confidence":0.57,"position":"balanced",'
                        '"balanced_view":["balanced"],"rebuttal":[],"adjustments":["stand aside"]}'
                    ),
                    "judge_decision": "",
                    "count": 3,
                },
                "market_report": '{"bias":"bearish"}',
                "news_report": '{"bias":"neutral"}',
                "fundamentals_report": '{"bias":"neutral"}',
                "sentiment_report": '{"bias":"neutral"}',
                "analysis_packet": '{"market":{"bias":"bearish"}}',
                "trader_investment_plan": (
                    '{"rating":"SELL","confidence":0.57,"thesis":"softening setup","execution":["reduce"],'
                    '"risk_limits":["watch support"]}'
                ),
            }
        )

        self.assertEqual(result["final_trade_signal"]["rating"], "HOLD")
        self.assertEqual(result["final_trade_signal"]["confidence"], 0.5)
        self.assertIn(
            "underweight_downgraded_to_hold_below_bearish_action_floor",
            result["final_trade_signal"]["metadata"]["canonicalization"]["notes"],
        )

    def test_portfolio_manager_llm_signal_is_canonicalized_after_extraction(self):
        portfolio_manager = create_portfolio_manager(
            _FakeLLM(
                "Final decision narrative.\n"
                '<COMPACT_JSON>{"rating":"UNDERWEIGHT","confidence":0.57,"thesis":"soft short bias","execution":["trim"],"risk_flags":["weak edge"]}</COMPACT_JSON>\n'
                "<SIGNAL_JSON>\n"
                '{"ticker":"MSFT","rating":"UNDERWEIGHT","confidence":0.57,"entry_timing":"next_open","target_weight_hint":0.0,"holding_horizon_days":60,"stop_loss_pct":null,"take_profit_pct":null,"thesis":"soft short bias","metadata":{"source":"portfolio_manager"}}\n'
                "</SIGNAL_JSON>"
            ),
            _FakeMemory(),
        )

        result = portfolio_manager(
            {
                "company_of_interest": "MSFT",
                "risk_debate_state": {
                    "history": "risk debate",
                    "aggressive_history": "agg",
                    "conservative_history": "con",
                    "neutral_history": "neu",
                    "latest_speaker": "Neutral",
                    "current_aggressive_response": "not-json",
                    "current_conservative_response": "not-json",
                    "current_neutral_response": "not-json",
                    "judge_decision": "",
                    "count": 1,
                },
                "market_report": '{"bias":"neutral"}',
                "news_report": '{"bias":"neutral"}',
                "fundamentals_report": '{"bias":"neutral"}',
                "sentiment_report": '{"bias":"neutral"}',
                "analysis_packet": '{"market":{"bias":"neutral"}}',
                "investment_plan": "non-json trader plan",
            }
        )

        self.assertEqual(result["final_trade_signal"]["rating"], "HOLD")
        self.assertEqual(result["final_trade_signal"]["confidence"], 0.5)
        self.assertIn('"rating":"HOLD"', result["final_trade_decision"])
        self.assertIn(
            "underweight_downgraded_to_hold_below_bearish_action_floor",
            result["final_trade_signal"]["metadata"]["canonicalization"]["notes"],
        )

    def test_portfolio_manager_llm_prompt_prefers_trader_investment_plan(self):
        llm = _FakeLLM(
            '<COMPACT_JSON>{"rating":"HOLD","confidence":0.6,"thesis":"llm output","execution":[],"risk_flags":[]}</COMPACT_JSON>'
        )
        portfolio_manager = create_portfolio_manager(llm, _FakeMemory())

        portfolio_manager(
            {
                "company_of_interest": "NVDA",
                "risk_debate_state": {
                    "history": "risk debate",
                    "aggressive_history": "agg",
                    "conservative_history": "con",
                    "neutral_history": "neu",
                    "latest_speaker": "Neutral",
                    "current_aggressive_response": "{}",
                    "current_conservative_response": "{}",
                    "current_neutral_response": "{}",
                    "judge_decision": "",
                    "count": 1,
                },
                "market_report": '{"bias":"neutral"}',
                "news_report": '{"bias":"neutral"}',
                "fundamentals_report": '{"bias":"bullish"}',
                "sentiment_report": '{"bias":"neutral"}',
                "analysis_packet": '{"market":{"bias":"neutral"}}',
                "investment_plan": '{"rating":"SELL","confidence":0.2,"thesis":"stale"}',
                "trader_investment_plan": '{"rating":"BUY","confidence":0.8,"thesis":"fresh trader thesis"}',
            }
        )

        self.assertIsNotNone(llm.last_messages)
        prompt = llm.last_messages if isinstance(llm.last_messages, str) else llm.last_messages[0]
        if isinstance(prompt, dict):
            prompt = prompt.get("content", "")
        self.assertIn('trader={"rating":"BUY","confidence":0.8,"thesis":"fresh trader thesis"}', prompt)
        self.assertNotIn('trader={"rating":"SELL","confidence":0.2,"thesis":"stale"}', prompt)

    def test_research_manager_can_build_plan_deterministically_from_debate_json(self):
        research_manager = create_research_manager(_FakeLLM("should not be used"), _FakeMemory())

        result = research_manager(
            {
                "company_of_interest": "NVDA",
                "investment_debate_state": {
                    "history": "debate history",
                    "bear_history": (
                        'Bear Analyst JSON: {"stance":"BEAR","confidence":0.62,"claim":"valuation rich",'
                        '"support":["multiple stretched"],"rebuttal":["AI demand can stay strong"],"decision":"HOLD"}'
                    ),
                    "bull_history": (
                        'Bull Analyst JSON: {"stance":"BULL","confidence":0.81,"claim":"AI demand remains strong",'
                        '"support":["earnings momentum"],"rebuttal":["valuation premium is justified"],"decision":"BUY"}'
                    ),
                    "current_response": "",
                    "judge_decision": "",
                    "count": 2,
                },
                "analysis_packet": '{"market":{"bias":"neutral"}}',
            }
        )

        self.assertIn('"rating":"BUY"', result["investment_plan"])
        self.assertIn("AI demand remains strong", result["investment_plan"])
        self.assertEqual(result["investment_debate_state"]["judge_decision"], result["investment_plan"])

    def test_research_manager_fast_path_can_upgrade_hold_with_learning_short_bias(self):
        research_manager = create_research_manager(_FakeLLM("should not be used"), _FakeMemory())

        result = research_manager(
            {
                "company_of_interest": "NVDA",
                "investment_debate_state": {
                    "history": "debate history",
                    "bear_history": (
                        'Bear Analyst JSON: {"stance":"BEAR","confidence":0.76,"claim":"trend and momentum are weak",'
                        '"support":["price below resistance"],"rebuttal":["fundamentals still solid"],"decision":"HOLD"}'
                    ),
                    "bull_history": (
                        'Bull Analyst JSON: {"stance":"BULL","confidence":0.68,"claim":"fundamentals remain strong",'
                        '"support":["free cash flow"],"rebuttal":["technicals are weak"],"decision":"HOLD"}'
                    ),
                    "current_response": "",
                    "judge_decision": "",
                    "count": 2,
                },
                "analysis_packet": '{"market":{"bias":"bearish"}}',
                "learning_context": {
                    "available": True,
                    "preferred_direction": "short",
                    "long_case": {
                        "directional_success_probability": 0.31,
                        "expected_return": -0.005,
                    },
                    "short_case": {
                        "directional_success_probability": 0.78,
                        "expected_return": 0.019,
                    },
                },
            }
        )

        self.assertIn('"rating":"SELL"', result["investment_plan"])

    def test_research_manager_prefers_current_date_analysis_packet_aggregation(self):
        research_manager = create_research_manager(_FakeLLM("should not be used"), _FakeMemory())

        result = research_manager(
            {
                "company_of_interest": "NVDA",
                "trade_date": "2099-01-01",
                "investment_debate_state": {
                    "history": "",
                    "bear_history": "",
                    "bull_history": "",
                    "current_response": "",
                    "judge_decision": "",
                    "count": 0,
                },
                "analysis_packet": json.dumps(
                    {
                        "market": {
                            "action": "sell",
                            "bias": "bearish",
                            "confidence": 0.73,
                            "signals": ["Price below 50 SMA"],
                            "risks": ["Trend remains below 50 SMA"],
                        },
                        "news": {
                            "action": "buy",
                            "bias": "bullish",
                            "confidence": 0.82,
                            "company_drivers": ["Strong demand"],
                            "risks": [],
                        },
                        "fundamentals": {
                            "action": "buy",
                            "bias": "bullish",
                            "confidence": 0.76,
                            "strengths": ["High profit margin", "Strong free cash flow conversion"],
                            "weaknesses": [],
                            "key_metrics": ["Revenue:215.9B", "NetIncome:120.1B"],
                        },
                    }
                ),
            }
        )

        self.assertIn('"rating":"BUY"', result["investment_plan"])

    def test_build_hold_plan_from_analysis_packet_can_use_code_fenced_reports(self):
        plan = build_hold_plan_from_analysis_packet(
            {
                "market_report": '{"bias":"bearish","confidence":0.7,"action":"sell","signals":["Weak RSI"],"risks":["trend weak"]}',
                "news_report": '{"bias":"neutral","confidence":0.4,"action":"hold","company_drivers":["steady demand"],"risks":["macro uncertainty"]}',
                "fundamentals_report": """```json
{
  "bias": "bullish",
  "confidence": 0.9,
  "strengths": ["Strong revenue growth"],
  "weaknesses": ["High valuation"],
  "key_metrics": ["Revenue TTM: $100B"],
  "balance_sheet_view": "strong",
  "action": "hold"
}
```""",
            }
        )

        self.assertIsNotNone(plan)
        self.assertIn('"rating":"SELL"', plan)
        self.assertIn("Reduce risk or short only if weakness persists", plan)

    def test_build_hold_plan_from_analysis_packet_can_emit_buy_for_mixed_but_positive_packet(self):
        plan = build_hold_plan_from_analysis_packet(
            {
                "analysis_packet": json.dumps(
                    {
                        "market": {
                            "action": "sell",
                            "bias": "bearish",
                            "confidence": 0.73,
                            "signals": ["Price below 50 SMA"],
                            "risks": ["Trend remains below 50 SMA"],
                        },
                        "news": {
                            "action": "buy",
                            "bias": "bullish",
                            "confidence": 0.82,
                            "company_drivers": ["Strong demand"],
                            "risks": [],
                        },
                        "fundamentals": {
                            "action": "buy",
                            "bias": "bullish",
                            "confidence": 0.76,
                            "strengths": ["High profit margin", "Strong free cash flow conversion"],
                            "weaknesses": [],
                            "key_metrics": ["Revenue:215.9B", "NetIncome:120.1B"],
                        },
                    }
                )
            }
        )

        self.assertIsNotNone(plan)
        self.assertIn('"rating":"BUY"', plan)

    def test_build_hold_plan_from_analysis_packet_can_upgrade_hold_with_learning_long_bias(self):
        plan = build_hold_plan_from_analysis_packet(
            {
                "analysis_packet": json.dumps(
                    {
                        "market": {
                            "action": "hold",
                            "bias": "neutral",
                            "confidence": 0.72,
                            "signals": ["Consolidating near support"],
                            "risks": ["Breakdown risk"],
                        },
                        "news": {
                            "action": "hold",
                            "bias": "bullish",
                            "confidence": 0.78,
                            "company_drivers": ["Enterprise demand is steady"],
                            "risks": [],
                        },
                        "fundamentals": {
                            "action": "hold",
                            "bias": "bullish",
                            "confidence": 0.8,
                            "strengths": ["Margin expansion", "FCF remains strong"],
                            "weaknesses": [],
                            "key_metrics": ["Revenue:215.9B"],
                        },
                    }
                ),
                "learning_context": {
                    "available": True,
                    "preferred_direction": "long",
                    "long_case": {
                        "directional_success_probability": 0.76,
                        "expected_return": 0.018,
                    },
                    "short_case": {
                        "directional_success_probability": 0.33,
                        "expected_return": 0.003,
                    },
                },
            }
        )

        self.assertIsNotNone(plan)
        self.assertIn('"rating":"BUY"', plan)

    def test_build_hold_plan_from_analysis_packet_can_upgrade_hold_with_learning_short_bias(self):
        plan = build_hold_plan_from_analysis_packet(
            {
                "analysis_packet": json.dumps(
                    {
                        "market": {
                            "action": "hold",
                            "bias": "bearish",
                            "confidence": 0.72,
                            "signals": ["Price stuck below resistance"],
                            "risks": ["Oversold bounce"],
                        },
                        "news": {
                            "action": "hold",
                            "bias": "neutral",
                            "confidence": 0.68,
                            "company_drivers": ["Demand stable"],
                            "risks": ["Macro headwinds"],
                        },
                        "fundamentals": {
                            "action": "hold",
                            "bias": "bullish",
                            "confidence": 0.75,
                            "strengths": ["Balance sheet strong"],
                            "weaknesses": ["Valuation elevated"],
                            "key_metrics": ["Revenue:215.9B"],
                        },
                    }
                ),
                "learning_context": {
                    "available": True,
                    "preferred_direction": "short",
                    "long_case": {
                        "directional_success_probability": 0.29,
                        "expected_return": -0.01,
                    },
                    "short_case": {
                        "directional_success_probability": 0.77,
                        "expected_return": 0.019,
                    },
                },
            }
        )

        self.assertIsNotNone(plan)
        self.assertIn('"rating":"SELL"', plan)

    def test_news_analyst_can_build_report_deterministically_for_current_date(self):
        analyst = create_news_analyst(_FailLLM())
        current_trade_date = date.today().strftime("%Y-%m-%d")
        snapshot = {
            "status": "ok",
            "company_news": {
                "status": "ok",
                "article_count": 2,
                "articles": [
                    {
                        "title": "NVIDIA expands AI cloud partnership",
                        "sentiment": "Bullish",
                    },
                    {
                        "title": "Supply constraints still limit shipments",
                        "sentiment": "Somewhat-Bearish",
                    },
                ],
            },
            "macro_news": {
                "status": "ok",
                "article_count": 1,
                "articles": [
                    {
                        "title": "Cooling inflation supports risk assets",
                        "sentiment": "Somewhat-Bullish",
                    }
                ],
            },
            "snapshot_meta": {"cache_status": "fresh", "kind": "combined_news", "source": "combined_news"},
        }

        with patch(
            "tradingagents.agents.analysts.news_analyst.get_combined_news_snapshot",
            new=_FakeTool(__import__("json").dumps(snapshot)),
        ):
            result = analyst(
                {
                    "trade_date": current_trade_date,
                    "company_of_interest": "NVDA",
                }
            )

        self.assertIn('"mode":"deterministic_from_snapshot"', result["news_report"])
        self.assertIn('"action":"hold"', result["news_report"])

    def test_news_analyst_keeps_llm_path_for_historical_date(self):
        analyst = create_news_analyst(
            _FakeLLM(
                '<COMPACT_JSON>{"bias":"neutral","confidence":0.5,"macro_drivers":[],"company_drivers":[],"risks":[],"watch_items":[],"action":"hold"}</COMPACT_JSON>'
            )
        )
        snapshot = {
            "status": "ok",
            "company_news": {"status": "ok", "article_count": 1, "articles": [{"title": "headline", "sentiment": "Neutral"}]},
            "macro_news": {"status": "ok", "article_count": 1, "articles": [{"title": "macro", "sentiment": "Neutral"}]},
            "snapshot_meta": {"cache_status": "hit", "kind": "combined_news", "source": "combined_news"},
        }

        with patch(
            "tradingagents.agents.analysts.news_analyst.get_combined_news_snapshot",
            new=_FakeTool(__import__("json").dumps(snapshot)),
        ):
            result = analyst(
                {
                    "trade_date": "2026-03-27",
                    "company_of_interest": "NVDA",
                }
            )

        self.assertIn('"bias":"neutral"', result["news_report"])

    def test_news_analyst_can_disable_current_date_fast_path_via_config(self):
        analyst = create_news_analyst(
            _FakeLLM(
                '<COMPACT_JSON>{"bias":"neutral","confidence":0.5,"macro_drivers":[],"company_drivers":[],"risks":[],"watch_items":[],"action":"hold"}</COMPACT_JSON>'
            )
        )
        current_trade_date = date.today().strftime("%Y-%m-%d")
        snapshot = {
            "status": "ok",
            "company_news": {"status": "ok", "article_count": 1, "articles": [{"title": "headline", "sentiment": "Bullish"}]},
            "macro_news": {"status": "ok", "article_count": 1, "articles": [{"title": "macro", "sentiment": "Bullish"}]},
            "snapshot_meta": {"cache_status": "hit", "kind": "combined_news", "source": "combined_news"},
        }

        with patch(
            "tradingagents.agents.analysts.news_analyst.get_combined_news_snapshot",
            new=_FakeTool(__import__("json").dumps(snapshot)),
        ), patch(
            "tradingagents.agents.analysts.news_analyst.get_config",
            return_value={"enable_current_date_fast_analysts": False},
        ):
            result = analyst(
                {
                    "trade_date": current_trade_date,
                    "company_of_interest": "NVDA",
                }
            )

        self.assertIn('"bias":"neutral"', result["news_report"])

    def test_market_analyst_can_build_report_deterministically_for_current_date(self):
        analyst = create_market_analyst(_FailLLM())
        current_trade_date = date.today().strftime("%Y-%m-%d")
        snapshot = {
            "status": "ok",
            "latest_bar": {"close": 100.0},
            "derived_indicators": {
                "close_10_ema": 102.0,
                "close_50_sma": 105.0,
                "macd": -1.2,
                "rsi": 42.0,
                "boll_lb": 98.0,
                "boll_ub": 110.0,
            },
            "window_stats": {"low": 95.0, "high": 112.0},
            "snapshot_meta": {"cache_status": "fresh", "kind": "market", "source": "market"},
        }

        with patch(
            "tradingagents.agents.analysts.market_analyst.get_market_snapshot",
            new=_FakeTool(__import__("json").dumps(snapshot)),
        ):
            result = analyst(
                {
                    "trade_date": current_trade_date,
                    "company_of_interest": "NVDA",
                }
            )

        self.assertIn('"mode":"deterministic_from_snapshot"', result["market_report"])
        self.assertIn('"action":"sell"', result["market_report"])

    def test_fundamentals_analyst_can_build_report_deterministically_for_current_date(self):
        analyst = create_fundamentals_analyst(_FailLLM())
        current_trade_date = date.today().strftime("%Y-%m-%d")
        snapshot = {
            "status": "ok",
            "overview": {
                "metrics": {
                    "revenue": 200_000_000_000.0,
                    "net_income": 80_000_000_000.0,
                    "free_cash_flow": 70_000_000_000.0,
                    "operating_cash_flow": 72_000_000_000.0,
                    "liabilities": 40_000_000_000.0,
                    "equity": 150_000_000_000.0,
                }
            },
            "balance_sheet": {"metrics": {"liabilities": 40_000_000_000.0, "equity": 150_000_000_000.0}},
            "cashflow": {"metrics": {"free_cash_flow": 70_000_000_000.0, "operating_cash_flow": 72_000_000_000.0}},
            "income_statement": {"metrics": {"revenue": 200_000_000_000.0, "net_income": 80_000_000_000.0}},
            "snapshot_meta": {"cache_status": "fresh", "kind": "fundamentals", "source": "fundamentals"},
        }

        with patch(
            "tradingagents.agents.analysts.fundamentals_analyst.get_fundamentals_snapshot_bundle",
            new=_FakeTool(__import__("json").dumps(snapshot)),
        ):
            result = analyst(
                {
                    "trade_date": current_trade_date,
                    "company_of_interest": "NVDA",
                }
            )

        self.assertIn('"mode":"deterministic_from_snapshot"', result["fundamentals_report"])
        self.assertIn('"balance_sheet_view":"strong"', result["fundamentals_report"])


if __name__ == "__main__":
    unittest.main()
