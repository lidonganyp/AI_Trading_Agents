# TradingAgents/graph/trading_graph.py

import os
from pathlib import Path
import json
import hashlib
import copy
from collections import Counter
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, Tuple, List, Optional

from langgraph.prebuilt import ToolNode

from tradingagents.llm_clients import create_llm_client
from tradingagents.llm_clients.openai_client import validate_openai_compatible_auth

from tradingagents.agents import *
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.agents.utils.memory import FinancialSituationMemory
from tradingagents.agents.utils.compact_json import compact_json_dumps
from tradingagents.agents.utils.state_packets import build_analysis_packet
from tradingagents.agents.utils.agent_states import (
    AgentState,
    InvestDebateState,
    RiskDebateState,
)
from tradingagents.signals import Signal, SignalRating, SignalValidationError
from tradingagents.dataflows.config import set_config
from tradingagents.dataflows import HistoricalDataProvider
from tradingagents.dataflows.utils import is_current_or_future_market_date
from tradingagents.runtime_settings import load_role_runtime_settings

# Import the new abstract tool methods from agent_utils
from tradingagents.agents.utils.agent_utils import (
    get_market_snapshot,
    get_company_news_snapshot,
    get_combined_news_snapshot,
    get_fundamentals_snapshot_bundle,
)
from tradingagents.agents.managers.portfolio_manager import (
    _apply_adaptive_candidate_context_to_portfolio_decision,
    _apply_flat_context_probe_to_portfolio_decision,
    _apply_learning_context_to_portfolio_decision,
    _canonicalize_portfolio_decision,
    _signal_trade_fields,
)

from .conditional_logic import ConditionalLogic
from .setup import GraphSetup
from .propagation import Propagator
from .reflection import Reflector
from .signal_processing import SignalProcessor


@lru_cache(maxsize=64)
def _validate_role_llm_probe_cached(
    *,
    api_key: str,
    base_url: str | None,
    timeout_seconds: float,
) -> None:
    validate_openai_compatible_auth(
        api_key=api_key,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
    )


class TradingAgentsGraph:
    """Main class that orchestrates the trading agents framework."""

    def __init__(
        self,
        selected_analysts=["market", "social", "news", "fundamentals"],
        debug=False,
        config: Dict[str, Any] = None,
        callbacks: Optional[List] = None,
    ):
        """Initialize the trading agents graph and components.

        Args:
            selected_analysts: List of analyst types to include
            debug: Whether to run in debug mode
            config: Configuration dictionary. If None, uses default config
            callbacks: Optional list of callback handlers (e.g., for tracking LLM/tool stats)
        """
        self.debug = debug
        self.config = config or DEFAULT_CONFIG
        self.callbacks = callbacks or []
        self.selected_analysts = selected_analysts
        self.graph_execution_mode = self.config.get("graph_execution_mode", "full")

        # Update the interface's config
        set_config(self.config)

        # Create necessary directories
        os.makedirs(
            os.path.join(self.config["project_dir"], "dataflows/data_cache"),
            exist_ok=True,
        )

        # Initialize LLMs with provider-specific thinking configuration
        llm_kwargs = self._get_provider_kwargs()

        # Add callbacks to kwargs if provided (passed to LLM constructor)
        if self.callbacks:
            llm_kwargs["callbacks"] = self.callbacks

        self.deep_thinking_llm = self._build_llm(
            provider=self.config["llm_provider"],
            model=self.config["deep_think_llm"],
            base_url=self.config.get("backend_url"),
            llm_kwargs=llm_kwargs,
        )
        self.quick_thinking_llm = self._build_llm(
            provider=self.config["llm_provider"],
            model=self.config["quick_think_llm"],
            base_url=self.config.get("backend_url"),
            llm_kwargs=llm_kwargs,
        )
        self.role_llms = self._build_role_llms(llm_kwargs)
        
        # Initialize memories
        self.bull_memory = FinancialSituationMemory("bull_memory", self.config)
        self.bear_memory = FinancialSituationMemory("bear_memory", self.config)
        self.trader_memory = FinancialSituationMemory("trader_memory", self.config)
        self.invest_judge_memory = FinancialSituationMemory("invest_judge_memory", self.config)
        self.portfolio_manager_memory = FinancialSituationMemory("portfolio_manager_memory", self.config)

        # Create tool nodes
        self.tool_nodes = self._create_tool_nodes()

        # Initialize components
        self.conditional_logic = ConditionalLogic(
            max_debate_rounds=self.config["max_debate_rounds"],
            max_risk_discuss_rounds=self.config["max_risk_discuss_rounds"],
        )
        self.graph_setup = GraphSetup(
            self.quick_thinking_llm,
            self.deep_thinking_llm,
            self.tool_nodes,
            self.bull_memory,
            self.bear_memory,
            self.trader_memory,
            self.invest_judge_memory,
            self.portfolio_manager_memory,
            self.conditional_logic,
            graph_execution_mode=self.config.get("graph_execution_mode", "full"),
            role_llms=self.role_llms,
        )

        self.propagator = Propagator()
        self.reflector = Reflector(self.quick_thinking_llm)
        self.signal_processor = SignalProcessor(self.quick_thinking_llm)
        self._learning_provider = None

        # State tracking
        self.curr_state = None
        self.ticker = None
        self.log_states_dict = {}  # date to full state dict

        # Set up the graph
        self.graph = self.graph_setup.setup_graph(selected_analysts)
        self.analyst_graphs = {
            analyst_type: self.graph_setup.setup_single_analyst_graph(analyst_type)
            for analyst_type in selected_analysts
        }

    def _build_role_llms(self, default_llm_kwargs: Dict[str, Any]) -> Dict[str, Any]:
        role_llms: Dict[str, Any] = {}
        for role in [
            *self.selected_analysts,
            "research_manager",
            "trader",
            "aggressive",
            "conservative",
            "neutral",
            "portfolio_manager",
            "direct_portfolio_manager",
        ]:
            role_settings = load_role_runtime_settings(role)
            if not role_settings.get("override_active"):
                continue

            _validate_role_llm_probe_cached(
                api_key=role_settings["api_key"],
                base_url=role_settings["base_url"],
                timeout_seconds=15.0,
            )
            llm_kwargs = dict(default_llm_kwargs)
            llm_kwargs["api_key"] = role_settings["api_key"]
            if role_settings.get("reasoning_effort"):
                llm_kwargs["reasoning_effort"] = role_settings["reasoning_effort"]
            else:
                llm_kwargs.pop("reasoning_effort", None)
            if role_settings.get("temperature") is not None:
                llm_kwargs["temperature"] = float(role_settings["temperature"])
            else:
                llm_kwargs.pop("temperature", None)
            if role_settings.get("top_p") is not None:
                llm_kwargs["top_p"] = float(role_settings["top_p"])
            else:
                llm_kwargs.pop("top_p", None)
            if role_settings.get("seed") is not None:
                llm_kwargs["seed"] = int(role_settings["seed"])
            else:
                llm_kwargs.pop("seed", None)
            role_llms[role] = self._build_llm(
                provider=self.config["llm_provider"],
                model=role_settings["model"],
                base_url=role_settings.get("base_url"),
                llm_kwargs=llm_kwargs,
            )
        return role_llms

    @staticmethod
    @lru_cache(maxsize=128)
    def _build_cached_llm(
        provider: str,
        model: str,
        base_url: str | None,
        api_key: str | None,
        reasoning_effort: str | None,
        temperature: float | None,
        top_p: float | None,
        seed: int | None,
        timeout: float | None,
        max_retries: int | None,
    ):
        kwargs = {}
        if api_key:
            kwargs["api_key"] = api_key
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p
        if seed is not None:
            kwargs["seed"] = seed
        if timeout is not None:
            kwargs["timeout"] = timeout
        if max_retries is not None:
            kwargs["max_retries"] = max_retries
        client = create_llm_client(
            provider=provider,
            model=model,
            base_url=base_url,
            **kwargs,
        )
        return client.get_llm()

    def _build_llm(
        self,
        *,
        provider: str,
        model: str,
        base_url: str | None,
        llm_kwargs: Dict[str, Any],
    ):
        if self.callbacks or any(
            key in llm_kwargs for key in ("callbacks", "http_client", "http_async_client")
        ):
            client = create_llm_client(
                provider=provider,
                model=model,
                base_url=base_url,
                **llm_kwargs,
            )
            return client.get_llm()

        return self._build_cached_llm(
            provider,
            model,
            base_url,
            llm_kwargs.get("api_key"),
            llm_kwargs.get("reasoning_effort"),
            None if llm_kwargs.get("temperature") is None else float(llm_kwargs["temperature"]),
            None if llm_kwargs.get("top_p") is None else float(llm_kwargs["top_p"]),
            None if llm_kwargs.get("seed") is None else int(llm_kwargs["seed"]),
            None if llm_kwargs.get("timeout") is None else float(llm_kwargs["timeout"]),
            None if llm_kwargs.get("max_retries") is None else int(llm_kwargs["max_retries"]),
        )

    def _get_provider_kwargs(self) -> Dict[str, Any]:
        """Get provider-specific kwargs for LLM client creation."""
        kwargs = {}
        provider = self.config.get("llm_provider", "").lower()

        if provider == "google":
            thinking_level = self.config.get("google_thinking_level")
            if thinking_level:
                kwargs["thinking_level"] = thinking_level

        elif provider == "openai":
            reasoning_effort = self.config.get("openai_reasoning_effort")
            if reasoning_effort:
                kwargs["reasoning_effort"] = reasoning_effort
            if self.config.get("openai_temperature") is not None:
                kwargs["temperature"] = float(self.config["openai_temperature"])
            if self.config.get("openai_top_p") is not None:
                kwargs["top_p"] = float(self.config["openai_top_p"])
            if self.config.get("openai_seed") is not None:
                kwargs["seed"] = int(self.config["openai_seed"])

        elif provider == "anthropic":
            effort = self.config.get("anthropic_effort")
            if effort:
                kwargs["effort"] = effort

        timeout = self.config.get("llm_timeout_seconds")
        if timeout is not None:
            kwargs["timeout"] = float(timeout)

        max_retries = self.config.get("llm_max_retries")
        if max_retries is not None:
            kwargs["max_retries"] = int(max_retries)

        return kwargs

    def _create_tool_nodes(self) -> Dict[str, ToolNode]:
        """Create tool nodes for different data sources using abstract methods."""
        return {
            "market": ToolNode(
                [
                    get_market_snapshot,
                ]
            ),
            "social": ToolNode(
                [
                    get_company_news_snapshot,
                ]
            ),
            "news": ToolNode(
                [
                    get_combined_news_snapshot,
                ]
            ),
            "fundamentals": ToolNode(
                [
                    get_fundamentals_snapshot_bundle,
                ]
            ),
        }

    def propagate(self, company_name, trade_date, state_overrides: Dict[str, Any] | None = None):
        """Run the trading agents graph for a company on a specific date."""

        self.ticker = company_name
        self.curr_state = None
        self.log_states_dict = {}

        # Initialize state
        init_agent_state = self.propagator.create_initial_state(
            company_name, trade_date
        )
        if state_overrides:
            init_agent_state.update(copy.deepcopy(state_overrides))
        init_agent_state["learning_context"] = self._build_learning_context(
            company_name, trade_date
        )
        args = self.propagator.get_graph_args()

        if self.graph_execution_mode in {"full", "compressed", "minimal", "direct"}:
            final_state = self._invoke_staged_mode(init_agent_state)
        elif self.debug:
            # Debug mode with tracing
            trace = []
            for chunk in self.graph.stream(init_agent_state, **args):
                if len(chunk["messages"]) == 0:
                    pass
                else:
                    chunk["messages"][-1].pretty_print()
                    trace.append(chunk)

            final_state = trace[-1]
        else:
            # Standard mode without tracing
            final_state = self.graph.invoke(init_agent_state, **args)

        # Store current state for reflection
        self.curr_state = final_state

        # Log state
        self._log_state(trade_date, final_state)

        # Return decision and processed signal
        return final_state, self.process_signal(
            final_state["final_trade_decision"],
            final_state.get("final_trade_signal"),
        )

    def propagate_with_signal(self, company_name, trade_date, state_overrides: Dict[str, Any] | None = None):
        """Run the graph and return the structured trading signal."""
        final_state, _ = self.propagate(company_name, trade_date, state_overrides=state_overrides)
        return final_state, self.get_structured_signal(final_state)

    def _invoke_staged_mode(self, init_agent_state: Dict[str, Any]) -> Dict[str, Any]:
        company_name = init_agent_state["company_of_interest"]
        trade_date = init_agent_state["trade_date"]
        final_state = init_agent_state.copy()
        checkpoint_state = self._load_stage_checkpoint(company_name, trade_date)
        final_state.update(checkpoint_state)
        profile = self._ensure_execution_profile(final_state)
        if self.graph_execution_mode == "full":
            profile["mode"] = "full_staged"
        else:
            profile["mode"] = f"{self.graph_execution_mode}_staged"
        profile["selected_analysts"] = list(self.selected_analysts)
        profile["checkpoint_loaded"] = bool(checkpoint_state)
        if final_state.get("learning_context"):
            profile["learning_context_available"] = bool(
                final_state["learning_context"].get("available")
            )
        total_start = self._now()

        try:
            self._run_parallel_analysts(final_state, company_name, trade_date, profile)
            if self.graph_execution_mode == "direct":
                self._run_direct_portfolio_stage(final_state, company_name, trade_date, profile)
            elif self.graph_execution_mode == "minimal":
                self._run_investment_debate_stage(final_state, company_name, trade_date, profile)
                self._run_minimal_portfolio_stage(final_state, company_name, trade_date, profile)
            else:
                self._run_investment_debate_stage(final_state, company_name, trade_date, profile)
                self._run_trader_stage(final_state, company_name, trade_date, profile)
                self._run_risk_stage(final_state, company_name, trade_date, profile)
            profile["total_duration_seconds"] = round(self._now() - total_start, 6)
            self._clear_stage_checkpoint(company_name, trade_date)
            return final_state
        except Exception:
            profile["total_duration_seconds"] = round(self._now() - total_start, 6)
            self._save_stage_checkpoint(company_name, trade_date, final_state)
            raise

    def _run_parallel_analysts(
        self,
        state: Dict[str, Any],
        company_name: str,
        trade_date: str,
        profile: Dict[str, Any],
    ) -> None:
        field_map = {
            "market": "market_report",
            "social": "sentiment_report",
            "news": "news_report",
            "fundamentals": "fundamentals_report",
        }
        analyst_profile = profile.setdefault("analyst_stages", {})
        pending = [
            analyst_type
            for analyst_type in self.selected_analysts
            if not state.get(field_map[analyst_type])
        ]
        for analyst_type in self.selected_analysts:
            analyst_profile.setdefault(analyst_type, {})
            if state.get(field_map[analyst_type]):
                analyst_profile[analyst_type]["checkpoint_hit"] = True
        if not pending:
            profile["analyst_stage_duration_seconds"] = 0.0
            return

        stage_start = self._now()
        executor = ThreadPoolExecutor(max_workers=len(pending))
        futures = {
            executor.submit(self._run_single_analyst, analyst_type, company_name, trade_date): analyst_type
            for analyst_type in pending
        }
        try:
            for future in as_completed(futures):
                analyst_type = futures[future]
                field_name = field_map[analyst_type]
                try:
                    result_state = future.result()
                except Exception as exc:
                    raise RuntimeError(f"{analyst_type} analyst stage failed: {exc}") from exc
                state[field_name] = result_state.get(field_name, "")
                state["analysis_packet"] = build_analysis_packet(state)
                if result_state.get("snapshot_meta"):
                    merged_meta = dict(state.get("snapshot_meta", {}))
                    merged_meta.update(result_state["snapshot_meta"])
                    state["snapshot_meta"] = merged_meta
                analyst_profile[analyst_type]["checkpoint_hit"] = False
                analyst_profile[analyst_type]["duration_seconds"] = round(
                    result_state.get("_stage_duration_seconds", 0.0), 6
                )
                self._update_snapshot_profile(profile, state)
                self._save_stage_checkpoint(company_name, trade_date, state)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
        profile["analyst_stage_duration_seconds"] = round(self._now() - stage_start, 6)

    def _run_single_analyst(
        self,
        analyst_type: str,
        company_name: str,
        trade_date: str,
    ) -> Dict[str, Any]:
        started = self._now()
        graph = self.analyst_graphs[analyst_type]
        init_state = self.propagator.create_initial_state(company_name, trade_date)
        result = graph.invoke(init_state, {"recursion_limit": self.propagator.max_recur_limit})
        result["_stage_duration_seconds"] = round(self._now() - started, 6)
        return result

    def _run_investment_debate_stage(
        self,
        state: Dict[str, Any],
        company_name: str,
        trade_date: str,
        profile: Dict[str, Any],
    ) -> None:
        if state.get("investment_plan"):
            profile["investment_debate_duration_seconds"] = 0.0
            profile["investment_debate_checkpoint_hit"] = True
            return

        profile["investment_debate_checkpoint_hit"] = False
        stage_start = self._now()
        short_circuit_payload = self._maybe_short_circuit_investment_stage(state)
        if short_circuit_payload is not None:
            state.update(short_circuit_payload)
            self._save_stage_checkpoint(company_name, trade_date, state)
            profile["investment_debate_duration_seconds"] = round(self._now() - stage_start, 6)
            profile["investment_short_circuit"] = "analysis_packet_hold"
            return

        research_manager_node = create_research_manager(
            self.deep_thinking_llm, self.invest_judge_memory
        )
        if self.conditional_logic.max_debate_rounds <= 0:
            state.update(research_manager_node(state))
            self._save_stage_checkpoint(company_name, trade_date, state)
            profile["investment_debate_duration_seconds"] = round(self._now() - stage_start, 6)
            return

        bull_node = create_bull_researcher(self.quick_thinking_llm, self.bull_memory)
        bear_node = create_bear_researcher(self.quick_thinking_llm, self.bear_memory)

        if (
            self.conditional_logic.max_debate_rounds == 1
            and not state["investment_debate_state"].get("history")
        ):
            bull_result, bear_result = self._run_parallel_investment_openers(
                state,
                bull_node=bull_node,
                bear_node=bear_node,
            )
            bull_argument = bull_result["investment_debate_state"]["current_response"]
            bear_argument = bear_result["investment_debate_state"]["current_response"]
            state["investment_debate_state"] = {
                "history": f"{bull_argument}\n{bear_argument}",
                "bull_history": bull_argument,
                "bear_history": bear_argument,
                "current_response": bear_argument,
                "judge_decision": "",
                "count": 2,
            }
            self._save_stage_checkpoint(company_name, trade_date, state)
            state.update(research_manager_node(state))
            self._save_stage_checkpoint(company_name, trade_date, state)
            profile["investment_debate_duration_seconds"] = round(self._now() - stage_start, 6)
            return

        next_node = (
            "Bull Researcher"
            if not state["investment_debate_state"].get("history")
            else self.conditional_logic.should_continue_debate(state)
        )
        while next_node != "Research Manager":
            if next_node == "Bull Researcher":
                state.update(bull_node(state))
            elif next_node == "Bear Researcher":
                state.update(bear_node(state))
            else:
                raise RuntimeError(f"Unexpected investment debate node: {next_node}")
            self._save_stage_checkpoint(company_name, trade_date, state)
            next_node = self.conditional_logic.should_continue_debate(state)

        state.update(research_manager_node(state))
        self._save_stage_checkpoint(company_name, trade_date, state)
        profile["investment_debate_duration_seconds"] = round(self._now() - stage_start, 6)

    def _maybe_short_circuit_investment_stage(self, state: Dict[str, Any]) -> Dict[str, Any] | None:
        if not self.config.get("enable_current_date_investment_short_circuit", True):
            return None
        trade_date = str(state.get("trade_date", ""))
        if not trade_date or not is_current_or_future_market_date(trade_date):
            return None

        plan_text = build_hold_plan_from_analysis_packet(state)
        if not plan_text:
            return None

        investment_state = dict(state.get("investment_debate_state", {}))
        investment_state["judge_decision"] = plan_text
        investment_state["current_response"] = plan_text
        return {
            "investment_debate_state": investment_state,
            "investment_plan": plan_text,
        }

    def _run_trader_stage(
        self,
        state: Dict[str, Any],
        company_name: str,
        trade_date: str,
        profile: Dict[str, Any],
    ) -> None:
        if state.get("trader_investment_plan"):
            profile["trader_stage_duration_seconds"] = 0.0
            profile["trader_checkpoint_hit"] = True
            return
        profile["trader_checkpoint_hit"] = False
        stage_start = self._now()
        trader_node = create_trader(self.quick_thinking_llm, self.trader_memory)
        state.update(trader_node(state))
        self._save_stage_checkpoint(company_name, trade_date, state)
        profile["trader_stage_duration_seconds"] = round(self._now() - stage_start, 6)

    def _run_risk_stage(
        self,
        state: Dict[str, Any],
        company_name: str,
        trade_date: str,
        profile: Dict[str, Any],
    ) -> None:
        if state.get("final_trade_decision"):
            profile["risk_stage_duration_seconds"] = 0.0
            profile["risk_checkpoint_hit"] = True
            return

        profile["risk_checkpoint_hit"] = False
        stage_start = self._now()
        short_circuit_payload = self._maybe_short_circuit_risk_stage(state)
        if short_circuit_payload is not None:
            state.update(short_circuit_payload)
            self._save_stage_checkpoint(company_name, trade_date, state)
            profile["risk_stage_duration_seconds"] = round(self._now() - stage_start, 6)
            profile["risk_short_circuit"] = "trader_hold"
            return

        portfolio_manager_node = create_portfolio_manager(
            self.deep_thinking_llm, self.portfolio_manager_memory
        )
        if self.conditional_logic.max_risk_discuss_rounds <= 0:
            state.update(portfolio_manager_node(state))
            self._save_stage_checkpoint(company_name, trade_date, state)
            profile["risk_stage_duration_seconds"] = round(self._now() - stage_start, 6)
            return

        aggressive_node = create_aggressive_debator(self.quick_thinking_llm)
        conservative_node = create_conservative_debator(self.quick_thinking_llm)
        neutral_node = create_neutral_debator(self.quick_thinking_llm)
        node_map = {
            "Aggressive Analyst": aggressive_node,
            "Conservative Analyst": conservative_node,
            "Neutral Analyst": neutral_node,
        }

        if (
            self.conditional_logic.max_risk_discuss_rounds == 1
            and not state["risk_debate_state"].get("history")
        ):
            aggressive_result, conservative_result, neutral_result = self._run_parallel_risk_openers(
                state,
                aggressive_node=aggressive_node,
                conservative_node=conservative_node,
                neutral_node=neutral_node,
            )
            aggressive_argument = aggressive_result["risk_debate_state"]["current_aggressive_response"]
            conservative_argument = conservative_result["risk_debate_state"]["current_conservative_response"]
            neutral_argument = neutral_result["risk_debate_state"]["current_neutral_response"]
            state["risk_debate_state"] = {
                "history": f"{aggressive_argument}\n{conservative_argument}\n{neutral_argument}",
                "aggressive_history": aggressive_argument,
                "conservative_history": conservative_argument,
                "neutral_history": neutral_argument,
                "latest_speaker": "Neutral",
                "current_aggressive_response": aggressive_argument,
                "current_conservative_response": conservative_argument,
                "current_neutral_response": neutral_argument,
                "judge_decision": "",
                "count": 3,
            }
            self._save_stage_checkpoint(company_name, trade_date, state)
            state.update(portfolio_manager_node(state))
            self._save_stage_checkpoint(company_name, trade_date, state)
            profile["risk_stage_duration_seconds"] = round(self._now() - stage_start, 6)
            return

        next_node = (
            "Aggressive Analyst"
            if not state["risk_debate_state"].get("history")
            else self.conditional_logic.should_continue_risk_analysis(state)
        )
        while next_node != "Portfolio Manager":
            try:
                state.update(node_map[next_node](state))
            except KeyError as exc:
                raise RuntimeError(f"Unexpected risk debate node: {next_node}") from exc
            self._save_stage_checkpoint(company_name, trade_date, state)
            next_node = self.conditional_logic.should_continue_risk_analysis(state)

        state.update(portfolio_manager_node(state))
        self._save_stage_checkpoint(company_name, trade_date, state)
        profile["risk_stage_duration_seconds"] = round(self._now() - stage_start, 6)

    def _run_direct_portfolio_stage(
        self,
        state: Dict[str, Any],
        company_name: str,
        trade_date: str,
        profile: Dict[str, Any],
    ) -> None:
        if state.get("final_trade_decision"):
            profile["direct_portfolio_manager_duration_seconds"] = 0.0
            profile["direct_portfolio_manager_checkpoint_hit"] = True
            return

        profile["direct_portfolio_manager_checkpoint_hit"] = False
        stage_start = self._now()
        direct_pm_node = create_direct_portfolio_manager(
            self.role_llms.get("direct_portfolio_manager", self.deep_thinking_llm),
            self.portfolio_manager_memory,
        )
        state.update(direct_pm_node(state))
        self._save_stage_checkpoint(company_name, trade_date, state)
        profile["direct_portfolio_manager_duration_seconds"] = round(self._now() - stage_start, 6)

    def _run_minimal_portfolio_stage(
        self,
        state: Dict[str, Any],
        company_name: str,
        trade_date: str,
        profile: Dict[str, Any],
    ) -> None:
        if state.get("final_trade_decision"):
            profile["risk_stage_duration_seconds"] = 0.0
            profile["risk_checkpoint_hit"] = True
            return

        profile["risk_checkpoint_hit"] = False
        stage_start = self._now()
        portfolio_manager_node = create_portfolio_manager(
            self.deep_thinking_llm, self.portfolio_manager_memory
        )
        state.update(portfolio_manager_node(state))
        self._save_stage_checkpoint(company_name, trade_date, state)
        profile["risk_stage_duration_seconds"] = round(self._now() - stage_start, 6)

    def _maybe_short_circuit_risk_stage(self, state: Dict[str, Any]) -> Dict[str, Any] | None:
        if not self.config.get("enable_current_date_risk_short_circuit", True):
            return None
        trader_signal = state.get("trader_signal") or {}
        trader_plan = {}
        trader_plan_text = state.get("trader_investment_plan", "")
        if isinstance(trader_plan_text, str):
            try:
                trader_plan = json.loads(trader_plan_text)
            except Exception:
                trader_plan = {}

        rating = str(trader_signal.get("rating") or trader_plan.get("rating") or "").upper()
        if rating != "HOLD":
            return None

        confidence = trader_signal.get("confidence", trader_plan.get("confidence", 0.6))
        try:
            confidence = max(0.0, min(float(confidence), 1.0))
        except Exception:
            confidence = 0.6

        thesis = str(
            trader_signal.get("thesis")
            or trader_plan.get("thesis")
            or "Trader indicates no-action."
        ).strip()[:240]
        learning_context = state.get("learning_context") or {}
        adaptive_candidate_context = state.get("adaptive_candidate_context") or {}
        final_rating = "HOLD"
        execution: list[str] = []
        risk_flags: list[str] = []
        final_rating, confidence, execution, risk_flags, learning_meta = (
            _apply_learning_context_to_portfolio_decision(
                final_rating=final_rating,
                confidence=confidence,
                execution=execution,
                risk_flags=risk_flags,
                learning_context=learning_context,
            )
        )
        final_rating, confidence, execution, risk_flags, adaptive_meta = (
            _apply_adaptive_candidate_context_to_portfolio_decision(
                final_rating=final_rating,
                confidence=confidence,
                execution=execution,
                risk_flags=risk_flags,
                adaptive_candidate_context=adaptive_candidate_context,
            )
        )
        final_rating, confidence, execution, risk_flags, flat_probe_meta = (
            _apply_flat_context_probe_to_portfolio_decision(
                final_rating=final_rating,
                confidence=confidence,
                execution=execution,
                risk_flags=risk_flags,
                learning_context=learning_context,
            )
        )
        final_rating, confidence, execution, risk_flags, canonical_meta = (
            _canonicalize_portfolio_decision(
                final_rating=final_rating,
                confidence=confidence,
                execution=execution,
                risk_flags=risk_flags,
            )
        )
        signal_trade_meta = dict(adaptive_meta)
        signal_trade_meta["learning_notes"] = list(flat_probe_meta.get("notes", []) or [])
        decision_payload = {
            "rating": final_rating,
            "confidence": round(confidence, 6),
            "thesis": thesis,
            "execution": execution[:5],
            "risk_flags": risk_flags[:6],
        }
        signal_payload = {
            "ticker": state["company_of_interest"],
            "rating": final_rating,
            "confidence": round(confidence, 6),
            **_signal_trade_fields(final_rating, adaptive_meta=signal_trade_meta),
            "thesis": thesis,
            "metadata": {
                "source": "portfolio_manager",
                "mode": "deterministic_from_trader_hold",
                "snapshot_meta": state.get("snapshot_meta", {}),
                "learning_context": learning_meta,
                "adaptive_candidate_context": adaptive_meta,
                "flat_context_probe": flat_probe_meta,
                "canonicalization": canonical_meta,
            },
        }
        narrative = compact_json_dumps(decision_payload)
        risk_state = dict(state.get("risk_debate_state", {}))
        risk_state["judge_decision"] = narrative
        return {
            "risk_debate_state": risk_state,
            "final_trade_decision": narrative,
            "final_trade_signal": signal_payload,
        }

    @staticmethod
    def _run_parallel_investment_openers(state, *, bull_node, bear_node):
        with ThreadPoolExecutor(max_workers=2) as executor:
            bull_future = executor.submit(bull_node, copy.deepcopy(state))
            bear_future = executor.submit(bear_node, copy.deepcopy(state))
            return bull_future.result(), bear_future.result()

    @staticmethod
    def _run_parallel_risk_openers(state, *, aggressive_node, conservative_node, neutral_node):
        with ThreadPoolExecutor(max_workers=3) as executor:
            aggressive_future = executor.submit(aggressive_node, copy.deepcopy(state))
            conservative_future = executor.submit(conservative_node, copy.deepcopy(state))
            neutral_future = executor.submit(neutral_node, copy.deepcopy(state))
            return (
                aggressive_future.result(),
                conservative_future.result(),
                neutral_future.result(),
            )

    @staticmethod
    def _now() -> float:
        import time

        return time.perf_counter()

    @staticmethod
    def _ensure_execution_profile(state: Dict[str, Any]) -> Dict[str, Any]:
        profile = state.get("execution_profile")
        if not isinstance(profile, dict):
            profile = {}
            state["execution_profile"] = profile
        return profile

    @staticmethod
    def _update_snapshot_profile(profile: Dict[str, Any], state: Dict[str, Any]) -> None:
        snapshot_meta = state.get("snapshot_meta") or {}
        profile["snapshot_meta"] = snapshot_meta
        counts = Counter(
            meta.get("cache_status", "unknown")
            for meta in snapshot_meta.values()
            if isinstance(meta, dict)
        )
        profile["snapshot_cache_status_counts"] = dict(counts)

    def _checkpoint_root(self) -> Path:
        root = Path(self.config.get("results_dir", "./results"))
        if not root.is_absolute():
            root = Path(self.config["project_dir"]).resolve().parent / root
        checkpoint_root = root / "full_stage_checkpoints"
        checkpoint_root.mkdir(parents=True, exist_ok=True)
        return checkpoint_root

    def _checkpoint_path(self, company_name: str, trade_date: str) -> Path:
        signature = hashlib.sha1(
            json.dumps(
                {
                    "selected_analysts": self.selected_analysts,
                    "llm_provider": self.config.get("llm_provider"),
                    "deep_think_llm": self.config.get("deep_think_llm"),
                    "quick_think_llm": self.config.get("quick_think_llm"),
                    "max_debate_rounds": self.config.get("max_debate_rounds"),
                    "max_risk_discuss_rounds": self.config.get("max_risk_discuss_rounds"),
                    "graph_execution_mode": self.graph_execution_mode,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()[:12]
        safe_company = company_name.upper().replace("/", "_")
        return self._checkpoint_root() / f"{safe_company}_{trade_date}_{signature}.json"

    def _checkpoint_payload(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "company_of_interest": state["company_of_interest"],
            "trade_date": state["trade_date"],
            "market_report": state.get("market_report", ""),
            "sentiment_report": state.get("sentiment_report", ""),
            "news_report": state.get("news_report", ""),
            "fundamentals_report": state.get("fundamentals_report", ""),
            "analysis_packet": state.get("analysis_packet", ""),
            "snapshot_meta": state.get("snapshot_meta", {}),
            "execution_profile": state.get("execution_profile", {}),
            "learning_context": state.get("learning_context", {}),
            "investment_debate_state": state.get("investment_debate_state", {}),
            "investment_plan": state.get("investment_plan", ""),
            "trader_investment_plan": state.get("trader_investment_plan", ""),
            "trader_signal": state.get("trader_signal", {}),
            "risk_debate_state": state.get("risk_debate_state", {}),
            "final_trade_decision": state.get("final_trade_decision", ""),
            "final_trade_signal": state.get("final_trade_signal", {}),
        }

    def _load_stage_checkpoint(
        self,
        company_name: str,
        trade_date: str,
    ) -> Dict[str, Any]:
        checkpoint_path = self._checkpoint_path(company_name, trade_date)
        if not checkpoint_path.exists():
            return {}
        try:
            return json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def _save_stage_checkpoint(
        self,
        company_name: str,
        trade_date: str,
        state: Dict[str, Any],
    ) -> None:
        checkpoint_path = self._checkpoint_path(company_name, trade_date)
        checkpoint_path.write_text(
            json.dumps(self._checkpoint_payload(state), indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _clear_stage_checkpoint(self, company_name: str, trade_date: str) -> None:
        checkpoint_path = self._checkpoint_path(company_name, trade_date)
        checkpoint_path.unlink(missing_ok=True)

    def _log_state(self, trade_date, final_state):
        """Log the final state to a JSON file."""
        investment_debate_state = final_state.get("investment_debate_state") or {}
        risk_debate_state = final_state.get("risk_debate_state") or {}
        self.log_states_dict[str(trade_date)] = {
            "company_of_interest": final_state["company_of_interest"],
            "trade_date": final_state["trade_date"],
            "market_report": final_state.get("market_report", ""),
            "sentiment_report": final_state.get("sentiment_report", ""),
            "news_report": final_state.get("news_report", ""),
            "fundamentals_report": final_state.get("fundamentals_report", ""),
            "analysis_packet": final_state.get("analysis_packet", ""),
            "snapshot_meta": final_state.get("snapshot_meta", {}),
            "learning_context": final_state.get("learning_context", {}),
            "investment_debate_state": {
                "bull_history": investment_debate_state.get("bull_history", ""),
                "bear_history": investment_debate_state.get("bear_history", ""),
                "history": investment_debate_state.get("history", ""),
                "current_response": investment_debate_state.get("current_response", ""),
                "judge_decision": investment_debate_state.get("judge_decision", ""),
            },
            "trader_investment_decision": final_state.get("trader_investment_plan", ""),
            "risk_debate_state": {
                "aggressive_history": risk_debate_state.get("aggressive_history", ""),
                "conservative_history": risk_debate_state.get("conservative_history", ""),
                "neutral_history": risk_debate_state.get("neutral_history", ""),
                "history": risk_debate_state.get("history", ""),
                "judge_decision": risk_debate_state.get("judge_decision", ""),
            },
            "investment_plan": final_state.get("investment_plan", ""),
            "final_trade_decision": final_state.get("final_trade_decision", ""),
            "trader_signal": final_state.get("trader_signal", {}),
            "final_trade_signal": final_state.get("final_trade_signal", {}),
            "execution_profile": final_state.get("execution_profile", {}),
        }

        # Save to file
        directory = Path(f"eval_results/{self.ticker}/TradingAgentsStrategy_logs/")
        directory.mkdir(parents=True, exist_ok=True)

        with open(
            f"eval_results/{self.ticker}/TradingAgentsStrategy_logs/full_states_log_{trade_date}.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(self.log_states_dict, f, indent=4)

    def reflect_and_remember(self, returns_losses):
        """Reflect on decisions and update memory based on returns."""
        self.reflector.reflect_bull_researcher(
            self.curr_state, returns_losses, self.bull_memory
        )
        self.reflector.reflect_bear_researcher(
            self.curr_state, returns_losses, self.bear_memory
        )
        self.reflector.reflect_trader(
            self.curr_state, returns_losses, self.trader_memory
        )
        self.reflector.reflect_invest_judge(
            self.curr_state, returns_losses, self.invest_judge_memory
        )
        self.reflector.reflect_portfolio_manager(
            self.curr_state, returns_losses, self.portfolio_manager_memory
        )

    def get_structured_signal(self, final_state) -> Signal:
        """Return a structured signal, falling back to text extraction when needed."""
        structured = final_state.get("final_trade_signal") or {}
        if structured:
            signal = Signal.from_dict(structured)
            metadata = dict(signal.metadata)
            metadata["graph_execution_mode"] = self.graph_execution_mode
            execution_profile = final_state.get("execution_profile")
            if isinstance(execution_profile, dict) and execution_profile:
                metadata["execution_profile"] = copy.deepcopy(execution_profile)
            learning_context = final_state.get("learning_context")
            if isinstance(learning_context, dict) and learning_context:
                metadata["learning_context"] = copy.deepcopy(learning_context)
            return Signal(
                ticker=signal.ticker,
                rating=signal.rating,
                confidence=signal.confidence,
                entry_timing=signal.entry_timing,
                target_weight_hint=signal.target_weight_hint,
                holding_horizon_days=signal.holding_horizon_days,
                stop_loss_pct=signal.stop_loss_pct,
                take_profit_pct=signal.take_profit_pct,
                thesis=signal.thesis,
                metadata=metadata,
            )

        rating = self.process_signal(final_state["final_trade_decision"]).strip().upper()
        try:
            rating_enum = SignalRating(rating)
        except ValueError as exc:
            raise SignalValidationError(
                f"Unable to coerce final trade decision into a supported structured rating: {rating}"
            ) from exc

        return Signal(
            ticker=final_state["company_of_interest"],
            rating=rating_enum,
            confidence=0.5,
            thesis=final_state["final_trade_decision"],
            metadata={
                "source": "fallback_from_text",
                "graph_execution_mode": self.graph_execution_mode,
                "learning_context": copy.deepcopy(final_state.get("learning_context", {})),
            },
        )

    def _build_learning_context(self, company_name: str, trade_date: str) -> Dict[str, Any]:
        if not self.config.get("enable_learning_context", True):
            return {"available": False, "reason": "disabled_by_config"}
        try:
            from tradingagents.learning import (
                build_learning_context,
                default_meta_model_path,
            )

            model_path = self.config.get("meta_model_path") or os.getenv(
                "TRADINGAGENTS_META_MODEL_PATH", ""
            )
            if not model_path:
                model_path = default_meta_model_path()
            provider = self._learning_provider
            if provider is None:
                provider = HistoricalDataProvider(
                    config=self.config.copy() | {"historical_mode": True}
                )
                self._learning_provider = provider
            context = build_learning_context(
                provider=provider,
                ticker=company_name,
                trade_date=trade_date,
                model_path=model_path,
            )
            return context
        except Exception as exc:
            return {
                "available": False,
                "reason": f"learning_context_error: {exc}",
            }

    def process_signal(self, full_signal, signal_payload=None):
        """Process a signal to extract the core decision."""
        if signal_payload:
            try:
                return Signal.from_dict(signal_payload).rating.value
            except SignalValidationError:
                pass
        return self.signal_processor.process_signal(full_signal)
