import functools
import json

from langchain_core.messages import AIMessage

from tradingagents.agents.utils.agent_utils import build_instrument_context
from tradingagents.agents.utils.compact_json import (
    build_compact_json_instruction,
    compact_json_dumps,
    extract_compact_json,
)
from tradingagents.agents.utils.state_packets import get_analysis_packet
from tradingagents.signals import build_signal_json_instruction, extract_structured_signal, SignalValidationError


def _normalize_learning_context(learning_context: dict | None) -> dict:
    context = dict(learning_context or {})
    if not context.get("available"):
        return {}
    return context


def _normalize_adaptive_candidate_context(adaptive_candidate_context: dict | None) -> dict:
    context = dict(adaptive_candidate_context or {})
    if not context.get("selected_external"):
        return {}
    return context


def _apply_adaptive_candidate_context_to_trader_plan(
    *,
    rating: str,
    confidence: float,
    thesis: str,
    execution: list[str],
    risk_limits: list[str],
    adaptive_candidate_context: dict | None,
) -> tuple[str, float, list[str], list[str], dict]:
    context = _normalize_adaptive_candidate_context(adaptive_candidate_context)
    notes: list[str] = []
    if not context:
        return rating, confidence, execution, risk_limits, {
            "used": False,
            "selected_external": False,
            "notes": notes,
        }

    learning_calibration = dict(context.get("learning_calibration", {}) or {})
    preferred_direction = str(
        learning_calibration.get("preferred_direction", "flat") or "flat"
    ).strip().lower()
    score = float(context.get("score", 0.0) or 0.0)
    selection_score = float(context.get("selection_score", score) or score)
    long_probability = float(
        learning_calibration.get("long_directional_probability", 0.0) or 0.0
    )
    long_expected_return = float(
        learning_calibration.get("long_expected_return", 0.0) or 0.0
    )
    short_probability = float(
        learning_calibration.get("short_directional_probability", 0.0) or 0.0
    )
    short_expected_return = float(
        learning_calibration.get("short_expected_return", 0.0) or 0.0
    )

    distance_from_high_20 = context.get("distance_from_high_20")
    return_10d = context.get("return_10d")
    volatility_20 = context.get("volatility_20")
    try:
        distance_from_high_20 = None if distance_from_high_20 is None else float(distance_from_high_20)
    except (TypeError, ValueError):
        distance_from_high_20 = None
    try:
        return_10d = None if return_10d is None else float(return_10d)
    except (TypeError, ValueError):
        return_10d = None
    try:
        volatility_20 = None if volatility_20 is None else float(volatility_20)
    except (TypeError, ValueError):
        volatility_20 = None

    high_quality_external_long = (
        selection_score >= 0.22
        and score >= 0.20
        and preferred_direction != "short"
        and long_expected_return >= 0.006
        and short_expected_return <= max(long_expected_return + 0.01, 0.015)
        and short_probability <= long_probability + 0.10
        and (distance_from_high_20 is None or distance_from_high_20 <= -0.02)
        and (return_10d is None or return_10d <= 0.06)
        and (volatility_20 is None or volatility_20 <= 0.035)
    )
    overextended_external_long_not_confirmed = (
        selection_score >= 0.28
        and preferred_direction != "short"
        and long_probability < 0.12
        and short_expected_return >= long_expected_return + 0.01
        and (distance_from_high_20 is None or distance_from_high_20 > -0.005)
        and (return_10d is None or return_10d >= 0.12)
    )

    if overextended_external_long_not_confirmed and rating == "BUY":
        rating = "HOLD"
        confidence = min(confidence, 0.5)
        execution = ["Do not chase an extended external long without clearer edge confirmation."][:4]
        notes.append("buy_downgraded_to_hold_by_adaptive_candidate_context")
    elif high_quality_external_long and rating == "HOLD":
        rating = "BUY"
        confidence = max(confidence, 0.68)
        execution = [*execution[:3], "Adaptive candidate context supports an earlier long entry."][:4]
        notes.append("hold_upgraded_to_buy_by_adaptive_candidate_context")
    elif high_quality_external_long and rating == "SELL":
        rating = "HOLD"
        confidence = min(confidence, 0.52)
        execution = ["Do not force a bearish plan against the adaptive external long context."][:4]
        notes.append("sell_downgraded_to_hold_by_adaptive_candidate_context")
    elif high_quality_external_long and rating == "BUY":
        confidence = min(max(confidence, 0.68), 1.0)
        notes.append("buy_confidence_supported_by_adaptive_candidate_context")

    return rating, confidence, execution, risk_limits, {
        "used": True,
        "selected_external": True,
        "score": round(score, 6),
        "selection_score": round(selection_score, 6),
        "preferred_direction": preferred_direction,
        "long_directional_probability": round(long_probability, 6),
        "long_expected_return": round(long_expected_return, 6),
        "short_directional_probability": round(short_probability, 6),
        "short_expected_return": round(short_expected_return, 6),
        "notes": notes,
    }


def _apply_learning_context_to_trader_plan(
    *,
    rating: str,
    confidence: float,
    thesis: str,
    execution: list[str],
    risk_limits: list[str],
    learning_context: dict | None,
) -> tuple[str, float, list[str], list[str], dict]:
    context = _normalize_learning_context(learning_context)
    notes: list[str] = []
    if not context:
        return rating, confidence, execution, risk_limits, {
            "used": False,
            "preferred_direction": None,
            "summary": None,
            "notes": notes,
        }

    preferred = str(context.get("preferred_direction", "flat"))
    long_case = dict(context.get("long_case", {}) or {})
    short_case = dict(context.get("short_case", {}) or {})
    summary = str(context.get("summary", "") or "").strip()
    if summary:
        risk_limits = [*risk_limits, f"learning_context: {summary}"][:4]

    long_probability = float(long_case.get("directional_success_probability", 0.0) or 0.0)
    short_probability = float(short_case.get("directional_success_probability", 0.0) or 0.0)

    if rating == "BUY":
        if preferred == "short" and short_probability >= long_probability + 0.12:
            rating = "HOLD"
            confidence = min(confidence, 0.5)
            execution = ["Wait for trend confirmation before opening risk."][:4]
            notes.append("buy_downgraded_to_hold_by_learning_context")
        elif preferred == "long":
            confidence = min(confidence + 0.05, 1.0)
            notes.append("buy_confidence_boosted_by_learning_context")
    elif rating == "SELL":
        if preferred == "long" and long_probability >= short_probability + 0.12:
            rating = "HOLD"
            confidence = min(confidence, 0.5)
            execution = ["Hold cash and wait for bearish confirmation."][:4]
            notes.append("sell_downgraded_to_hold_by_learning_context")
        elif preferred == "short":
            confidence = min(confidence + 0.05, 1.0)
            notes.append("sell_confidence_boosted_by_learning_context")

    return rating, confidence, execution, risk_limits, {
        "used": True,
        "preferred_direction": preferred,
        "summary": summary,
        "notes": notes,
    }


def _build_fast_trader_output(
    company_name: str,
    investment_plan: str,
    learning_context: dict | None = None,
    adaptive_candidate_context: dict | None = None,
):
    try:
        plan_payload = json.loads(investment_plan)
    except Exception:
        return None
    if not isinstance(plan_payload, dict):
        return None

    rating = str(plan_payload.get("rating", "")).upper()
    if rating not in {"BUY", "HOLD", "SELL"}:
        return None

    confidence = float(plan_payload.get("confidence", 0.6))
    thesis = str(plan_payload.get("thesis", "")).strip() or f"{rating} derived from investment plan."
    execution = plan_payload.get("execution")
    if not isinstance(execution, list):
        execution = []
    risk_limits = plan_payload.get("risk_limits") or plan_payload.get("risk_flags")
    if not isinstance(risk_limits, list):
        risk_limits = []
    execution = [str(item)[:160] for item in execution[:4]]
    risk_limits = [str(item)[:160] for item in risk_limits[:4]]

    rating, confidence, execution, risk_limits, learning_meta = _apply_learning_context_to_trader_plan(
        rating=rating,
        confidence=max(0.0, min(confidence, 1.0)),
        thesis=thesis,
        execution=execution,
        risk_limits=risk_limits,
        learning_context=learning_context,
    )
    rating, confidence, execution, risk_limits, adaptive_meta = _apply_adaptive_candidate_context_to_trader_plan(
        rating=rating,
        confidence=confidence,
        thesis=thesis,
        execution=execution,
        risk_limits=risk_limits,
        adaptive_candidate_context=adaptive_candidate_context,
    )

    trader_plan = {
        "rating": rating,
        "confidence": max(0.0, min(confidence, 1.0)),
        "thesis": thesis,
        "execution": execution,
        "risk_limits": risk_limits,
    }

    signal_payload = {
        "ticker": company_name,
        "rating": rating,
        "confidence": trader_plan["confidence"],
        "entry_timing": "no_action" if rating == "HOLD" else "next_open",
        "target_weight_hint": 0.06 if rating == "BUY" else (0.0 if rating == "SELL" else None),
        "holding_horizon_days": 90 if rating != "HOLD" else 30,
        "stop_loss_pct": None,
        "take_profit_pct": None,
        "thesis": thesis,
        "metadata": {
            "source": "trader",
            "mode": "deterministic_from_investment_plan",
            "learning_context": learning_meta,
            "adaptive_candidate_context": adaptive_meta,
        },
    }
    return compact_json_dumps(trader_plan), signal_payload


def create_trader(llm, memory):
    def trader_node(state, name):
        company_name = state["company_of_interest"]
        instrument_context = build_instrument_context(company_name)
        investment_plan = state["investment_plan"]
        analysis_packet = get_analysis_packet(state)
        learning_context = state.get("learning_context") or {}
        adaptive_candidate_context = state.get("adaptive_candidate_context") or {}

        fast_output = _build_fast_trader_output(
            company_name,
            investment_plan,
            learning_context,
            adaptive_candidate_context,
        )
        if fast_output is not None:
            narrative, signal_payload = fast_output
            return {
                "messages": [AIMessage(content=narrative)],
                "trader_investment_plan": narrative,
                "trader_signal": signal_payload,
                "sender": name,
            }

        curr_situation = analysis_packet
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        if past_memories:
            for i, rec in enumerate(past_memories, 1):
                past_memory_str += rec["recommendation"] + "\n\n"
        else:
            past_memory_str = "No past memories found."

        context = {
            "role": "user",
            "content": f"Use this compact analyst packet and research-manager plan to produce the trader decision for {company_name}. {instrument_context}\n\nAnalyst packet: {analysis_packet}\n\nProposed Investment Plan: {investment_plan}",
        }

        messages = [
            {
                "role": "system",
                "content": f"""You are the trader. Inputs are machine-readable summaries from the prior stage. Produce only compact JSON plus the required structured signal JSON. No prose, markdown, or report text.

Compact plan JSON:
{build_compact_json_instruction(schema='''{
  "rating":"BUY|HOLD|SELL",
  "confidence":0.0,
  "thesis":"short thesis",
  "execution":["short action"],
  "risk_limits":["short limit"]
}''')}

Past lessons: {past_memory_str}

Learning context: {json.dumps(learning_context, sort_keys=True)}
Adaptive candidate context: {json.dumps(adaptive_candidate_context, sort_keys=True)}

{build_signal_json_instruction(source="trader", rating_options=["BUY", "HOLD", "SELL"])}""",
            },
            context,
        ]

        result = llm.invoke(messages)
        narrative = result.content.strip()
        signal_payload = {}
        try:
            narrative, signal_payload = extract_structured_signal(result.content)
        except SignalValidationError:
            pass
        if signal_payload:
            metadata = dict(signal_payload.get("metadata", {}))
            metadata["learning_context"] = {
                "used": bool(learning_context.get("available")),
                "preferred_direction": learning_context.get("preferred_direction"),
                "summary": learning_context.get("summary"),
            }
            metadata["adaptive_candidate_context"] = dict(adaptive_candidate_context or {})
            signal_payload["metadata"] = metadata
        try:
            _, plan_payload = extract_compact_json(narrative)
            narrative = compact_json_dumps(plan_payload)
        except Exception:
            narrative = narrative.strip()

        return {
            "messages": [result],
            "trader_investment_plan": narrative,
            "trader_signal": signal_payload,
            "sender": name,
        }

    return functools.partial(trader_node, name="Trader")
