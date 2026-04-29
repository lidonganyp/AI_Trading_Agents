import json

from tradingagents.agents.utils.agent_utils import build_instrument_context
from tradingagents.agents.utils.compact_json import (
    build_compact_json_instruction,
    compact_json_dumps,
    extract_compact_json,
)
from tradingagents.agents.utils.state_packets import get_analysis_packet
from tradingagents.dataflows.utils import is_current_or_future_market_date


_SECTION_WEIGHTS = {
    "fundamentals": 1.35,
    "market": 1.0,
    "news": 0.85,
    "sentiment": 0.65,
}
_ACTION_SCORES = {
    "buy": 2.0,
    "overweight": 1.0,
    "watch": 0.5,
    "hold": 0.0,
    "underweight": -1.0,
    "sell": -2.0,
}
_BIAS_SCORES = {
    "bullish": 1.0,
    "neutral": 0.0,
    "bearish": -1.0,
}


def _extract_latest_json_payload(value: str):
    for raw_line in reversed((value or "").splitlines()):
        text = raw_line.strip()
        if not text:
            continue
        if ": " in text and text.endswith("}"):
            _prefix, maybe_json = text.split(": ", 1)
            if maybe_json.startswith("{"):
                text = maybe_json
        try:
            payload = json.loads(text)
        except Exception:
            continue
        if isinstance(payload, dict):
            return payload
    return None


def _score_rating(rating: str) -> int | None:
    mapping = {"BUY": 1, "HOLD": 0, "SELL": -1}
    return mapping.get(str(rating).upper())


def _rating_from_score(score: float) -> str:
    if score >= 0.5:
        return "BUY"
    if score <= -0.5:
        return "SELL"
    return "HOLD"


def _extract_packet_payload(state: dict) -> dict | None:
    analysis_packet = get_analysis_packet(state)
    try:
        payload = json.loads(analysis_packet)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _coerce_confidence(payload: dict) -> float:
    try:
        return max(0.0, min(float(payload.get("confidence", 0.6) or 0.6), 1.0))
    except Exception:
        return 0.6


def _section_score(payload: dict) -> float:
    action = str(payload.get("action", payload.get("rating", ""))).strip().lower()
    bias = str(payload.get("bias", "")).strip().lower()
    action_score = _ACTION_SCORES.get(action, 0.0)
    bias_score = _BIAS_SCORES.get(bias, 0.0)
    return (action_score * 0.7) + (bias_score * 0.3)


def _payload_points(payload: dict, *, bearish: bool) -> list[str]:
    keys = ["weaknesses", "risks"] if bearish else ["strengths", "signals", "company_drivers", "macro_drivers"]
    points: list[str] = []
    for key in keys:
        value = payload.get(key, [])
        if isinstance(value, list):
            for item in value:
                text = str(item).strip()
                if text:
                    points.append(text[:160])
    if not points:
        metrics = payload.get("key_metrics", [])
        if isinstance(metrics, list):
            for item in metrics[:2]:
                text = str(item).strip()
                if text:
                    points.append(text[:160])
    return points


def _apply_learning_context_to_research_plan(
    *,
    rating: str,
    confidence: float,
    rationale: list[str],
    execution: list[str],
    risk_flags: list[str],
    learning_context: dict | None,
) -> tuple[str, float, list[str], list[str], list[str]]:
    context = dict(learning_context or {})
    if not context.get("available") or rating != "HOLD":
        return rating, confidence, rationale, execution, risk_flags

    preferred = str(context.get("preferred_direction", "flat"))
    long_case = dict(context.get("long_case", {}) or {})
    short_case = dict(context.get("short_case", {}) or {})
    long_probability = float(long_case.get("directional_success_probability", 0.0) or 0.0)
    short_probability = float(short_case.get("directional_success_probability", 0.0) or 0.0)
    long_expected_return = float(long_case.get("expected_return", 0.0) or 0.0)
    short_expected_return = float(short_case.get("expected_return", 0.0) or 0.0)

    if (
        preferred == "long"
        and long_probability >= max(0.66, short_probability + 0.18)
        and long_expected_return >= 0.012
    ):
        return (
            "BUY",
            round(max(confidence, min(long_probability, 0.84)), 6),
            [*rationale, "Learning context supports a stronger long stance."][:4],
            ["Scale in only if price confirms the bullish thesis."],
            risk_flags,
        )
    if (
        preferred == "short"
        and short_probability >= max(0.66, long_probability + 0.18)
        and short_expected_return >= 0.012
    ):
        return (
            "SELL",
            round(max(confidence, min(short_probability, 0.84)), 6),
            [*rationale, "Learning context supports a stronger bearish stance."][:4],
            ["Reduce risk or short only if weakness persists through the next session."],
            risk_flags,
        )
    return rating, confidence, rationale, execution, risk_flags


def build_hold_plan_from_analysis_packet(state: dict) -> str | None:
    packet = _extract_packet_payload(state)
    if not packet:
        return None

    learning_context = dict(state.get("learning_context") or {})
    weighted_total = 0.0
    weight_denominator = 0.0
    structured_sections = 0
    bullish_points: list[str] = []
    bearish_points: list[str] = []

    for section, payload in packet.items():
        if not isinstance(payload, dict) or not payload:
            continue
        structured_sections += 1
        confidence = _coerce_confidence(payload)
        section_weight = _SECTION_WEIGHTS.get(section, 0.75)
        score = _section_score(payload)
        weighted_total += score * confidence * section_weight
        weight_denominator += max(confidence * section_weight, 0.05)

        if score >= 0:
            bullish_points.extend(_payload_points(payload, bearish=False))
            bearish_points.extend(_payload_points(payload, bearish=True))
        else:
            bearish_points.extend(_payload_points(payload, bearish=False))
            bearish_points.extend(_payload_points(payload, bearish=True))

    if weight_denominator <= 0 or structured_sections < 2:
        return None

    normalized_score = weighted_total / weight_denominator
    if normalized_score >= 0.28:
        rating = "BUY"
    elif normalized_score <= -0.28:
        rating = "SELL"
    else:
        rating = "HOLD"

    confidence = round(max(0.55, min(0.85, 0.6 + abs(normalized_score) * 0.2)), 6)
    rationale = list(dict.fromkeys((bullish_points + bearish_points)))[:4]
    risk_flags = list(dict.fromkeys(bearish_points))[:4]
    thesis_parts = []
    if bullish_points:
        thesis_parts.append(bullish_points[0])
    if bearish_points:
        thesis_parts.append(bearish_points[0])
    thesis = " ".join(part for part in thesis_parts if part)[:240]
    if not thesis:
        thesis = "Mixed analyst signals require caution before taking directional risk."

    if rating == "BUY":
        execution = ["Scale in only if price confirms the bullish thesis."]
    elif rating == "SELL":
        execution = ["Reduce risk or short only if weakness persists through the next session."]
    else:
        execution = ["Wait for clearer confirmation before taking risk."]

    rating, confidence, rationale, execution, risk_flags = _apply_learning_context_to_research_plan(
        rating=rating,
        confidence=confidence,
        rationale=rationale,
        execution=execution,
        risk_flags=risk_flags,
        learning_context=learning_context,
    )

    return compact_json_dumps(
        {
            "rating": rating,
            "confidence": confidence,
            "thesis": thesis,
            "rationale": rationale,
            "execution": execution,
            "risk_flags": risk_flags,
        }
    )


def _fast_research_manager_output(state: dict):
    debate_state = state["investment_debate_state"]
    learning_context = dict(state.get("learning_context") or {})
    bull_payload = _extract_latest_json_payload(debate_state.get("bull_history", ""))
    bear_payload = _extract_latest_json_payload(debate_state.get("bear_history", ""))
    if not isinstance(bull_payload, dict) or not isinstance(bear_payload, dict):
        return None

    bull_score = _score_rating(bull_payload.get("decision"))
    bear_score = _score_rating(bear_payload.get("decision"))
    if bull_score is None or bear_score is None:
        return None

    bull_confidence = max(0.0, min(float(bull_payload.get("confidence", 0.6) or 0.6), 1.0))
    bear_confidence = max(0.0, min(float(bear_payload.get("confidence", 0.6) or 0.6), 1.0))
    total_weight = bull_confidence + bear_confidence
    if total_weight <= 0:
        combined_score = (bull_score + bear_score) / 2.0
    else:
        combined_score = (
            (bull_score * bull_confidence) + (bear_score * bear_confidence)
        ) / total_weight
    rating = _rating_from_score(combined_score)
    confidence = round(max(bull_confidence, bear_confidence), 6)

    bull_claim = str(bull_payload.get("claim", "")).strip()
    bear_claim = str(bear_payload.get("claim", "")).strip()
    if rating == "BUY":
        thesis = bull_claim or "Bull case outweighs bear case."
    elif rating == "SELL":
        thesis = bear_claim or "Bear case outweighs bull case."
    else:
        thesis = " ".join(part for part in [bull_claim, bear_claim] if part)[:240]
        if not thesis:
            thesis = "Bull and bear cases remain balanced."

    rationale = []
    for payload in (bull_payload, bear_payload):
        for item in payload.get("support", []):
            rationale.append(str(item)[:160])
    rationale = list(dict.fromkeys(rationale))[:4]

    execution = []
    if rating == "BUY":
        execution.extend(rationale[:2])
    elif rating == "SELL":
        execution.extend(rationale[-2:])
    else:
        execution.append("Wait for clearer confirmation before taking risk.")
    execution = [item[:160] for item in execution[:3]]

    risk_flags = []
    for payload in (bear_payload, bull_payload):
        for item in payload.get("rebuttal", []):
            risk_flags.append(str(item)[:160])
    risk_flags = list(dict.fromkeys(risk_flags))[:4]

    rating, confidence, rationale, execution, risk_flags = _apply_learning_context_to_research_plan(
        rating=rating,
        confidence=confidence,
        rationale=rationale,
        execution=execution,
        risk_flags=risk_flags,
        learning_context=learning_context,
    )

    return compact_json_dumps(
        {
            "rating": rating,
            "confidence": confidence,
            "thesis": thesis[:240],
            "rationale": rationale,
            "execution": execution,
            "risk_flags": risk_flags,
        }
    )


def create_research_manager(llm, memory):
    def research_manager_node(state) -> dict:
        instrument_context = build_instrument_context(state["company_of_interest"])
        history = state["investment_debate_state"].get("history", "")
        analysis_packet = get_analysis_packet(state)

        trade_date = str(state.get("trade_date", "") or "")
        if trade_date and is_current_or_future_market_date(trade_date):
            deterministic_plan = build_hold_plan_from_analysis_packet(state)
            if deterministic_plan is not None:
                investment_debate_state = state["investment_debate_state"]
                new_investment_debate_state = {
                    "judge_decision": deterministic_plan,
                    "history": investment_debate_state.get("history", ""),
                    "bear_history": investment_debate_state.get("bear_history", ""),
                    "bull_history": investment_debate_state.get("bull_history", ""),
                    "current_response": deterministic_plan,
                    "count": investment_debate_state["count"],
                }
                return {
                    "investment_debate_state": new_investment_debate_state,
                    "investment_plan": deterministic_plan,
                }

        investment_debate_state = state["investment_debate_state"]

        fast_output = _fast_research_manager_output(state)
        if fast_output is not None:
            new_investment_debate_state = {
                "judge_decision": fast_output,
                "history": investment_debate_state.get("history", ""),
                "bear_history": investment_debate_state.get("bear_history", ""),
                "bull_history": investment_debate_state.get("bull_history", ""),
                "current_response": fast_output,
                "count": investment_debate_state["count"],
            }
            return {
                "investment_debate_state": new_investment_debate_state,
                "investment_plan": fast_output,
            }

        curr_situation = analysis_packet
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        for i, rec in enumerate(past_memories, 1):
            past_memory_str += rec["recommendation"] + "\n\n"

        prompt = f"""You are the research manager. The analyst reports and debate history below are machine-readable JSON summaries.

Choose one final stance: BUY, HOLD, or SELL. Do not write a report. Produce only compact JSON for downstream LLM use.

Past reflections:
{past_memory_str}

{instrument_context}

Analyst packet:
analysis={analysis_packet}

Debate history:
{history}

{build_compact_json_instruction(schema='''{
  "rating":"BUY|HOLD|SELL",
  "confidence":0.0,
  "thesis":"short thesis",
  "rationale":["short point"],
  "execution":["short action"],
  "risk_flags":["short risk"]
}''')}"""
        response = llm.invoke(prompt)
        plan_text = response.content.strip()
        try:
            _, payload = extract_compact_json(response.content)
            plan_text = compact_json_dumps(payload)
        except Exception:
            pass

        new_investment_debate_state = {
            "judge_decision": plan_text,
            "history": investment_debate_state.get("history", ""),
            "bear_history": investment_debate_state.get("bear_history", ""),
            "bull_history": investment_debate_state.get("bull_history", ""),
            "current_response": plan_text,
            "count": investment_debate_state["count"],
        }

        return {
            "investment_debate_state": new_investment_debate_state,
            "investment_plan": plan_text,
        }

    return research_manager_node
