import json
import math

from langchain_core.messages import AIMessage

from tradingagents.agents.utils.agent_utils import build_instrument_context
from tradingagents.agents.utils.compact_json import (
    build_compact_json_instruction,
    compact_json_dumps,
    extract_compact_json,
)
from tradingagents.agents.utils.state_packets import get_analysis_packet
from tradingagents.signals import build_signal_json_instruction, extract_structured_signal, SignalValidationError


def _parse_json_like_text(value: str):
    text = (value or "").strip()
    if not text:
        return None
    if ": " in text and text.endswith("}"):
        prefix, maybe_json = text.split(": ", 1)
        if maybe_json.startswith("{"):
            text = maybe_json
    try:
        parsed = json.loads(text)
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def _score_rating(rating: str) -> int | None:
    mapping = {"BUY": 2, "OVERWEIGHT": 1, "HOLD": 0, "UNDERWEIGHT": -1, "SELL": -2}
    return mapping.get(str(rating).upper())


def _rating_from_score(score: float) -> str:
    if score >= 1.5:
        return "BUY"
    if score >= 0.5:
        return "OVERWEIGHT"
    if score > -0.5:
        return "HOLD"
    if score > -1.5:
        return "UNDERWEIGHT"
    return "SELL"


def _effective_trader_plan_text(state: dict) -> str:
    trader_plan = str(state.get("trader_investment_plan", "") or "").strip()
    if trader_plan:
        return trader_plan
    return str(state.get("investment_plan", "") or "").strip()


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


def _optional_float(value) -> float | None:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _build_native_long_quality_metadata(
    *,
    final_rating: str,
    confidence: float,
    learning_context: dict | None,
) -> dict:
    rating = str(final_rating or "").upper()
    if rating not in {"BUY", "OVERWEIGHT"}:
        return {
            "used": False,
            "tier": None,
            "score": None,
        }

    context = _normalize_learning_context(learning_context)
    if not context:
        return {
            "used": False,
            "tier": None,
            "score": None,
        }

    preferred_direction = str(context.get("preferred_direction", "") or "").strip().lower()
    long_case = dict(context.get("long_case", {}) or {})
    short_case = dict(context.get("short_case", {}) or {})
    long_horizons = dict(long_case.get("horizon_predictions", {}) or {})
    short_horizons = dict(short_case.get("horizon_predictions", {}) or {})

    long_er = _optional_float(long_case.get("expected_return")) or 0.0
    short_er = _optional_float(short_case.get("expected_return")) or 0.0
    long_h5 = _optional_float((long_horizons.get("5") or {}).get("expected_return")) or 0.0
    long_h10 = _optional_float((long_horizons.get("10") or {}).get("expected_return")) or 0.0
    short_h5 = _optional_float((short_horizons.get("5") or {}).get("expected_return")) or 0.0
    short_h10 = _optional_float((short_horizons.get("10") or {}).get("expected_return")) or 0.0
    long_p = _optional_float(long_case.get("directional_success_probability")) or 0.0
    short_p = _optional_float(short_case.get("directional_success_probability")) or 0.0

    score = (
        max(long_er, 0.0) * 6.0
        + max(long_h5, 0.0) * 4.0
        + max(long_h10, 0.0) * 3.0
        + max(float(confidence) - 0.5, 0.0) * 0.8
        - max(short_er, 0.0) * 4.0
        - max(short_h5, 0.0) * 2.5
        - max(short_h10, 0.0) * 2.0
    )
    if preferred_direction == "short":
        score -= 0.05

    tier = "neutral"
    if score >= 0.08 and preferred_direction != "short":
        tier = "strong"
    elif score < 0.0:
        tier = "fragile"

    return {
        "used": True,
        "tier": tier,
        "score": round(score, 6),
        "preferred_direction": preferred_direction,
        "long_directional_probability": round(long_p, 6),
        "short_directional_probability": round(short_p, 6),
        "long_expected_return": round(long_er, 6),
        "short_expected_return": round(short_er, 6),
        "long_h5_expected_return": round(long_h5, 6),
        "long_h10_expected_return": round(long_h10, 6),
        "short_h5_expected_return": round(short_h5, 6),
        "short_h10_expected_return": round(short_h10, 6),
        "summary": str(context.get("summary", "") or "").strip(),
    }


def _signal_trade_fields(final_rating: str, *, adaptive_meta: dict | None = None) -> dict:
    capped_external_long = "external_candidate_capped_by_overextension" in set(
        (adaptive_meta or {}).get("notes", []) or []
    )
    probe_long = "flat_context_long_probe_upgraded_to_overweight" in set(
        ((adaptive_meta or {}).get("learning_notes", []) or [])
    )
    return {
        "entry_timing": "no_action" if final_rating == "HOLD" else "next_open",
        "target_weight_hint": (
            0.02
            if probe_long and final_rating in {"BUY", "OVERWEIGHT"}
            else (
                0.025
                if capped_external_long and final_rating in {"BUY", "OVERWEIGHT"}
                else (
                    0.08
                    if final_rating == "BUY"
                    else (
                        0.04
                        if final_rating == "OVERWEIGHT"
                        else 0.0 if final_rating in {"SELL", "UNDERWEIGHT"} else None
                    )
                )
            )
        ),
        "holding_horizon_days": 180 if final_rating in {"BUY", "OVERWEIGHT", "HOLD"} else 60,
        "stop_loss_pct": 0.04 if final_rating in {"BUY", "OVERWEIGHT"} else None,
        "take_profit_pct": None,
    }


def _quantize_confidence_down(confidence: float, *, step: float = 0.05) -> float:
    if confidence >= 1.0:
        return 1.0
    bucket = math.floor((max(0.0, confidence) + 1e-9) / step)
    return round(bucket * step, 6)


def _canonicalize_portfolio_decision(
    *,
    final_rating: str,
    confidence: float,
    execution: list[str],
    risk_flags: list[str],
) -> tuple[str, float, list[str], list[str], dict]:
    notes: list[str] = []
    raw_rating = str(final_rating or "HOLD").upper()
    try:
        raw_confidence = max(0.0, min(float(confidence), 1.0))
    except (TypeError, ValueError):
        raw_confidence = 0.6

    confidence = raw_confidence
    if raw_rating in {"HOLD", "UNDERWEIGHT", "SELL"}:
        confidence = _quantize_confidence_down(raw_confidence)
    if abs(confidence - raw_confidence) >= 1e-9:
        notes.append(f"confidence_quantized_down_to_{confidence:.2f}")

    if raw_rating == "UNDERWEIGHT" and confidence < 0.60:
        final_rating = "HOLD"
        confidence = 0.5
        execution = ["Wait for clearer confirmation before taking risk."][:5]
        notes.append("underweight_downgraded_to_hold_below_bearish_action_floor")
    else:
        final_rating = raw_rating
        if final_rating == "HOLD":
            confidence = 0.5
            notes.append("hold_confidence_canonicalized_to_neutral")

    return final_rating, confidence, execution, risk_flags, {
        "used": bool(notes),
        "raw_rating": raw_rating,
        "raw_confidence": round(raw_confidence, 6),
        "quantized_confidence": round(confidence, 6),
        "notes": notes,
    }


def _apply_adaptive_candidate_context_to_portfolio_decision(
    *,
    final_rating: str,
    confidence: float,
    execution: list[str],
    risk_flags: list[str],
    adaptive_candidate_context: dict | None,
) -> tuple[str, float, list[str], list[str], dict]:
    context = _normalize_adaptive_candidate_context(adaptive_candidate_context)
    notes: list[str] = []
    if not context:
        return final_rating, confidence, execution, risk_flags, {
            "used": False,
            "selected_external": False,
            "notes": notes,
        }

    learning_calibration = dict(context.get("learning_calibration", {}) or {})
    preferred_direction = str(
        learning_calibration.get("preferred_direction", "flat") or "flat"
    ).strip().lower()
    adaptive_score = float(context.get("score", 0.0) or 0.0)
    selection_score = float(context.get("selection_score", adaptive_score) or adaptive_score)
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
    preferred_recovery = bool(context.get("preferred_recovery"))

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
        and adaptive_score >= 0.20
        and preferred_direction != "short"
        and long_expected_return >= 0.006
        and short_expected_return <= max(long_expected_return + 0.01, 0.015)
        and short_probability <= long_probability + 0.10
        and (distance_from_high_20 is None or distance_from_high_20 <= -0.02)
        and (return_10d is None or return_10d <= 0.06)
        and (volatility_20 is None or volatility_20 <= 0.035)
    )
    severe_overextended_external_long_not_confirmed = (
        selection_score >= 0.28
        and preferred_direction != "short"
        and long_probability < 0.12
        and short_expected_return >= long_expected_return + 0.01
        and (distance_from_high_20 is None or distance_from_high_20 > -0.005)
        and (return_10d is None or return_10d >= 0.12)
    )
    caution_overextended_external_long = (
        selection_score >= 0.24
        and preferred_direction != "short"
        and long_probability < 0.18
        and short_expected_return >= long_expected_return
        and (distance_from_high_20 is None or distance_from_high_20 > -0.015)
        and (return_10d is None or return_10d >= 0.10)
    )
    preferred_recovery_external_long = (
        preferred_recovery
        and selection_score >= 0.07
        and preferred_direction != "short"
        and long_probability >= 0.15
        and long_expected_return >= 0.008
        and short_probability <= long_probability + 0.05
        and short_expected_return <= long_expected_return + 0.01
        and (distance_from_high_20 is None or distance_from_high_20 <= -0.08)
        and (return_10d is None or return_10d <= 0.0)
        and (volatility_20 is None or volatility_20 <= 0.032)
    )

    if severe_overextended_external_long_not_confirmed and final_rating in {"BUY", "OVERWEIGHT"}:
        final_rating = "HOLD"
        confidence = min(confidence, 0.52)
        execution = ["Do not chase an extended external candidate without stronger long-edge confirmation."][:5]
        notes.append("buyish_downgraded_to_hold_by_adaptive_candidate_context")
    elif caution_overextended_external_long and final_rating == "BUY":
        final_rating = "OVERWEIGHT"
        confidence = min(confidence, 0.67)
        execution = [*execution[:4], "Cap size on an extended external long until pullback or stronger edge confirmation."][:5]
        notes.append("external_candidate_capped_by_overextension")
    elif caution_overextended_external_long and final_rating == "OVERWEIGHT":
        confidence = min(confidence, 0.67)
        execution = [*execution[:4], "Cap size on an extended external long until pullback or stronger edge confirmation."][:5]
        notes.append("external_candidate_capped_by_overextension")
    elif preferred_recovery_external_long and final_rating in {"HOLD", "UNDERWEIGHT"}:
        final_rating = "OVERWEIGHT"
        confidence = max(confidence, 0.61)
        execution = [*execution[:4], "Preferred recovery candidate supports a measured re-entry after pullback."][:5]
        notes.append("preferred_recovery_candidate_upgraded_to_overweight")
    elif (
        high_quality_external_long
        and final_rating in {"HOLD", "UNDERWEIGHT"}
    ):
        final_rating = "OVERWEIGHT"
        confidence = max(confidence, 0.68)
        execution = [*execution[:4], "Adaptive candidate context supports a measured external long allocation."][:5]
        notes.append("external_candidate_upgraded_to_overweight")

    return final_rating, confidence, execution, risk_flags, {
        "used": True,
        "selected_external": True,
        "score": round(adaptive_score, 6),
        "selection_score": round(selection_score, 6),
        "preferred_direction": preferred_direction,
        "long_directional_probability": round(long_probability, 6),
        "long_expected_return": round(long_expected_return, 6),
        "short_directional_probability": round(short_probability, 6),
        "short_expected_return": round(short_expected_return, 6),
        "preferred_recovery": preferred_recovery,
        "notes": notes,
    }


def _apply_learning_context_to_portfolio_decision(
    *,
    final_rating: str,
    confidence: float,
    execution: list[str],
    risk_flags: list[str],
    learning_context: dict | None,
) -> tuple[str, float, list[str], list[str], dict]:
    context = _normalize_learning_context(learning_context)
    notes: list[str] = []
    if not context:
        return final_rating, confidence, execution, risk_flags, {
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
        risk_flags = [*risk_flags, f"learning_context: {summary}"][:6]

    long_probability = float(long_case.get("directional_success_probability", 0.0) or 0.0)
    short_probability = float(short_case.get("directional_success_probability", 0.0) or 0.0)
    long_expected_return = float(long_case.get("expected_return", 0.0) or 0.0)
    short_expected_return = float(short_case.get("expected_return", 0.0) or 0.0)
    buyish = {"BUY", "OVERWEIGHT"}
    sellish = {"SELL", "UNDERWEIGHT"}

    if final_rating in buyish:
        if preferred == "short" and short_probability >= long_probability + 0.12:
            final_rating = "HOLD"
            confidence = min(confidence, 0.52)
            execution = ["Wait for stronger bullish confirmation before allocating risk."][:5]
            notes.append("buyish_downgraded_to_hold_by_learning_context")
        elif preferred == "long":
            confidence = min(confidence + 0.04, 1.0)
            notes.append("buyish_confidence_boosted_by_learning_context")
    elif final_rating in sellish:
        if preferred == "long" and long_probability >= short_probability + 0.12:
            final_rating = "HOLD"
            confidence = min(confidence, 0.52)
            execution = ["Do not force a bearish allocation against the learned trend prior."][:5]
            notes.append("sellish_downgraded_to_hold_by_learning_context")
        elif preferred == "short":
            confidence = min(confidence + 0.04, 1.0)
            notes.append("sellish_confidence_boosted_by_learning_context")
    elif final_rating == "HOLD":
        if (
            preferred == "long"
            and long_probability >= max(0.62, short_probability + 0.15)
            and long_expected_return >= 0.01
        ):
            final_rating = "OVERWEIGHT"
            confidence = max(confidence, min(long_probability, 0.82))
            execution = [*execution[:4], "Learning context supports a measured long allocation."][:5]
            notes.append("hold_upgraded_to_overweight_by_learning_context")
        elif (
            preferred == "short"
            and short_probability >= max(0.62, long_probability + 0.15)
            and short_expected_return >= 0.01
        ):
            final_rating = "UNDERWEIGHT"
            confidence = max(confidence, min(short_probability, 0.82))
            execution = [*execution[:4], "Learning context supports a defensive underweight stance."][:5]
            notes.append("hold_downgraded_to_underweight_by_learning_context")

    return final_rating, confidence, execution, risk_flags, {
        "used": True,
        "preferred_direction": preferred,
        "summary": summary,
        "notes": notes,
    }


def _apply_flat_context_probe_to_portfolio_decision(
    *,
    final_rating: str,
    confidence: float,
    execution: list[str],
    risk_flags: list[str],
    learning_context: dict | None,
) -> tuple[str, float, list[str], list[str], dict]:
    context = _normalize_learning_context(learning_context)
    notes: list[str] = []
    if not context or final_rating != "HOLD":
        return final_rating, confidence, execution, risk_flags, {
            "used": False,
            "notes": notes,
        }

    preferred = str(context.get("preferred_direction", "flat") or "flat").strip().lower()
    if preferred != "flat":
        return final_rating, confidence, execution, risk_flags, {
            "used": False,
            "notes": notes,
        }

    long_case = dict(context.get("long_case", {}) or {})
    short_case = dict(context.get("short_case", {}) or {})
    long_probability = float(long_case.get("directional_success_probability", 0.0) or 0.0)
    short_probability = float(short_case.get("directional_success_probability", 0.0) or 0.0)
    long_expected_return = float(long_case.get("expected_return", 0.0) or 0.0)
    short_expected_return = float(short_case.get("expected_return", 0.0) or 0.0)
    long_horizon_predictions = dict(long_case.get("horizon_predictions", {}) or {})
    short_horizon_predictions = dict(short_case.get("horizon_predictions", {}) or {})
    max_long_horizon_return = max(
        [long_expected_return, *[float((payload or {}).get("expected_return", 0.0) or 0.0) for payload in long_horizon_predictions.values()]],
        default=long_expected_return,
    )
    max_short_horizon_return = max(
        [short_expected_return, *[float((payload or {}).get("expected_return", 0.0) or 0.0) for payload in short_horizon_predictions.values()]],
        default=short_expected_return,
    )

    flat_probe_supported = (
        confidence >= 0.64
        and long_probability >= max(0.25, short_probability - 0.05)
        and max_long_horizon_return >= 0.02
        and max_short_horizon_return <= max_long_horizon_return + 0.005
    )
    if not flat_probe_supported:
        return final_rating, confidence, execution, risk_flags, {
            "used": False,
            "notes": notes,
        }

    final_rating = "OVERWEIGHT"
    confidence = max(confidence, 0.56)
    execution = [
        *execution[:4],
        "Use probe size only while learning prior is flat and the short edge remains absent.",
    ][:5]
    notes.append("flat_context_long_probe_upgraded_to_overweight")
    quality_tier = (
        "strong"
        if (
            long_expected_return >= 0.015
            and max_long_horizon_return >= 0.05
            and short_probability <= 0.22
        )
        else "standard"
    )
    if quality_tier == "strong":
        notes.append("flat_context_long_probe_quality_strong")
    return final_rating, confidence, execution, risk_flags, {
        "used": True,
        "quality_tier": quality_tier,
        "preferred_direction": preferred,
        "long_directional_probability": round(long_probability, 6),
        "short_directional_probability": round(short_probability, 6),
        "long_expected_return": round(long_expected_return, 6),
        "short_expected_return": round(short_expected_return, 6),
        "max_long_horizon_return": round(max_long_horizon_return, 6),
        "max_short_horizon_return": round(max_short_horizon_return, 6),
        "notes": notes,
    }


def _trader_only_portfolio_manager_output(company_name: str, state: dict):
    trader_plan = _parse_json_like_text(_effective_trader_plan_text(state))
    if not trader_plan:
        return None

    rating = str(trader_plan.get("rating", "")).upper()
    if rating not in {"BUY", "HOLD", "SELL"}:
        return None

    confidence = max(0.0, min(float(trader_plan.get("confidence", 0.6) or 0.6), 1.0))
    thesis = str(trader_plan.get("thesis", "")).strip()
    execution = [str(item)[:160] for item in (trader_plan.get("execution", []) or []) if str(item).strip()][:5]
    risk_flags = [str(item)[:160] for item in (trader_plan.get("risk_limits", []) or trader_plan.get("risk_flags", []) or []) if str(item).strip()][:6]
    learning_context = state.get("learning_context") or {}
    adaptive_candidate_context = state.get("adaptive_candidate_context") or {}

    final_rating = rating
    if rating == "BUY":
        final_rating = "OVERWEIGHT" if confidence < 0.8 else "BUY"
    elif rating == "SELL":
        final_rating = "UNDERWEIGHT" if confidence < 0.8 else "SELL"

    final_rating, confidence, execution, risk_flags, learning_meta = _apply_learning_context_to_portfolio_decision(
        final_rating=final_rating,
        confidence=confidence,
        execution=execution,
        risk_flags=risk_flags,
        learning_context=learning_context,
    )
    final_rating, confidence, execution, risk_flags, adaptive_meta = _apply_adaptive_candidate_context_to_portfolio_decision(
        final_rating=final_rating,
        confidence=confidence,
        execution=execution,
        risk_flags=risk_flags,
        adaptive_candidate_context=adaptive_candidate_context,
    )
    final_rating, confidence, execution, risk_flags, flat_probe_meta = _apply_flat_context_probe_to_portfolio_decision(
        final_rating=final_rating,
        confidence=confidence,
        execution=execution,
        risk_flags=risk_flags,
        learning_context=learning_context,
    )
    final_rating, confidence, execution, risk_flags, canonical_meta = _canonicalize_portfolio_decision(
        final_rating=final_rating,
        confidence=confidence,
        execution=execution,
        risk_flags=risk_flags,
    )
    if not thesis:
        thesis = f"{final_rating} derived from trader plan."
    if not execution:
        execution = ["Wait for clearer confirmation before taking risk."] if final_rating == "HOLD" else ["Execute with measured size."]
    signal_trade_meta = dict(adaptive_meta)
    signal_trade_meta["learning_notes"] = list(flat_probe_meta.get("notes", []) or [])
    native_long_quality = _build_native_long_quality_metadata(
        final_rating=final_rating,
        confidence=confidence,
        learning_context=learning_context,
    )

    decision_payload = {
        "rating": final_rating,
        "confidence": round(confidence, 6),
        "thesis": thesis[:240],
        "execution": execution[:5],
        "risk_flags": risk_flags[:6],
    }
    signal_payload = {
        "ticker": company_name,
        "rating": final_rating,
        "confidence": round(confidence, 6),
        **_signal_trade_fields(final_rating, adaptive_meta=signal_trade_meta),
        "thesis": thesis[:240],
        "metadata": {
            "source": "portfolio_manager",
            "mode": "deterministic_from_trader_plan",
            "snapshot_meta": state.get("snapshot_meta", {}),
            "learning_context": learning_meta,
            "adaptive_candidate_context": adaptive_meta,
            "flat_context_probe": flat_probe_meta,
            "native_long_quality": native_long_quality,
            "canonicalization": canonical_meta,
        },
    }
    return compact_json_dumps(decision_payload), signal_payload


def _fast_portfolio_manager_output(company_name: str, state: dict):
    trader_plan = _parse_json_like_text(_effective_trader_plan_text(state))
    if not trader_plan:
        return None

    risk_state = state["risk_debate_state"]
    risk_payloads = [
        _parse_json_like_text(risk_state.get("current_aggressive_response", "")),
        _parse_json_like_text(risk_state.get("current_conservative_response", "")),
        _parse_json_like_text(risk_state.get("current_neutral_response", "")),
    ]
    if any(payload is None for payload in risk_payloads):
        return _trader_only_portfolio_manager_output(company_name, state)

    trader_score = _score_rating(trader_plan.get("rating"))
    risk_scores = [_score_rating(payload.get("rating_hint")) for payload in risk_payloads]
    if trader_score is None or any(score is None for score in risk_scores):
        return None

    combined_score = (trader_score * 0.5) + (sum(risk_scores) / len(risk_scores) * 0.5)
    final_rating = _rating_from_score(combined_score)
    confidence_values = [float(trader_plan.get("confidence", 0.6))]
    confidence_values.extend(float(payload.get("confidence", 0.6)) for payload in risk_payloads)
    confidence = max(0.0, min(sum(confidence_values) / len(confidence_values), 1.0))

    execution = []
    for item in trader_plan.get("execution", []):
        execution.append(str(item)[:160])
    for payload in risk_payloads:
        for item in payload.get("adjustments", []):
            execution.append(str(item)[:160])
    execution = execution[:5]

    risk_flags = []
    for payload in risk_payloads:
        for key in ("downside_case", "rebuttal", "balanced_view", "upside_case"):
            for item in payload.get(key, []):
                risk_flags.append(str(item)[:160])
    risk_flags = list(dict.fromkeys(risk_flags))[:6]
    learning_context = state.get("learning_context") or {}
    adaptive_candidate_context = state.get("adaptive_candidate_context") or {}

    thesis_parts = [str(trader_plan.get("thesis", "")).strip()]
    for payload in risk_payloads:
        position = str(payload.get("position", "")).strip()
        if position:
            thesis_parts.append(position)
    thesis = " ".join(part for part in thesis_parts if part)[:240]
    if not thesis:
        thesis = f"{final_rating} derived from trader plan and risk debate."

    final_rating, confidence, execution, risk_flags, learning_meta = _apply_learning_context_to_portfolio_decision(
        final_rating=final_rating,
        confidence=confidence,
        execution=execution,
        risk_flags=risk_flags,
        learning_context=learning_context,
    )
    final_rating, confidence, execution, risk_flags, adaptive_meta = _apply_adaptive_candidate_context_to_portfolio_decision(
        final_rating=final_rating,
        confidence=confidence,
        execution=execution,
        risk_flags=risk_flags,
        adaptive_candidate_context=adaptive_candidate_context,
    )
    final_rating, confidence, execution, risk_flags, flat_probe_meta = _apply_flat_context_probe_to_portfolio_decision(
        final_rating=final_rating,
        confidence=confidence,
        execution=execution,
        risk_flags=risk_flags,
        learning_context=learning_context,
    )
    final_rating, confidence, execution, risk_flags, canonical_meta = _canonicalize_portfolio_decision(
        final_rating=final_rating,
        confidence=confidence,
        execution=execution,
        risk_flags=risk_flags,
    )
    signal_trade_meta = dict(adaptive_meta)
    signal_trade_meta["learning_notes"] = list(flat_probe_meta.get("notes", []) or [])
    native_long_quality = _build_native_long_quality_metadata(
        final_rating=final_rating,
        confidence=confidence,
        learning_context=learning_context,
    )

    decision_payload = {
        "rating": final_rating,
        "confidence": round(confidence, 6),
        "thesis": thesis,
        "execution": execution,
        "risk_flags": risk_flags,
    }
    signal_payload = {
        "ticker": company_name,
        "rating": final_rating,
        "confidence": round(confidence, 6),
        **_signal_trade_fields(final_rating, adaptive_meta=signal_trade_meta),
        "thesis": thesis,
        "metadata": {
            "source": "portfolio_manager",
            "mode": "deterministic_from_risk_debate",
            "snapshot_meta": state.get("snapshot_meta", {}),
            "learning_context": learning_meta,
            "adaptive_candidate_context": adaptive_meta,
            "flat_context_probe": flat_probe_meta,
            "native_long_quality": native_long_quality,
            "canonicalization": canonical_meta,
        },
    }
    return compact_json_dumps(decision_payload), signal_payload


def create_portfolio_manager(llm, memory):
    def portfolio_manager_node(state) -> dict:

        instrument_context = build_instrument_context(state["company_of_interest"])

        history = state["risk_debate_state"]["history"]
        risk_debate_state = state["risk_debate_state"]
        analysis_packet = get_analysis_packet(state)
        trader_plan = _effective_trader_plan_text(state)
        learning_context = state.get("learning_context") or {}
        adaptive_candidate_context = state.get("adaptive_candidate_context") or {}

        fast_output = _fast_portfolio_manager_output(
            state["company_of_interest"], state
        )
        if fast_output is not None:
            narrative, signal_payload = fast_output
            new_risk_debate_state = {
                "judge_decision": narrative,
                "history": risk_debate_state["history"],
                "aggressive_history": risk_debate_state["aggressive_history"],
                "conservative_history": risk_debate_state["conservative_history"],
                "neutral_history": risk_debate_state["neutral_history"],
                "latest_speaker": "Judge",
                "current_aggressive_response": risk_debate_state["current_aggressive_response"],
                "current_conservative_response": risk_debate_state["current_conservative_response"],
                "current_neutral_response": risk_debate_state["current_neutral_response"],
                "count": risk_debate_state["count"],
            }
            return {
                "messages": [AIMessage(content=narrative)],
                "risk_debate_state": new_risk_debate_state,
                "final_trade_decision": narrative,
                "final_trade_signal": signal_payload,
            }

        curr_situation = analysis_packet
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        for i, rec in enumerate(past_memories, 1):
            past_memory_str += rec["recommendation"] + "\n\n"

        prompt = f"""You are the portfolio manager. Inputs are machine-readable summaries only. Synthesize the risk debate and return a final decision in compact JSON plus the structured signal JSON.

{instrument_context}

trader={trader_plan}
memory={past_memory_str}
risk_history={history}
analysis={analysis_packet}
learning_context={json.dumps(learning_context, sort_keys=True)}
adaptive_candidate_context={json.dumps(adaptive_candidate_context, sort_keys=True)}

Compact decision JSON:
{build_compact_json_instruction(schema='''{
  "rating":"BUY|OVERWEIGHT|HOLD|UNDERWEIGHT|SELL",
  "confidence":0.0,
  "thesis":"short thesis",
  "execution":["short action"],
  "risk_flags":["short risk"]
}''')}

{build_signal_json_instruction(source="portfolio_manager", rating_options=["BUY", "OVERWEIGHT", "HOLD", "UNDERWEIGHT", "SELL"])}"""

        response = llm.invoke(prompt)
        narrative = response.content.strip()
        signal_payload = {}
        decision_payload = None
        try:
            narrative, signal_payload = extract_structured_signal(response.content)
        except SignalValidationError:
            pass
        try:
            _, decision_payload = extract_compact_json(narrative)
            narrative = compact_json_dumps(decision_payload)
        except Exception:
            narrative = narrative.strip()
            decision_payload = None
        if signal_payload:
            metadata = dict(signal_payload.get("metadata", {}))
            metadata["snapshot_meta"] = state.get("snapshot_meta", {})
            metadata["learning_context"] = {
                "used": bool(learning_context.get("available")),
                "preferred_direction": learning_context.get("preferred_direction"),
                "summary": learning_context.get("summary"),
            }
            metadata["adaptive_candidate_context"] = dict(adaptive_candidate_context or {})
            execution = [
                str(item)[:160]
                for item in ((decision_payload or {}).get("execution", []) or [])
                if str(item).strip()
            ][:5]
            risk_flags = [
                str(item)[:160]
                for item in ((decision_payload or {}).get("risk_flags", []) or [])
                if str(item).strip()
            ][:6]
            final_rating, confidence, execution, risk_flags, canonical_meta = _canonicalize_portfolio_decision(
                final_rating=str(signal_payload.get("rating", "HOLD") or "HOLD"),
                confidence=signal_payload.get("confidence", 0.6),
                execution=execution,
                risk_flags=risk_flags,
            )
            metadata["canonicalization"] = canonical_meta
            metadata["native_long_quality"] = _build_native_long_quality_metadata(
                final_rating=final_rating,
                confidence=confidence,
                learning_context=learning_context,
            )
            signal_payload["metadata"] = metadata
            signal_payload["rating"] = final_rating
            signal_payload["confidence"] = round(confidence, 6)
            signal_payload.update(_signal_trade_fields(final_rating))
            if decision_payload is not None:
                decision_payload["rating"] = final_rating
                decision_payload["confidence"] = round(confidence, 6)
                decision_payload["execution"] = execution
                decision_payload["risk_flags"] = risk_flags
                if not decision_payload.get("thesis"):
                    decision_payload["thesis"] = str(signal_payload.get("thesis", "") or "").strip()[:240]
                narrative = compact_json_dumps(decision_payload)

        new_risk_debate_state = {
            "judge_decision": narrative,
            "history": risk_debate_state["history"],
            "aggressive_history": risk_debate_state["aggressive_history"],
            "conservative_history": risk_debate_state["conservative_history"],
            "neutral_history": risk_debate_state["neutral_history"],
            "latest_speaker": "Judge",
            "current_aggressive_response": risk_debate_state["current_aggressive_response"],
            "current_conservative_response": risk_debate_state["current_conservative_response"],
            "current_neutral_response": risk_debate_state["current_neutral_response"],
            "count": risk_debate_state["count"],
        }

        return {
            "risk_debate_state": new_risk_debate_state,
            "final_trade_decision": narrative,
            "final_trade_signal": signal_payload,
        }

    return portfolio_manager_node
