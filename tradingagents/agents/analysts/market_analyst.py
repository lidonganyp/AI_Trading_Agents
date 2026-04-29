import json

from langchain_core.messages import AIMessage
from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.utils import is_current_or_future_market_date
from tradingagents.agents.utils.agent_utils import (
    build_instrument_context,
    get_market_snapshot,
)
from tradingagents.agents.utils.compact_json import (
    build_compact_json_instruction,
    compact_json_dumps,
    extract_compact_json,
)


def _should_use_fast_market_analysis(trade_date: str) -> bool:
    return (
        bool(get_config().get("enable_current_date_fast_analysts", True))
        and is_current_or_future_market_date(trade_date)
    )


def _float(value):
    try:
        return None if value is None else float(value)
    except Exception:
        return None


def _build_fast_market_report(snapshot_payload: dict) -> str | None:
    if not isinstance(snapshot_payload, dict) or snapshot_payload.get("status") != "ok":
        return None

    latest = snapshot_payload.get("latest_bar", {}) or {}
    indicators = snapshot_payload.get("derived_indicators", {}) or {}
    window_stats = snapshot_payload.get("window_stats", {}) or {}
    close = _float(latest.get("close"))
    ema10 = _float(indicators.get("close_10_ema"))
    sma50 = _float(indicators.get("close_50_sma"))
    macd = _float(indicators.get("macd"))
    rsi = _float(indicators.get("rsi"))
    support = _float(indicators.get("boll_lb")) or _float(window_stats.get("low"))
    resistance = _float(indicators.get("boll_ub")) or _float(window_stats.get("high"))

    score = 0.0
    signals: list[str] = []
    risks: list[str] = []
    selected_indicators: list[str] = []

    if close is not None and sma50 is not None:
        selected_indicators.append("close_50_sma")
        if close > sma50:
            score += 1.0
            signals.append("Price above 50 SMA")
        else:
            score -= 1.0
            signals.append("Price below 50 SMA")
            risks.append("Trend remains below 50 SMA")

    if close is not None and ema10 is not None:
        selected_indicators.append("close_10_ema")
        if close > ema10:
            score += 0.5
            signals.append("Price reclaiming 10 EMA")
        else:
            score -= 0.5
            signals.append("Price below 10 EMA")

    if macd is not None:
        selected_indicators.append("macd")
        if macd > 0:
            score += 1.0
            signals.append("MACD positive")
        else:
            score -= 1.0
            signals.append("MACD negative")
            risks.append("Momentum remains negative")

    if rsi is not None:
        selected_indicators.append("rsi")
        if rsi >= 58:
            score += 1.0
            signals.append(f"RSI supportive ({round(rsi, 1)})")
        elif rsi <= 45:
            score -= 1.0
            signals.append(f"RSI weak ({round(rsi, 1)})")
            risks.append("RSI remains below neutral")
        else:
            signals.append(f"RSI mixed ({round(rsi, 1)})")

    if score >= 1.5:
        bias = "bullish"
        action = "buy"
    elif score <= -1.5:
        bias = "bearish"
        action = "sell"
    else:
        bias = "neutral"
        action = "hold"

    confidence = round(min(0.85, 0.45 + abs(score) * 0.08), 6)
    return compact_json_dumps(
        {
            "bias": bias,
            "confidence": confidence,
            "selected_indicators": list(dict.fromkeys(selected_indicators)),
            "key_levels": {
                "support": [] if support is None else [f"{support:.2f}"],
                "resistance": [] if resistance is None else [f"{resistance:.2f}"],
            },
            "signals": list(dict.fromkeys(signals))[:4],
            "risks": list(dict.fromkeys(risks))[:4],
            "action": action,
            "mode": "deterministic_from_snapshot",
        }
    )


def create_market_analyst(llm):

    def market_analyst_node(state):
        current_date = state["trade_date"]
        company_name = state["company_of_interest"]
        instrument_context = build_instrument_context(company_name)
        snapshot = get_market_snapshot.invoke(
            {
                "symbol": company_name,
                "curr_date": current_date,
                "look_back_days": 120,
            }
        )
        snapshot_payload = {}
        try:
            snapshot_payload = json.loads(snapshot)
        except Exception:
            snapshot_payload = {}

        if _should_use_fast_market_analysis(current_date):
            report = _build_fast_market_report(snapshot_payload)
            if report is not None:
                snapshot_meta = {}
                try:
                    snapshot_meta["market"] = snapshot_payload.get("snapshot_meta", {})
                except Exception:
                    pass
                return {
                    "messages": [AIMessage(content=report)],
                    "market_report": report,
                    "snapshot_meta": snapshot_meta,
                }

        system_message = (
            "You are the market analyst. Focus on "
            "trend, momentum, volatility, key support/resistance, and the trading implication. "
            "Use the supplied market snapshot only. Output only compact JSON for machine consumption.\n"
            + build_compact_json_instruction(
                schema="""{
  "bias":"bullish|neutral|bearish",
  "confidence":0.0,
  "selected_indicators":["indicator1","indicator2"],
  "key_levels":{"support":["level"],"resistance":["level"]},
  "signals":["short point"],
  "risks":["short risk"],
  "action":"buy|hold|sell|watch"
}"""
            )
        )

        messages = [
            (
                "system",
                f"{system_message}\nFor your reference, the current date is {current_date}. {instrument_context}",
            ),
            (
                "human",
                f"Analyze this market snapshot for {company_name} and return compact JSON only:\n{snapshot}",
            ),
        ]
        result = llm.invoke(messages)

        report = ""

        try:
            _, payload = extract_compact_json(result.content)
            report = compact_json_dumps(payload)
        except Exception:
            report = result.content.strip()
        snapshot_meta = {}
        try:
            snapshot_meta["market"] = snapshot_payload.get("snapshot_meta", {})
        except Exception:
            pass

        return {
            "messages": [AIMessage(content=report)],
            "market_report": report,
            "snapshot_meta": snapshot_meta,
        }

    return market_analyst_node
