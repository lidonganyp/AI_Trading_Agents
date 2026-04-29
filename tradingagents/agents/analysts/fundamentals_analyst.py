import json

from langchain_core.messages import AIMessage
from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.utils import is_current_or_future_market_date
from tradingagents.agents.utils.agent_utils import (
    build_instrument_context,
    get_fundamentals_snapshot_bundle,
)
from tradingagents.agents.utils.compact_json import (
    build_compact_json_instruction,
    compact_json_dumps,
    extract_compact_json,
)


def _should_use_fast_fundamentals_analysis(trade_date: str) -> bool:
    return (
        bool(get_config().get("enable_current_date_fast_analysts", True))
        and is_current_or_future_market_date(trade_date)
    )


def _float(value):
    try:
        return None if value is None else float(value)
    except Exception:
        return None


def _build_fast_fundamentals_report(snapshot_payload: dict) -> str | None:
    if not isinstance(snapshot_payload, dict) or snapshot_payload.get("status") != "ok":
        return None

    overview = (snapshot_payload.get("overview") or {}).get("metrics", {}) or {}
    balance = (snapshot_payload.get("balance_sheet") or {}).get("metrics", {}) or {}
    cashflow = (snapshot_payload.get("cashflow") or {}).get("metrics", {}) or {}
    income = (snapshot_payload.get("income_statement") or {}).get("metrics", {}) or {}

    revenue = _float(overview.get("revenue") or income.get("revenue"))
    net_income = _float(overview.get("net_income") or income.get("net_income"))
    free_cash_flow = _float(overview.get("free_cash_flow") or cashflow.get("free_cash_flow"))
    operating_cash_flow = _float(overview.get("operating_cash_flow") or cashflow.get("operating_cash_flow"))
    liabilities = _float(overview.get("liabilities") or balance.get("liabilities"))
    equity = _float(overview.get("equity") or balance.get("equity"))

    strengths: list[str] = []
    weaknesses: list[str] = []
    key_metrics: list[str] = []
    score = 0.0

    if revenue is not None:
        key_metrics.append(f"Revenue:{revenue/1e9:.1f}B")
    if net_income is not None:
        key_metrics.append(f"NetIncome:{net_income/1e9:.1f}B")
    if free_cash_flow is not None:
        key_metrics.append(f"FCF:{free_cash_flow/1e9:.1f}B")

    if revenue and net_income is not None:
        profit_margin = net_income / revenue if revenue else 0.0
        key_metrics.append(f"ProfitMargin:{profit_margin:.2%}")
        if profit_margin >= 0.2:
            score += 1.0
            strengths.append("High profit margin")
        elif profit_margin <= 0.05:
            score -= 1.0
            weaknesses.append("Thin profit margin")

    if revenue and free_cash_flow is not None:
        fcf_margin = free_cash_flow / revenue if revenue else 0.0
        key_metrics.append(f"FCFMargin:{fcf_margin:.2%}")
        if fcf_margin >= 0.15:
            score += 1.0
            strengths.append("Strong free cash flow conversion")
        elif fcf_margin <= 0.03:
            score -= 0.5
            weaknesses.append("Weak free cash flow conversion")

    if equity and liabilities is not None and equity > 0:
        debt_to_equity = liabilities / equity
        key_metrics.append(f"Liabilities/Equity:{debt_to_equity:.2f}")
        if debt_to_equity <= 0.6:
            score += 1.0
            strengths.append("Conservative balance sheet")
            balance_sheet_view = "strong"
        elif debt_to_equity <= 1.2:
            balance_sheet_view = "adequate"
        else:
            score -= 1.0
            weaknesses.append("Leverage is elevated")
            balance_sheet_view = "weak"
    else:
        balance_sheet_view = "adequate"

    if operating_cash_flow is not None and operating_cash_flow > 0:
        score += 0.5
        strengths.append("Positive operating cash flow")

    if score >= 2.0:
        bias = "bullish"
        action = "buy"
    elif score <= -1.0:
        bias = "bearish"
        action = "sell"
    else:
        bias = "neutral"
        action = "hold"

    confidence = round(min(0.88, 0.48 + abs(score) * 0.08), 6)
    return compact_json_dumps(
        {
            "bias": bias,
            "confidence": confidence,
            "strengths": list(dict.fromkeys(strengths))[:4],
            "weaknesses": list(dict.fromkeys(weaknesses))[:4],
            "key_metrics": key_metrics[:6],
            "balance_sheet_view": balance_sheet_view,
            "action": action,
            "mode": "deterministic_from_snapshot",
        }
    )


def create_fundamentals_analyst(llm):
    def fundamentals_analyst_node(state):
        current_date = state["trade_date"]
        company_name = state["company_of_interest"]
        instrument_context = build_instrument_context(company_name)
        snapshot = get_fundamentals_snapshot_bundle.invoke(
            {
                "ticker": company_name,
                "curr_date": current_date,
            }
        )
        snapshot_payload = {}
        try:
            snapshot_payload = json.loads(snapshot)
        except Exception:
            snapshot_payload = {}

        if _should_use_fast_fundamentals_analysis(current_date):
            report = _build_fast_fundamentals_report(snapshot_payload)
            if report is not None:
                snapshot_meta = {}
                try:
                    snapshot_meta["fundamentals"] = snapshot_payload.get("snapshot_meta", {})
                except Exception:
                    pass
                return {
                    "messages": [AIMessage(content=report)],
                    "fundamentals_report": report,
                    "snapshot_meta": snapshot_meta,
                }

        system_message = (
            "You are the fundamentals analyst. Use the supplied fundamentals snapshot bundle "
            "to decide whether the business quality and valuation support the trade. "
            "Focus on a few material strengths, weaknesses, and capital/risk facts. Output only compact JSON.\n"
            + build_compact_json_instruction(
                schema="""{
  "bias":"bullish|neutral|bearish",
  "confidence":0.0,
  "strengths":["short point"],
  "weaknesses":["short point"],
  "key_metrics":["metric:value"],
  "balance_sheet_view":"strong|adequate|weak",
  "action":"buy|hold|sell|watch"
}"""
            ),
        )

        messages = [
            (
                "system",
                f"{system_message}\nFor your reference, the current date is {current_date}. {instrument_context}",
            ),
            (
                "human",
                f"Analyze this fundamentals snapshot bundle for {company_name} and return compact JSON only:\n{snapshot}",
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
            snapshot_meta["fundamentals"] = snapshot_payload.get("snapshot_meta", {})
        except Exception:
            pass

        return {
            "messages": [AIMessage(content=report)],
            "fundamentals_report": report,
            "snapshot_meta": snapshot_meta,
        }

    return fundamentals_analyst_node
