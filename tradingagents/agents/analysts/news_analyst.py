import json

from langchain_core.messages import AIMessage
from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.utils import is_current_or_future_market_date
from tradingagents.agents.utils.agent_utils import (
    build_instrument_context,
    get_combined_news_snapshot,
)
from tradingagents.agents.utils.compact_json import (
    build_compact_json_instruction,
    compact_json_dumps,
    extract_compact_json,
)


_NEWS_SENTIMENT_SCORES = {
    "bullish": 2.0,
    "somewhat-bullish": 1.0,
    "neutral": 0.0,
    "somewhat-bearish": -1.0,
    "bearish": -2.0,
}


def _should_use_fast_news_analysis(trade_date: str) -> bool:
    return (
        bool(get_config().get("enable_current_date_fast_analysts", True))
        and is_current_or_future_market_date(trade_date)
    )


def _score_sentiment(label: str) -> float:
    return _NEWS_SENTIMENT_SCORES.get(str(label or "").strip().lower(), 0.0)


def _top_titles(articles: list[dict], *, positive: bool | None, limit: int) -> list[str]:
    ranked: list[tuple[float, str]] = []
    for item in articles:
        title = str(item.get("title", "")).strip()
        if not title:
            continue
        score = _score_sentiment(item.get("sentiment"))
        if positive is True and score <= 0:
            continue
        if positive is False and score >= 0:
            continue
        ranked.append((abs(score), title[:160]))

    if not ranked and positive is None:
        for item in articles:
            title = str(item.get("title", "")).strip()
            if title:
                ranked.append((1.0, title[:160]))

    ranked.sort(key=lambda item: item[0], reverse=True)
    seen = set()
    selected = []
    for _score, title in ranked:
        if title in seen:
            continue
        seen.add(title)
        selected.append(title)
        if len(selected) >= limit:
            break
    return selected


def _build_fast_news_report(snapshot_payload: dict) -> str | None:
    company_news = snapshot_payload.get("company_news", {})
    macro_news = snapshot_payload.get("macro_news", {})
    company_articles = list(company_news.get("articles", [])) if isinstance(company_news, dict) else []
    macro_articles = list(macro_news.get("articles", [])) if isinstance(macro_news, dict) else []
    if not company_articles and not macro_articles:
        return None

    company_scores = [_score_sentiment(item.get("sentiment")) for item in company_articles]
    macro_scores = [_score_sentiment(item.get("sentiment")) for item in macro_articles]
    company_avg = (sum(company_scores) / len(company_scores)) if company_scores else 0.0
    macro_avg = (sum(macro_scores) / len(macro_scores)) if macro_scores else 0.0
    combined = (company_avg * 0.65) + (macro_avg * 0.35)

    if combined >= 0.55:
        bias = "bullish"
    elif combined <= -0.55:
        bias = "bearish"
    else:
        bias = "neutral"

    if bias == "bullish" and combined >= 1.0:
        action = "buy"
    elif bias == "bearish" and combined <= -1.0:
        action = "sell"
    else:
        action = "hold"

    sample_count = len(company_articles) + len(macro_articles)
    confidence = min(0.85, round(0.42 + min(sample_count, 8) * 0.04 + abs(combined) * 0.08, 6))

    company_drivers = _top_titles(company_articles, positive=True, limit=3)
    macro_drivers = _top_titles(macro_articles, positive=True, limit=3)
    risks = _top_titles(company_articles, positive=False, limit=2) + _top_titles(macro_articles, positive=False, limit=2)
    risks = list(dict.fromkeys(risks))[:4]
    watch_items = list(
        dict.fromkeys(
            _top_titles(company_articles, positive=None, limit=3)
            + _top_titles(macro_articles, positive=None, limit=3)
        )
    )[:4]

    return compact_json_dumps(
        {
            "bias": bias,
            "confidence": confidence,
            "macro_drivers": macro_drivers,
            "company_drivers": company_drivers,
            "risks": risks,
            "watch_items": watch_items,
            "action": action,
            "mode": "deterministic_from_snapshot",
        }
    )


def create_news_analyst(llm):
    def news_analyst_node(state):
        current_date = state["trade_date"]
        company_name = state["company_of_interest"]
        instrument_context = build_instrument_context(company_name)
        snapshot = get_combined_news_snapshot.invoke(
            {
                "ticker": company_name,
                "curr_date": current_date,
                "look_back_days": 7,
                "limit": 8,
            }
        )
        snapshot_payload = {}
        try:
            snapshot_payload = json.loads(snapshot)
        except Exception:
            snapshot_payload = {}

        if _should_use_fast_news_analysis(current_date):
            report = _build_fast_news_report(snapshot_payload)
            if report is not None:
                snapshot_meta = {}
                try:
                    snapshot_meta["combined_news"] = snapshot_payload.get("snapshot_meta", {})
                except Exception:
                    pass
                return {
                    "messages": [AIMessage(content=report)],
                    "news_report": report,
                    "snapshot_meta": snapshot_meta,
                }

        system_message = (
            "You are the news analyst. Focus on the few developments that materially change risk, demand, "
            "regulation, or market regime. Output only compact JSON for machine consumption.\n"
            + build_compact_json_instruction(
                schema="""{
  "bias":"bullish|neutral|bearish",
  "confidence":0.0,
  "macro_drivers":["short point"],
  "company_drivers":["short point"],
  "risks":["short risk"],
  "watch_items":["short watch item"],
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
                f"Analyze this combined news snapshot for {company_name} and return compact JSON only:\n{snapshot}",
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
            snapshot_meta["combined_news"] = snapshot_payload.get("snapshot_meta", {})
        except Exception:
            pass

        return {
            "messages": [AIMessage(content=report)],
            "news_report": report,
            "snapshot_meta": snapshot_meta,
        }

    return news_analyst_node
