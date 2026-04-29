import json

from langchain_core.messages import AIMessage
from tradingagents.agents.utils.agent_utils import build_instrument_context, get_company_news_snapshot
from tradingagents.agents.utils.compact_json import (
    build_compact_json_instruction,
    compact_json_dumps,
    extract_compact_json,
)


def create_social_media_analyst(llm):
    def social_media_analyst_node(state):
        current_date = state["trade_date"]
        company_name = state["company_of_interest"]
        instrument_context = build_instrument_context(company_name)
        snapshot = get_company_news_snapshot.invoke(
            {
                "ticker": company_name,
                "curr_date": current_date,
                "look_back_days": 7,
                "limit": 8,
            }
        )

        system_message = (
            "You are the sentiment analyst. Use the supplied company-news snapshot to capture company-specific chatter, "
            "social reaction, and sentiment-shifting headlines. Focus on directional sentiment, "
            "crowding risk, and notable perception changes. Output only compact JSON.\n"
            + build_compact_json_instruction(
                schema="""{
  "bias":"bullish|neutral|bearish",
  "confidence":0.0,
  "sentiment_regime":"positive|mixed|negative",
  "positive_drivers":["short point"],
  "negative_drivers":["short point"],
  "crowding_risks":["short risk"],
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
                f"Analyze this company-news snapshot for {company_name} and return compact JSON only:\n{snapshot}",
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
            snapshot_meta["company_news"] = json.loads(snapshot).get("snapshot_meta", {})
        except Exception:
            pass

        return {
            "messages": [AIMessage(content=report)],
            "sentiment_report": report,
            "snapshot_meta": snapshot_meta,
        }

    return social_media_analyst_node
