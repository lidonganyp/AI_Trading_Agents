from tradingagents.agents.utils.compact_json import (
    build_compact_json_instruction,
    compact_json_dumps,
    extract_compact_json,
)
from tradingagents.agents.utils.state_packets import get_analysis_packet


def create_neutral_debator(llm):
    def neutral_node(state) -> dict:
        risk_debate_state = state["risk_debate_state"]
        history = risk_debate_state.get("history", "")
        neutral_history = risk_debate_state.get("neutral_history", "")

        current_aggressive_response = risk_debate_state.get("current_aggressive_response", "")
        current_conservative_response = risk_debate_state.get("current_conservative_response", "")

        analysis_packet = get_analysis_packet(state)

        trader_decision = state["trader_investment_plan"]

        prompt = f"""You are the neutral risk analyst. Inputs are compact machine summaries. Balance upside and downside, challenge both extremes, and keep the output short. Produce only compact JSON.

trader={trader_decision}
analysis={analysis_packet}
history={history}
last_aggressive={current_aggressive_response}
last_conservative={current_conservative_response}

{build_compact_json_instruction(schema='''{
  "stance":"NEUTRAL",
  "rating_hint":"BUY|HOLD|SELL",
  "confidence":0.0,
  "position":"short position",
  "balanced_view":["short point"],
  "rebuttal":["short rebuttal"],
  "adjustments":["short adjustment"]
}''')}"""

        response = llm.invoke(prompt)
        argument_text = response.content.strip()
        try:
            _, payload = extract_compact_json(response.content)
            argument_text = compact_json_dumps(payload)
        except Exception:
            pass
        argument = f"Neutral Analyst JSON: {argument_text}"

        new_risk_debate_state = {
            "history": history + "\n" + argument,
            "aggressive_history": risk_debate_state.get("aggressive_history", ""),
            "conservative_history": risk_debate_state.get("conservative_history", ""),
            "neutral_history": neutral_history + "\n" + argument,
            "latest_speaker": "Neutral",
            "current_aggressive_response": risk_debate_state.get(
                "current_aggressive_response", ""
            ),
            "current_conservative_response": risk_debate_state.get("current_conservative_response", ""),
            "current_neutral_response": argument,
            "count": risk_debate_state["count"] + 1,
        }

        return {"risk_debate_state": new_risk_debate_state}

    return neutral_node
