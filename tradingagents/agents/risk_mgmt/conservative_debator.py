from tradingagents.agents.utils.compact_json import (
    build_compact_json_instruction,
    compact_json_dumps,
    extract_compact_json,
)
from tradingagents.agents.utils.state_packets import get_analysis_packet


def create_conservative_debator(llm):
    def conservative_node(state) -> dict:
        risk_debate_state = state["risk_debate_state"]
        history = risk_debate_state.get("history", "")
        conservative_history = risk_debate_state.get("conservative_history", "")

        current_aggressive_response = risk_debate_state.get("current_aggressive_response", "")
        current_neutral_response = risk_debate_state.get("current_neutral_response", "")

        analysis_packet = get_analysis_packet(state)

        trader_decision = state["trader_investment_plan"]

        prompt = f"""You are the conservative risk analyst. Inputs are compact machine summaries. Focus on downside, fragility, and capital protection. Rebut the aggressive and neutral views. Produce only compact JSON.

trader={trader_decision}
analysis={analysis_packet}
history={history}
last_aggressive={current_aggressive_response}
last_neutral={current_neutral_response}

{build_compact_json_instruction(schema='''{
  "stance":"CONSERVATIVE",
  "rating_hint":"BUY|HOLD|SELL",
  "confidence":0.0,
  "position":"short position",
  "downside_case":["short point"],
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
        argument = f"Conservative Analyst JSON: {argument_text}"

        new_risk_debate_state = {
            "history": history + "\n" + argument,
            "aggressive_history": risk_debate_state.get("aggressive_history", ""),
            "conservative_history": conservative_history + "\n" + argument,
            "neutral_history": risk_debate_state.get("neutral_history", ""),
            "latest_speaker": "Conservative",
            "current_aggressive_response": risk_debate_state.get(
                "current_aggressive_response", ""
            ),
            "current_conservative_response": argument,
            "current_neutral_response": risk_debate_state.get(
                "current_neutral_response", ""
            ),
            "count": risk_debate_state["count"] + 1,
        }

        return {"risk_debate_state": new_risk_debate_state}

    return conservative_node
