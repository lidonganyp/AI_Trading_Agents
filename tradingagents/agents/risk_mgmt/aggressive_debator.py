from tradingagents.agents.utils.compact_json import (
    build_compact_json_instruction,
    compact_json_dumps,
    extract_compact_json,
)
from tradingagents.agents.utils.state_packets import get_analysis_packet


def create_aggressive_debator(llm):
    def aggressive_node(state) -> dict:
        risk_debate_state = state["risk_debate_state"]
        history = risk_debate_state.get("history", "")
        aggressive_history = risk_debate_state.get("aggressive_history", "")

        current_conservative_response = risk_debate_state.get("current_conservative_response", "")
        current_neutral_response = risk_debate_state.get("current_neutral_response", "")

        analysis_packet = get_analysis_packet(state)

        trader_decision = state["trader_investment_plan"]

        prompt = f"""You are the aggressive risk analyst. Inputs are compact machine summaries. Argue for upside and faster action, rebut the conservative and neutral views, and keep output short. Produce only compact JSON.

trader={trader_decision}
analysis={analysis_packet}
history={history}
last_conservative={current_conservative_response}
last_neutral={current_neutral_response}

{build_compact_json_instruction(schema='''{
  "stance":"AGGRESSIVE",
  "rating_hint":"BUY|HOLD|SELL",
  "confidence":0.0,
  "position":"short position",
  "upside_case":["short point"],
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
        argument = f"Aggressive Analyst JSON: {argument_text}"

        new_risk_debate_state = {
            "history": history + "\n" + argument,
            "aggressive_history": aggressive_history + "\n" + argument,
            "conservative_history": risk_debate_state.get("conservative_history", ""),
            "neutral_history": risk_debate_state.get("neutral_history", ""),
            "latest_speaker": "Aggressive",
            "current_aggressive_response": argument,
            "current_conservative_response": risk_debate_state.get("current_conservative_response", ""),
            "current_neutral_response": risk_debate_state.get(
                "current_neutral_response", ""
            ),
            "count": risk_debate_state["count"] + 1,
        }

        return {"risk_debate_state": new_risk_debate_state}

    return aggressive_node
