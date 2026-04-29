from tradingagents.agents.utils.compact_json import (
    build_compact_json_instruction,
    compact_json_dumps,
    extract_compact_json,
)
from tradingagents.agents.utils.state_packets import get_analysis_packet


def create_bull_researcher(llm, memory):
    def bull_node(state) -> dict:
        investment_debate_state = state["investment_debate_state"]
        history = investment_debate_state.get("history", "")
        bull_history = investment_debate_state.get("bull_history", "")

        current_response = investment_debate_state.get("current_response", "")
        analysis_packet = get_analysis_packet(state)

        curr_situation = analysis_packet
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        for i, rec in enumerate(past_memories, 1):
            past_memory_str += rec["recommendation"] + "\n\n"

        prompt = f"""You are the bull researcher. All inputs below are compact machine-readable summaries.

Build the strongest bullish case, explicitly rebut the latest bear point when present, and keep the output short. Produce only compact JSON.

analysis={analysis_packet}
history={history}
last_bear={current_response}
memory={past_memory_str}

{build_compact_json_instruction(schema='''{
  "stance":"BULL",
  "confidence":0.0,
  "claim":"short claim",
  "support":["short point"],
  "rebuttal":["short rebuttal"],
  "decision":"BUY|HOLD|SELL"
}''')}"""

        response = llm.invoke(prompt)
        argument_text = response.content.strip()
        try:
            _, payload = extract_compact_json(response.content)
            argument_text = compact_json_dumps(payload)
        except Exception:
            pass
        argument = f"Bull Analyst JSON: {argument_text}"

        new_investment_debate_state = {
            "history": history + "\n" + argument,
            "bull_history": bull_history + "\n" + argument,
            "bear_history": investment_debate_state.get("bear_history", ""),
            "current_response": argument,
            "count": investment_debate_state["count"] + 1,
        }

        return {"investment_debate_state": new_investment_debate_state}

    return bull_node
