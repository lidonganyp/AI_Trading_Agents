from tradingagents.agents.utils.agent_utils import build_instrument_context
from tradingagents.agents.utils.compact_json import (
    build_compact_json_instruction,
    compact_json_dumps,
    extract_compact_json,
)
from tradingagents.agents.managers.portfolio_manager import (
    _canonicalize_portfolio_decision,
    _signal_trade_fields,
)
from tradingagents.agents.utils.state_packets import get_analysis_packet
from tradingagents.signals import build_signal_json_instruction, extract_structured_signal, SignalValidationError


def create_direct_portfolio_manager(llm, memory):
    def direct_portfolio_manager_node(state) -> dict:
        instrument_context = build_instrument_context(state["company_of_interest"])

        analysis_packet = get_analysis_packet(state)

        curr_situation = analysis_packet
        past_memories = memory.get_memories(curr_situation, n_matches=2)

        past_memory_str = ""
        for rec in past_memories:
            past_memory_str += rec["recommendation"] + "\n\n"

        prompt = f"""You are the direct portfolio manager. Use only the compact analyst summaries below and return a final decision in compact JSON plus the structured signal JSON.

{instrument_context}

memory={past_memory_str}
analysis={analysis_packet}

Compact decision JSON:
{build_compact_json_instruction(schema='''{
  "rating":"BUY|OVERWEIGHT|HOLD|UNDERWEIGHT|SELL",
  "confidence":0.0,
  "thesis":"short thesis",
  "execution":["short action"],
  "risk_flags":["short risk"]
}''')}

{build_signal_json_instruction(source="direct_portfolio_manager", rating_options=["BUY", "OVERWEIGHT", "HOLD", "UNDERWEIGHT", "SELL"])}"""

        response = llm.invoke(prompt)
        narrative = response.content.strip()
        signal_payload = {}
        decision_payload = None
        try:
            narrative, signal_payload = extract_structured_signal(response.content)
        except SignalValidationError:
            pass
        if signal_payload:
            metadata = dict(signal_payload.get("metadata", {}))
            metadata["snapshot_meta"] = state.get("snapshot_meta", {})
            execution: list[str] = []
            risk_flags: list[str] = []
            try:
                _, decision_payload = extract_compact_json(narrative)
            except Exception:
                decision_payload = None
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
        try:
            if decision_payload is None:
                _, decision_payload = extract_compact_json(narrative)
                narrative = compact_json_dumps(decision_payload)
        except Exception:
            narrative = narrative.strip()

        return {
            "final_trade_decision": narrative,
            "final_trade_signal": signal_payload,
            "risk_debate_state": {
                **state["risk_debate_state"],
                "judge_decision": narrative,
            },
        }

    return direct_portfolio_manager_node
