from __future__ import annotations

import json
import re
from typing import Any

from .compact_json import compact_json_dumps, extract_compact_json


def _parse_text_packet(text: str) -> Any:
    normalized = (text or "").strip()
    if not normalized:
        return {}
    for candidate in _candidate_json_strings(normalized):
        try:
            return json.loads(candidate)
        except Exception:
            continue
    return {"raw": normalized}


def _candidate_json_strings(normalized: str) -> list[str]:
    candidates: list[str] = [normalized]

    try:
        _remaining, payload = extract_compact_json(normalized)
        candidates.append(json.dumps(payload))
    except Exception:
        pass

    fenced_match = re.search(r"```(?:json)?\s*(.*?)```", normalized, flags=re.DOTALL | re.IGNORECASE)
    if fenced_match:
        candidates.append(fenced_match.group(1).strip())

    colon_json_match = re.search(r":\s*(\{.*\})\s*$", normalized, flags=re.DOTALL)
    if colon_json_match:
        candidates.append(colon_json_match.group(1).strip())

    brace_start = normalized.find("{")
    brace_end = normalized.rfind("}")
    if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
        candidates.append(normalized[brace_start : brace_end + 1].strip())

    unique: list[str] = []
    seen = set()
    for item in candidates:
        cleaned = item.strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        unique.append(cleaned)
    return unique


def build_analysis_packet(state: dict) -> str:
    return compact_json_dumps(
        {
            "market": _parse_text_packet(state.get("market_report", "")),
            "sentiment": _parse_text_packet(state.get("sentiment_report", "")),
            "news": _parse_text_packet(state.get("news_report", "")),
            "fundamentals": _parse_text_packet(state.get("fundamentals_report", "")),
        }
    )


def get_analysis_packet(state: dict) -> str:
    packet = state.get("analysis_packet")
    if packet:
        return packet
    packet = build_analysis_packet(state)
    state["analysis_packet"] = packet
    return packet
