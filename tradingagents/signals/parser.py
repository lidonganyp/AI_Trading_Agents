from __future__ import annotations

import json
from typing import Any

from .schema import Signal, SignalValidationError

SIGNAL_JSON_START_TAG = "<SIGNAL_JSON>"
SIGNAL_JSON_END_TAG = "</SIGNAL_JSON>"


def build_signal_json_instruction(*, source: str, rating_options: list[str]) -> str:
    ratings = ", ".join(rating_options)
    return (
        "After the narrative analysis, append a machine-readable JSON block using exactly these tags:\n"
        f"{SIGNAL_JSON_START_TAG}\n"
        "{\n"
        '  "ticker": "<ticker>",\n'
        f'  "rating": "<one of: {ratings}>",\n'
        '  "confidence": <float between 0 and 1>,\n'
        '  "entry_timing": "next_open" | "next_close" | "no_action",\n'
        '  "target_weight_hint": <float between 0 and 1 or null>,\n'
        '  "holding_horizon_days": <positive integer or null>,\n'
        '  "stop_loss_pct": <float between 0 and 1 or null>,\n'
        '  "take_profit_pct": <positive float or null>,\n'
        '  "thesis": "<short thesis>",\n'
        f'  "metadata": {{"source": "{source}"}}\n'
        "}\n"
        f"{SIGNAL_JSON_END_TAG}\n"
        "The JSON must be valid, must use double quotes, and must appear exactly once."
    )


def extract_structured_signal(response_text: str) -> tuple[str, dict[str, Any]]:
    start_index = response_text.find(SIGNAL_JSON_START_TAG)
    end_index = response_text.find(SIGNAL_JSON_END_TAG)

    if start_index == -1 or end_index == -1 or end_index <= start_index:
        raise SignalValidationError("Structured signal tags were not found in the response.")

    json_start = start_index + len(SIGNAL_JSON_START_TAG)
    json_payload = response_text[json_start:end_index].strip()
    if not json_payload:
        raise SignalValidationError("Structured signal block is empty.")

    parsed = json.loads(json_payload)
    signal = Signal.from_dict(parsed)

    narrative = (response_text[:start_index] + response_text[end_index + len(SIGNAL_JSON_END_TAG):]).strip()
    return narrative, signal.to_dict()
