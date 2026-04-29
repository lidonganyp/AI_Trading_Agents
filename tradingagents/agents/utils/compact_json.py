from __future__ import annotations

import json
from typing import Any


COMPACT_JSON_START_TAG = "<COMPACT_JSON>"
COMPACT_JSON_END_TAG = "</COMPACT_JSON>"


def build_compact_json_instruction(*, schema: str) -> str:
    return (
        "Return only one compact machine-readable JSON block using exactly these tags:\n"
        f"{COMPACT_JSON_START_TAG}\n"
        f"{schema}\n"
        f"{COMPACT_JSON_END_TAG}\n"
        "Do not include markdown, tables, prose, code fences, or any text outside the JSON block. "
        "Keep every string short and every list concise."
    )


def extract_compact_json(response_text: str) -> tuple[str, dict[str, Any]]:
    start_index = response_text.find(COMPACT_JSON_START_TAG)
    end_index = response_text.find(COMPACT_JSON_END_TAG)

    if start_index == -1 or end_index == -1 or end_index <= start_index:
        raise ValueError("Compact JSON tags were not found in the response.")

    json_start = start_index + len(COMPACT_JSON_START_TAG)
    json_payload = response_text[json_start:end_index].strip()
    if not json_payload:
        raise ValueError("Compact JSON block is empty.")

    parsed = json.loads(json_payload)
    remaining = (
        response_text[:start_index]
        + response_text[end_index + len(COMPACT_JSON_END_TAG):]
    ).strip()
    return remaining, parsed


def compact_json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
