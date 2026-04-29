from __future__ import annotations


def normalize_alpaca_trading_base_url(base_url: str) -> str:
    """Accept Alpaca trading URLs with or without a trailing `/v2` suffix."""
    normalized = base_url.rstrip("/")
    if normalized.endswith("/v2"):
        normalized = normalized[:-3]
    return normalized
