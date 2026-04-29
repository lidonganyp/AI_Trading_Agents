import re

_EXCHANGE_PREFIX_TO_SUFFIX = {
    "XSHE": ".SZ",
    "SHE": ".SZ",
    "SZSE": ".SZ",
    "SZ": ".SZ",
    "XSHG": ".SS",
    "SSE": ".SS",
    "SHSE": ".SS",
    "SH": ".SS",
}

_TICKER_METHODS = {
    "get_stock_data",
    "get_indicators",
    "get_fundamentals",
    "get_balance_sheet",
    "get_cashflow",
    "get_income_statement",
    "get_news",
    "get_insider_transactions",
}


def normalize_user_ticker(ticker: str) -> str:
    """Normalize user-entered tickers without discarding exchange information."""
    normalized = ticker.strip().upper()
    return re.sub(r"\s*:\s*", ":", normalized)


def normalize_vendor_ticker(ticker: str, vendor: str) -> str:
    """Convert exchange-prefixed tickers into vendor-friendly symbols."""
    normalized = normalize_user_ticker(ticker)
    match = re.fullmatch(r"([A-Z]+):([0-9A-Z.\-]+)", normalized)
    if not match:
        return normalized

    exchange, symbol = match.groups()
    if "." in symbol:
        return symbol

    suffix = _EXCHANGE_PREFIX_TO_SUFFIX.get(exchange)
    if not suffix:
        return normalized

    # Alpha Vantage accepts `.SZ`/`.SS`, which also matches yfinance's convention.
    if vendor in {"alpha_vantage", "yfinance"}:
        return f"{symbol}{suffix}"

    return normalized


def normalize_vendor_args(method: str, vendor: str, args: tuple) -> tuple:
    """Normalize the leading ticker argument for data methods that take symbols."""
    if method not in _TICKER_METHODS or not args:
        return args

    normalized_symbol = normalize_vendor_ticker(str(args[0]), vendor)
    return (normalized_symbol, *args[1:])
