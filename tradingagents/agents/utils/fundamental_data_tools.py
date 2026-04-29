from langchain_core.tools import tool
from typing import Annotated
from tradingagents.dataflows.historical_tooling import (
    format_fundamentals_snapshot,
    format_statement_snapshot,
    historical_mode_enabled,
    unsupported_historical_statement_message,
)
from tradingagents.dataflows.interface import route_to_vendor
from tradingagents.agents.utils.tool_compaction import (
    compact_fundamentals_output,
    compact_statement_output,
)


@tool
def get_fundamentals(
    ticker: Annotated[str, "ticker symbol"],
    curr_date: Annotated[str, "current date you are trading at, yyyy-mm-dd"],
) -> str:
    """
    Retrieve comprehensive fundamental data for a given ticker symbol.
    Uses the configured fundamental_data vendor.
    Args:
        ticker (str): Ticker symbol of the company
        curr_date (str): Current date you are trading at, yyyy-mm-dd
    Returns:
        str: A formatted report containing comprehensive fundamental data
    """
    if historical_mode_enabled():
        return compact_fundamentals_output(format_fundamentals_snapshot(ticker, curr_date))
    return compact_fundamentals_output(route_to_vendor("get_fundamentals", ticker, curr_date))


@tool
def get_balance_sheet(
    ticker: Annotated[str, "ticker symbol"],
    freq: Annotated[str, "reporting frequency: annual/quarterly"] = "quarterly",
    curr_date: Annotated[str, "current date you are trading at, yyyy-mm-dd"] = None,
) -> str:
    """
    Retrieve balance sheet data for a given ticker symbol.
    Uses the configured fundamental_data vendor.
    Args:
        ticker (str): Ticker symbol of the company
        freq (str): Reporting frequency: annual/quarterly (default quarterly)
        curr_date (str): Current date you are trading at, yyyy-mm-dd
    Returns:
        str: A formatted report containing balance sheet data
    """
    if historical_mode_enabled():
        try:
            return compact_statement_output(format_statement_snapshot(ticker, curr_date or "N/A", "balance_sheet"))
        except Exception:
            return compact_statement_output(
                unsupported_historical_statement_message("balance sheet", ticker, curr_date or "N/A")
            )
    return compact_statement_output(route_to_vendor("get_balance_sheet", ticker, freq, curr_date))


@tool
def get_cashflow(
    ticker: Annotated[str, "ticker symbol"],
    freq: Annotated[str, "reporting frequency: annual/quarterly"] = "quarterly",
    curr_date: Annotated[str, "current date you are trading at, yyyy-mm-dd"] = None,
) -> str:
    """
    Retrieve cash flow statement data for a given ticker symbol.
    Uses the configured fundamental_data vendor.
    Args:
        ticker (str): Ticker symbol of the company
        freq (str): Reporting frequency: annual/quarterly (default quarterly)
        curr_date (str): Current date you are trading at, yyyy-mm-dd
    Returns:
        str: A formatted report containing cash flow statement data
    """
    if historical_mode_enabled():
        try:
            return compact_statement_output(format_statement_snapshot(ticker, curr_date or "N/A", "cashflow"))
        except Exception:
            return compact_statement_output(
                unsupported_historical_statement_message("cash flow statement", ticker, curr_date or "N/A")
            )
    return compact_statement_output(route_to_vendor("get_cashflow", ticker, freq, curr_date))


@tool
def get_income_statement(
    ticker: Annotated[str, "ticker symbol"],
    freq: Annotated[str, "reporting frequency: annual/quarterly"] = "quarterly",
    curr_date: Annotated[str, "current date you are trading at, yyyy-mm-dd"] = None,
) -> str:
    """
    Retrieve income statement data for a given ticker symbol.
    Uses the configured fundamental_data vendor.
    Args:
        ticker (str): Ticker symbol of the company
        freq (str): Reporting frequency: annual/quarterly (default quarterly)
        curr_date (str): Current date you are trading at, yyyy-mm-dd
    Returns:
        str: A formatted report containing income statement data
    """
    if historical_mode_enabled():
        try:
            return compact_statement_output(format_statement_snapshot(ticker, curr_date or "N/A", "income_statement"))
        except Exception:
            return compact_statement_output(
                unsupported_historical_statement_message("income statement", ticker, curr_date or "N/A")
            )
    return compact_statement_output(route_to_vendor("get_income_statement", ticker, freq, curr_date))
