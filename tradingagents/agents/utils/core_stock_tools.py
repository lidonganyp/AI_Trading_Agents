from langchain_core.tools import tool
from typing import Annotated
from tradingagents.dataflows.historical_tooling import historical_mode_enabled, format_bars_as_csv
from tradingagents.dataflows.interface import route_to_vendor
from tradingagents.agents.utils.tool_compaction import compact_stock_data_output


@tool
def get_stock_data(
    symbol: Annotated[str, "ticker symbol of the company"],
    start_date: Annotated[str, "Start date in yyyy-mm-dd format"],
    end_date: Annotated[str, "End date in yyyy-mm-dd format"],
) -> str:
    """
    Retrieve stock price data (OHLCV) for a given ticker symbol.
    Uses the configured core_stock_apis vendor.
    Args:
        symbol (str): Ticker symbol of the company, e.g. AAPL, TSM
        start_date (str): Start date in yyyy-mm-dd format
        end_date (str): End date in yyyy-mm-dd format
    Returns:
        str: A formatted dataframe containing the stock price data for the specified ticker symbol in the specified date range.
    """
    if historical_mode_enabled():
        return compact_stock_data_output(format_bars_as_csv(symbol, start_date, end_date))
    return compact_stock_data_output(route_to_vendor("get_stock_data", symbol, start_date, end_date))
