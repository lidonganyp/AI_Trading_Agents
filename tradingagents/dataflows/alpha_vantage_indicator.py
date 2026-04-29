from datetime import datetime
import os

import pandas as pd

from .alpha_vantage_stock import get_daily_stock_cache_path, load_daily_stock_data
from .config import get_config

_INDICATOR_COLUMNS = {
    "close_50_sma": "close_50_sma",
    "close_200_sma": "close_200_sma",
    "close_10_ema": "close_10_ema",
    "macd": "macd",
    "macds": "macds",
    "macdh": "macdh",
    "rsi": "rsi",
    "boll": "boll",
    "boll_ub": "boll_ub",
    "boll_lb": "boll_lb",
    "atr": "atr",
    "vwma": "vwma",
}


def _get_indicator_cache_path(symbol: str) -> str:
    config = get_config()
    os.makedirs(config["data_cache_dir"], exist_ok=True)
    return os.path.join(
        config["data_cache_dir"],
        f"{symbol.upper()}-AlphaVantage-indicators.csv",
    )


def _build_indicator_cache(symbol: str) -> pd.DataFrame:
    data = load_daily_stock_data(symbol).copy()
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values("Date").reset_index(drop=True)

    close = pd.to_numeric(data["Close"], errors="coerce")
    high = pd.to_numeric(data["High"], errors="coerce")
    low = pd.to_numeric(data["Low"], errors="coerce")
    volume = pd.to_numeric(data["Volume"], errors="coerce")

    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False, min_periods=9).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)

    middle = close.rolling(window=20, min_periods=20).mean()
    std = close.rolling(window=20, min_periods=20).std()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    weighted_price = close * volume

    indicator_frame = pd.DataFrame(
        {
            "Date": data["Date"],
            "close_50_sma": close.rolling(window=50, min_periods=50).mean(),
            "close_200_sma": close.rolling(window=200, min_periods=200).mean(),
            "close_10_ema": close.ewm(span=10, adjust=False, min_periods=10).mean(),
            "macd": macd_line,
            "macds": signal_line,
            "macdh": macd_line - signal_line,
            "rsi": 100 - (100 / (1 + rs)),
            "boll": middle,
            "boll_ub": middle + (2 * std),
            "boll_lb": middle - (2 * std),
            "atr": tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean(),
            "vwma": (
                weighted_price.rolling(window=20, min_periods=20).sum()
                / volume.rolling(window=20, min_periods=20).sum()
            ),
        }
    )
    indicator_frame.to_csv(_get_indicator_cache_path(symbol), index=False)
    return indicator_frame


def _load_indicator_cache(symbol: str) -> pd.DataFrame:
    indicator_cache_path = _get_indicator_cache_path(symbol)
    stock_cache_path = get_daily_stock_cache_path(symbol)

    if (
        os.path.exists(indicator_cache_path)
        and os.path.exists(stock_cache_path)
        and os.path.getmtime(indicator_cache_path) >= os.path.getmtime(stock_cache_path)
    ):
        cached = pd.read_csv(indicator_cache_path, parse_dates=["Date"])
        cached["Date"] = pd.to_datetime(cached["Date"])
        return cached

    return _build_indicator_cache(symbol)

def get_indicator(
    symbol: str,
    indicator: str,
    curr_date: str,
    look_back_days: int,
    interval: str = "daily",
    time_period: int = 14,
    series_type: str = "close"
) -> str:
    """
    Returns Alpha Vantage technical indicator values over a time window.

    Args:
        symbol: ticker symbol of the company
        indicator: technical indicator to get the analysis and report of
        curr_date: The current trading date you are trading on, YYYY-mm-dd
        look_back_days: how many days to look back
        interval: Time interval (daily, weekly, monthly)
        time_period: Number of data points for calculation
        series_type: The desired price type (close, open, high, low)

    Returns:
        String containing indicator values and description
    """
    from dateutil.relativedelta import relativedelta

    supported_indicators = {
        "close_50_sma": ("50 SMA", "close"),
        "close_200_sma": ("200 SMA", "close"),
        "close_10_ema": ("10 EMA", "close"),
        "macd": ("MACD", "close"),
        "macds": ("MACD Signal", "close"),
        "macdh": ("MACD Histogram", "close"),
        "rsi": ("RSI", "close"),
        "boll": ("Bollinger Middle", "close"),
        "boll_ub": ("Bollinger Upper Band", "close"),
        "boll_lb": ("Bollinger Lower Band", "close"),
        "atr": ("ATR", None),
        "vwma": ("VWMA", "close")
    }

    indicator_descriptions = {
        "close_50_sma": "50 SMA: A medium-term trend indicator. Usage: Identify trend direction and serve as dynamic support/resistance. Tips: It lags price; combine with faster indicators for timely signals.",
        "close_200_sma": "200 SMA: A long-term trend benchmark. Usage: Confirm overall market trend and identify golden/death cross setups. Tips: It reacts slowly; best for strategic trend confirmation rather than frequent trading entries.",
        "close_10_ema": "10 EMA: A responsive short-term average. Usage: Capture quick shifts in momentum and potential entry points. Tips: Prone to noise in choppy markets; use alongside longer averages for filtering false signals.",
        "macd": "MACD: Computes momentum via differences of EMAs. Usage: Look for crossovers and divergence as signals of trend changes. Tips: Confirm with other indicators in low-volatility or sideways markets.",
        "macds": "MACD Signal: An EMA smoothing of the MACD line. Usage: Use crossovers with the MACD line to trigger trades. Tips: Should be part of a broader strategy to avoid false positives.",
        "macdh": "MACD Histogram: Shows the gap between the MACD line and its signal. Usage: Visualize momentum strength and spot divergence early. Tips: Can be volatile; complement with additional filters in fast-moving markets.",
        "rsi": "RSI: Measures momentum to flag overbought/oversold conditions. Usage: Apply 70/30 thresholds and watch for divergence to signal reversals. Tips: In strong trends, RSI may remain extreme; always cross-check with trend analysis.",
        "boll": "Bollinger Middle: A 20 SMA serving as the basis for Bollinger Bands. Usage: Acts as a dynamic benchmark for price movement. Tips: Combine with the upper and lower bands to effectively spot breakouts or reversals.",
        "boll_ub": "Bollinger Upper Band: Typically 2 standard deviations above the middle line. Usage: Signals potential overbought conditions and breakout zones. Tips: Confirm signals with other tools; prices may ride the band in strong trends.",
        "boll_lb": "Bollinger Lower Band: Typically 2 standard deviations below the middle line. Usage: Indicates potential oversold conditions. Tips: Use additional analysis to avoid false reversal signals.",
        "atr": "ATR: Averages true range to measure volatility. Usage: Set stop-loss levels and adjust position sizes based on current market volatility. Tips: It's a reactive measure, so use it as part of a broader risk management strategy.",
        "vwma": "VWMA: A moving average weighted by volume. Usage: Confirm trends by integrating price action with volume data. Tips: Watch for skewed results from volume spikes; use in combination with other volume analyses."
    }

    if indicator not in supported_indicators:
        raise ValueError(
            f"Indicator {indicator} is not supported. Please choose from: {list(supported_indicators.keys())}"
        )

    curr_date_dt = datetime.strptime(curr_date, "%Y-%m-%d")
    before = curr_date_dt - relativedelta(days=look_back_days)

    try:
        data = _load_indicator_cache(symbol)
        value_column = _INDICATOR_COLUMNS.get(indicator)
        if not value_column or value_column not in data.columns:
            return f"Error: Indicator {indicator} not implemented yet."

        window = data[(data["Date"] >= before) & (data["Date"] <= curr_date_dt)].copy()

        rows = []
        for _, row in window.iterrows():
            date_label = row["Date"].strftime("%Y-%m-%d")
            value = row[value_column]
            if pd.isna(value):
                rows.append(f"{date_label}: N/A")
            else:
                rows.append(f"{date_label}: {float(value):.4f}")

        ind_string = "\n".join(rows) if rows else "No data available for the specified date range.\n"

        result_str = (
            f"## {indicator.upper()} values from {before.strftime('%Y-%m-%d')} to {curr_date}:\n\n"
            + ind_string
            + "\n\n"
            + indicator_descriptions.get(indicator, "No description available.")
        )

        return result_str

    except Exception as e:
        print(f"Error getting Alpha Vantage indicator data for {indicator}: {e}")
        return f"Error retrieving {indicator} data: {str(e)}"
