import os
import requests
import pandas as pd
import json
import time
import threading
import tempfile
import fcntl
from datetime import datetime
from io import StringIO

from .config import get_config

API_BASE_URL = "https://www.alphavantage.co/query"
_REQUEST_LOCK = threading.Lock()
_LAST_REQUEST_AT = 0.0
_RATE_LIMIT_LOCK_FILE = os.path.join(
    tempfile.gettempdir(), "tradingagents_alpha_vantage_rate_limit.lock"
)
_RATE_LIMIT_STATE_FILE = os.path.join(
    tempfile.gettempdir(), "tradingagents_alpha_vantage_rate_limit.state"
)

def get_api_key() -> str:
    """Retrieve the API key for Alpha Vantage from environment variables."""
    api_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    if not api_key:
        raise ValueError("ALPHA_VANTAGE_API_KEY environment variable is not set.")
    return api_key

def format_datetime_for_api(date_input) -> str:
    """Convert various date formats to YYYYMMDDTHHMM format required by Alpha Vantage API."""
    if isinstance(date_input, str):
        # If already in correct format, return as-is
        if len(date_input) == 13 and 'T' in date_input:
            return date_input
        # Try to parse common date formats
        try:
            dt = datetime.strptime(date_input, "%Y-%m-%d")
            return dt.strftime("%Y%m%dT0000")
        except ValueError:
            try:
                dt = datetime.strptime(date_input, "%Y-%m-%d %H:%M")
                return dt.strftime("%Y%m%dT%H%M")
            except ValueError:
                raise ValueError(f"Unsupported date format: {date_input}")
    elif isinstance(date_input, datetime):
        return date_input.strftime("%Y%m%dT%H%M")
    else:
        raise ValueError(f"Date must be string or datetime object, got {type(date_input)}")

class AlphaVantageRateLimitError(Exception):
    """Exception raised when Alpha Vantage API rate limit is exceeded."""
    pass


def _read_last_request_at() -> float:
    try:
        with open(_RATE_LIMIT_STATE_FILE, "r", encoding="utf-8") as state_file:
            return float(state_file.read().strip())
    except (FileNotFoundError, ValueError):
        return 0.0


def _write_last_request_at(timestamp: float) -> None:
    with open(_RATE_LIMIT_STATE_FILE, "w", encoding="utf-8") as state_file:
        state_file.write(f"{timestamp:.6f}")


def _wait_for_rate_limit_slot() -> None:
    """Throttle requests to stay within Alpha Vantage free-tier limits."""
    global _LAST_REQUEST_AT

    config = get_config()
    min_interval = float(
        config.get(
            "alpha_vantage_min_interval_seconds",
            os.getenv("ALPHA_VANTAGE_MIN_INTERVAL_SECONDS", "12"),
        )
    )
    if min_interval <= 0:
        return

    with _REQUEST_LOCK:
        with open(_RATE_LIMIT_LOCK_FILE, "a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                last_request_at = max(_LAST_REQUEST_AT, _read_last_request_at())
                now = time.time()
                wait_seconds = min_interval - (now - last_request_at)
                if wait_seconds > 0:
                    time.sleep(wait_seconds)

                new_timestamp = time.time()
                _LAST_REQUEST_AT = new_timestamp
                _write_last_request_at(new_timestamp)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

def _make_api_request(function_name: str, params: dict) -> dict | str:
    """Helper function to make API requests and handle responses.
    
    Raises:
        AlphaVantageRateLimitError: When API rate limit is exceeded
    """
    # Create a copy of params to avoid modifying the original
    api_params = params.copy()
    api_params.update({
        "function": function_name,
        "apikey": get_api_key(),
        "source": "trading_agents",
    })
    
    # Handle entitlement parameter if present in params or global variable
    current_entitlement = globals().get('_current_entitlement')
    entitlement = api_params.get("entitlement") or current_entitlement
    
    if entitlement:
        api_params["entitlement"] = entitlement
    elif "entitlement" in api_params:
        # Remove entitlement if it's None or empty
        api_params.pop("entitlement", None)

    _wait_for_rate_limit_slot()
    response = requests.get(API_BASE_URL, params=api_params)
    response.raise_for_status()

    response_text = response.text
    
    # Check if response is JSON (error responses are typically JSON)
    try:
        response_json = json.loads(response_text)
        if "Information" in response_json:
            info_message = response_json["Information"]
            info_message_lower = info_message.lower()
            if "rate limit" in info_message_lower or "api key" in info_message_lower:
                raise AlphaVantageRateLimitError(f"Alpha Vantage rate limit exceeded: {info_message}")
            raise ValueError(f"Alpha Vantage info response: {info_message}")
        if "Note" in response_json:
            note_message = response_json["Note"]
            note_message_lower = note_message.lower()
            if "rate limit" in note_message_lower or "call frequency" in note_message_lower:
                raise AlphaVantageRateLimitError(f"Alpha Vantage rate limit exceeded: {note_message}")
            raise ValueError(f"Alpha Vantage note response: {note_message}")
        if "Error Message" in response_json:
            raise ValueError(f"Alpha Vantage error: {response_json['Error Message']}")
    except json.JSONDecodeError:
        # Response is not JSON (likely CSV data), which is normal
        pass

    return response_text



def _filter_csv_by_date_range(csv_data: str, start_date: str, end_date: str) -> str:
    """
    Filter CSV data to include only rows within the specified date range.

    Args:
        csv_data: CSV string from Alpha Vantage API
        start_date: Start date in yyyy-mm-dd format
        end_date: End date in yyyy-mm-dd format

    Returns:
        Filtered CSV string
    """
    if not csv_data or csv_data.strip() == "":
        return csv_data

    try:
        # Parse CSV data
        df = pd.read_csv(StringIO(csv_data))

        # Assume the first column is the date column (timestamp)
        date_col = df.columns[0]
        df[date_col] = pd.to_datetime(df[date_col])

        # Filter by date range
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)

        filtered_df = df[(df[date_col] >= start_dt) & (df[date_col] <= end_dt)]

        # Convert back to CSV string
        return filtered_df.to_csv(index=False)

    except Exception as e:
        # If filtering fails, return original data with a warning
        print(f"Warning: Failed to filter CSV data by date range: {e}")
        return csv_data
