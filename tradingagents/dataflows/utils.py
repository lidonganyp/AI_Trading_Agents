import os
import json
import pandas as pd
from datetime import date, timedelta, datetime
from typing import Annotated
from zoneinfo import ZoneInfo

SavePathType = Annotated[str, "File path to save data. If None, data is not saved."]
MARKET_TIMEZONE = "America/New_York"

def save_output(data: pd.DataFrame, tag: str, save_path: SavePathType = None) -> None:
    if save_path:
        data.to_csv(save_path)
        print(f"{tag} saved to {save_path}")


def get_market_now(timezone_name: str = MARKET_TIMEZONE) -> datetime:
    return datetime.now(ZoneInfo(timezone_name))


def get_current_date(timezone_name: str = MARKET_TIMEZONE):
    return get_market_now(timezone_name).strftime("%Y-%m-%d")


def is_current_or_future_market_date(trade_date: str, timezone_name: str = MARKET_TIMEZONE) -> bool:
    try:
        return datetime.strptime(trade_date, "%Y-%m-%d").date() >= get_market_now(timezone_name).date()
    except ValueError:
        return False


def is_historical_market_date(trade_date: str, timezone_name: str = MARKET_TIMEZONE) -> bool:
    try:
        return datetime.strptime(trade_date, "%Y-%m-%d").date() < get_market_now(timezone_name).date()
    except ValueError:
        return False


def decorate_all_methods(decorator):
    def class_decorator(cls):
        for attr_name, attr_value in cls.__dict__.items():
            if callable(attr_value):
                setattr(cls, attr_name, decorator(attr_value))
        return cls

    return class_decorator


def get_next_weekday(date):

    if not isinstance(date, datetime):
        date = datetime.strptime(date, "%Y-%m-%d")

    if date.weekday() >= 5:
        days_to_add = 7 - date.weekday()
        next_weekday = date + timedelta(days=days_to_add)
        return next_weekday
    else:
        return date
