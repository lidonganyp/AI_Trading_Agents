from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Iterable, Sequence

import pandas as pd


@dataclass(frozen=True)
class PerformanceSummary:
    start_date: str
    end_date: str
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe: float
    max_drawdown: float
    benchmark_total_return: float | None = None
    excess_total_return: float | None = None
    tracking_error: float | None = None
    information_ratio: float | None = None


def normalize_equity_curve(rows: Sequence[dict], *, value_key: str = "nav") -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["snapshot_date", value_key, "return"])

    frame = pd.DataFrame(rows).copy()
    if "snapshot_date" not in frame.columns or value_key not in frame.columns:
        raise ValueError(f"Equity curve rows must contain 'snapshot_date' and '{value_key}'.")

    frame["snapshot_date"] = pd.to_datetime(frame["snapshot_date"])
    frame = frame.sort_values("snapshot_date").drop_duplicates(subset=["snapshot_date"])
    frame["return"] = frame[value_key].astype(float).pct_change().fillna(0.0)
    return frame.reset_index(drop=True)


def compare_to_benchmark(
    strategy_curve: Sequence[dict],
    benchmark_curve: Sequence[dict],
    *,
    strategy_value_key: str = "nav",
    benchmark_value_key: str = "close",
) -> pd.DataFrame:
    strategy = normalize_equity_curve(strategy_curve, value_key=strategy_value_key).rename(
        columns={strategy_value_key: "strategy_value", "return": "strategy_return"}
    )
    benchmark = normalize_equity_curve(benchmark_curve, value_key=benchmark_value_key).rename(
        columns={benchmark_value_key: "benchmark_value", "return": "benchmark_return"}
    )
    merged = strategy.merge(benchmark, on="snapshot_date", how="inner")
    if merged.empty:
        return pd.DataFrame(
            columns=[
                "snapshot_date",
                "strategy_value",
                "strategy_return",
                "benchmark_value",
                "benchmark_return",
                "excess_return",
            ]
        )

    merged["excess_return"] = merged["strategy_return"] - merged["benchmark_return"]
    return merged


def compute_performance_summary(
    strategy_curve: Sequence[dict],
    benchmark_curve: Sequence[dict] | None = None,
    *,
    strategy_value_key: str = "nav",
    benchmark_value_key: str = "close",
    annualization_factor: int = 252,
) -> PerformanceSummary:
    strategy = normalize_equity_curve(strategy_curve, value_key=strategy_value_key)
    if strategy.empty:
        raise ValueError("Strategy equity curve is empty.")

    returns = strategy["return"]
    total_return = _total_return(strategy[strategy_value_key])
    annualized_return = _annualized_return(strategy[strategy_value_key], annualization_factor)
    annualized_volatility = returns.std(ddof=0) * sqrt(annualization_factor)
    sharpe = 0.0 if annualized_volatility == 0 else annualized_return / annualized_volatility
    max_drawdown = _max_drawdown(strategy[strategy_value_key])

    benchmark_total_return = None
    excess_total_return = None
    tracking_error = None
    information_ratio = None

    if benchmark_curve is not None:
        comparison = compare_to_benchmark(
            strategy_curve,
            benchmark_curve,
            strategy_value_key=strategy_value_key,
            benchmark_value_key=benchmark_value_key,
        )
        if not comparison.empty:
            benchmark_total_return = _total_return(comparison["benchmark_value"])
            excess_total_return = total_return - benchmark_total_return
            tracking_error = comparison["excess_return"].std(ddof=0) * sqrt(annualization_factor)
            mean_excess = comparison["excess_return"].mean() * annualization_factor
            information_ratio = 0.0 if tracking_error == 0 else mean_excess / tracking_error

    return PerformanceSummary(
        start_date=strategy["snapshot_date"].iloc[0].strftime("%Y-%m-%d"),
        end_date=strategy["snapshot_date"].iloc[-1].strftime("%Y-%m-%d"),
        total_return=total_return,
        annualized_return=annualized_return,
        annualized_volatility=annualized_volatility,
        sharpe=sharpe,
        max_drawdown=max_drawdown,
        benchmark_total_return=benchmark_total_return,
        excess_total_return=excess_total_return,
        tracking_error=tracking_error,
        information_ratio=information_ratio,
    )


def segment_performance_by_regime(
    strategy_curve: Sequence[dict],
    benchmark_curve: Sequence[dict],
    *,
    benchmark_value_key: str = "close",
    annualization_factor: int = 252,
    short_window: int = 20,
    long_window: int = 60,
) -> dict[str, PerformanceSummary]:
    comparison = compare_to_benchmark(
        strategy_curve,
        benchmark_curve,
        benchmark_value_key=benchmark_value_key,
    )
    if comparison.empty:
        return {}

    comparison["benchmark_short_ma"] = comparison["benchmark_value"].rolling(short_window, min_periods=1).mean()
    comparison["benchmark_long_ma"] = comparison["benchmark_value"].rolling(long_window, min_periods=1).mean()
    rolling_vol = comparison["benchmark_return"].rolling(short_window, min_periods=2).std(ddof=0).fillna(0.0)
    high_vol_threshold = rolling_vol.quantile(0.75) if len(rolling_vol) > 1 else 0.0

    regimes = {
        "bull": comparison[comparison["benchmark_short_ma"] >= comparison["benchmark_long_ma"]],
        "bear": comparison[comparison["benchmark_short_ma"] < comparison["benchmark_long_ma"]],
        "high_volatility": comparison[rolling_vol >= high_vol_threshold],
    }

    summaries: dict[str, PerformanceSummary] = {}
    for name, subset in regimes.items():
        if subset.empty:
            continue
        strategy_rows = [
            {"snapshot_date": row.snapshot_date.strftime("%Y-%m-%d"), "nav": row.strategy_value}
            for row in subset.itertuples(index=False)
        ]
        benchmark_rows = [
            {"snapshot_date": row.snapshot_date.strftime("%Y-%m-%d"), "close": row.benchmark_value}
            for row in subset.itertuples(index=False)
        ]
        summaries[name] = compute_performance_summary(
            strategy_rows,
            benchmark_rows,
            annualization_factor=annualization_factor,
        )
    return summaries


def stress_transaction_costs(
    strategy_curve: Sequence[dict],
    trade_notionals: Iterable[dict],
    *,
    extra_slippage_bps: int = 0,
    extra_fee_per_trade: float = 0.0,
    value_key: str = "nav",
) -> pd.DataFrame:
    curve = normalize_equity_curve(strategy_curve, value_key=value_key).rename(columns={value_key: "nav"})
    if curve.empty:
        return pd.DataFrame(columns=["snapshot_date", "nav", "stress_cost", "stressed_nav", "return"])

    trade_frame = pd.DataFrame(list(trade_notionals))
    if trade_frame.empty:
        curve["stress_cost"] = 0.0
        curve["stressed_nav"] = curve["nav"]
        curve["return"] = curve["stressed_nav"].pct_change().fillna(0.0)
        return curve

    if "snapshot_date" not in trade_frame.columns or "notional" not in trade_frame.columns:
        raise ValueError("Trade notionals must contain 'snapshot_date' and 'notional'.")

    trade_frame["snapshot_date"] = pd.to_datetime(trade_frame["snapshot_date"])
    trade_frame["stress_cost"] = (
        trade_frame["notional"].astype(float).abs() * (extra_slippage_bps / 10000.0)
        + float(extra_fee_per_trade)
    )
    costs = trade_frame.groupby("snapshot_date", as_index=False)["stress_cost"].sum()

    merged = curve.merge(costs, on="snapshot_date", how="left")
    merged["stress_cost"] = merged["stress_cost"].fillna(0.0)
    merged["cumulative_stress_cost"] = merged["stress_cost"].cumsum()
    merged["stressed_nav"] = merged["nav"] - merged["cumulative_stress_cost"]
    merged["return"] = merged["stressed_nav"].pct_change().fillna(0.0)
    return merged


def _total_return(values: pd.Series) -> float:
    start = float(values.iloc[0])
    end = float(values.iloc[-1])
    if start == 0:
        return 0.0
    return (end / start) - 1.0


def _annualized_return(values: pd.Series, annualization_factor: int) -> float:
    start = float(values.iloc[0])
    end = float(values.iloc[-1])
    periods = max(len(values) - 1, 1)
    if start <= 0 or end <= 0:
        return 0.0
    return (end / start) ** (annualization_factor / periods) - 1.0


def _max_drawdown(values: pd.Series) -> float:
    running_max = values.cummax()
    drawdowns = (values / running_max) - 1.0
    return float(drawdowns.min())
