from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable

import pandas as pd

from tradingagents.dataflows import HistoricalDataProvider

from .schema import EntryTiming, Signal, SignalRating


@dataclass(frozen=True)
class FallbackSignalConfig:
    fast_ma_window: int = 20
    slow_ma_window: int = 50
    rsi_window: int = 14
    lookback_days: int = 260


class RuleBasedSignalProvider:
    """Fast deterministic fallback signal provider for operational continuity."""

    def __init__(
        self,
        *,
        historical_provider_factory: Callable[[], HistoricalDataProvider],
        config: FallbackSignalConfig | None = None,
    ) -> None:
        self.historical_provider_factory = historical_provider_factory
        self.config = config or FallbackSignalConfig()

    def signal_for_date(self, ticker: str, trade_date: str) -> Signal:
        provider = self.historical_provider_factory()
        bars = provider.get_bars_until(
            ticker,
            trade_date,
            lookback_days=self.config.lookback_days,
        )
        if bars.empty or len(bars) < self.config.slow_ma_window:
            return Signal(
                ticker=ticker,
                rating=SignalRating.HOLD,
                confidence=0.5,
                entry_timing=EntryTiming.NEXT_OPEN,
                thesis="Insufficient price history for fallback signal generation.",
                metadata={"source": "fallback_rule"},
            )

        closes = bars["close"].astype(float).reset_index(drop=True)
        latest_close = float(closes.iloc[-1])
        fast_ma = float(closes.rolling(self.config.fast_ma_window).mean().iloc[-1])
        slow_ma = float(closes.rolling(self.config.slow_ma_window).mean().iloc[-1])
        rsi = self._compute_rsi(closes, self.config.rsi_window)

        rating = SignalRating.HOLD
        confidence = 0.55

        if latest_close > fast_ma > slow_ma and rsi >= 55:
            rating = SignalRating.BUY
            confidence = min(0.55 + abs((latest_close / slow_ma) - 1.0) * 5, 0.85)
        elif latest_close < fast_ma < slow_ma and rsi <= 45:
            rating = SignalRating.SELL
            confidence = min(0.55 + abs((latest_close / slow_ma) - 1.0) * 5, 0.85)

        return Signal(
            ticker=ticker,
            rating=rating,
            confidence=confidence,
            entry_timing=EntryTiming.NEXT_OPEN,
            target_weight_hint=0.10 if rating == SignalRating.BUY else 0.0,
            holding_horizon_days=5,
            stop_loss_pct=0.05,
            take_profit_pct=0.10,
            thesis=(
                f"Fallback rule signal using close={latest_close:.2f}, "
                f"fast_ma={fast_ma:.2f}, slow_ma={slow_ma:.2f}, rsi={rsi:.2f}."
            ),
            metadata={"source": "fallback_rule"},
        )

    @staticmethod
    def _compute_rsi(closes: pd.Series, window: int) -> float:
        delta = closes.diff()
        gain = delta.clip(lower=0).rolling(window).mean()
        loss = (-delta.clip(upper=0)).rolling(window).mean()
        rs = gain.iloc[-1] / loss.iloc[-1] if loss.iloc[-1] not in (0, 0.0) else float("inf")
        if rs == float("inf"):
            return 100.0
        return float(100 - (100 / (1 + rs)))
