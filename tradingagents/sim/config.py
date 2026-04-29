from __future__ import annotations

from dataclasses import dataclass, field
import tomllib


class PaperTradingConfigError(ValueError):
    """Raised when paper trading configuration is invalid."""


@dataclass(frozen=True)
class ScheduleConfig:
    run_after_market_close: bool = True
    execution_timing: str = "next_open"
    timezone: str = "America/New_York"


@dataclass(frozen=True)
class PaperTradingConfig:
    name: str
    tickers: list[str]
    starting_cash: float
    max_positions: int = 10
    max_position_weight: float = 0.15
    total_long_exposure: float = 1.0
    min_confidence: float = 0.55
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)

    def __post_init__(self) -> None:
        normalized_tickers = [ticker.strip().upper() for ticker in self.tickers if ticker.strip()]
        object.__setattr__(self, "tickers", normalized_tickers)

        if not self.name.strip():
            raise PaperTradingConfigError("Paper trading config name must be non-empty.")
        if not self.tickers:
            raise PaperTradingConfigError("Paper trading config must include at least one ticker.")
        if self.starting_cash <= 0:
            raise PaperTradingConfigError("starting_cash must be positive.")
        if self.max_positions <= 0:
            raise PaperTradingConfigError("max_positions must be positive.")
        if not 0 < self.max_position_weight <= 1:
            raise PaperTradingConfigError("max_position_weight must be between 0 and 1.")
        if not 0 < self.total_long_exposure <= 1:
            raise PaperTradingConfigError("total_long_exposure must be between 0 and 1.")
        if not 0 <= self.min_confidence <= 1:
            raise PaperTradingConfigError("min_confidence must be between 0 and 1.")

    @classmethod
    def from_dict(cls, payload: dict) -> "PaperTradingConfig":
        schedule_payload = payload.get("schedule", {})
        schedule = ScheduleConfig(
            run_after_market_close=bool(schedule_payload.get("run_after_market_close", True)),
            execution_timing=str(schedule_payload.get("execution_timing", "next_open")),
            timezone=str(schedule_payload.get("timezone", "America/New_York")),
        )

        return cls(
            name=str(payload.get("name", "")).strip(),
            tickers=list(payload.get("tickers", [])),
            starting_cash=float(payload.get("starting_cash", 0)),
            max_positions=int(payload.get("max_positions", 10)),
            max_position_weight=float(payload.get("max_position_weight", 0.15)),
            total_long_exposure=float(payload.get("total_long_exposure", 1.0)),
            min_confidence=float(payload.get("min_confidence", 0.55)),
            schedule=schedule,
        )


def load_paper_trading_config(path: str) -> PaperTradingConfig:
    with open(path, "rb") as handle:
        payload = tomllib.load(handle)
    return PaperTradingConfig.from_dict(payload)
