from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Sequence

import numpy as np
import pandas as pd

from tradingagents.signals import EntryTiming, Signal, SignalRating

DEFAULT_EXPERIENCE_DB_RELATIVE_PATH = "./results/learning/experience.db"
DEFAULT_META_MODEL_RELATIVE_PATH = "./results/learning/meta_model.json"
DEFAULT_CHALLENGER_META_MODEL_RELATIVE_PATH = "./results/learning/meta_model_challenger.json"
LEARNING_SCHEMA_VERSION = 1
DEFAULT_LABEL_HORIZONS = (3, 5, 10)
PRIMARY_LABEL_HORIZON = 5
DEFAULT_ESTIMATED_ROUND_TRIP_COST_BPS = 20.0

_BUYISH_RATINGS = {SignalRating.BUY, SignalRating.OVERWEIGHT}
_SELLISH_RATINGS = {SignalRating.SELL, SignalRating.UNDERWEIGHT}


def default_experience_db_path() -> str:
    return DEFAULT_EXPERIENCE_DB_RELATIVE_PATH


def default_meta_model_path() -> str:
    return DEFAULT_META_MODEL_RELATIVE_PATH


def default_challenger_meta_model_path() -> str:
    return DEFAULT_CHALLENGER_META_MODEL_RELATIVE_PATH


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _quantize_confidence_down(confidence: float, *, step: float = 0.05) -> float:
    bounded = max(0.0, min(confidence, 1.0))
    if bounded >= 1.0:
        return 1.0
    bucket = math.floor((bounded + 1e-9) / step)
    return round(bucket * step, 6)


def _canonicalize_overlay_signal(
    *,
    rating: SignalRating,
    confidence: float,
    entry_timing: EntryTiming,
    target_weight_hint: float | None,
    notes: list[str],
) -> tuple[SignalRating, float, EntryTiming, float | None]:
    if rating in {SignalRating.HOLD, SignalRating.UNDERWEIGHT, SignalRating.SELL}:
        confidence = _quantize_confidence_down(confidence)
    if rating == SignalRating.UNDERWEIGHT and confidence < 0.60:
        rating = SignalRating.HOLD
        confidence = 0.5
        entry_timing = EntryTiming.NO_ACTION
        target_weight_hint = None
        notes.append("weak_underweight_canonicalized_to_hold")
    elif rating == SignalRating.HOLD:
        confidence = 0.5
        entry_timing = EntryTiming.NO_ACTION
        target_weight_hint = None
        notes.append("hold_confidence_canonicalized_to_neutral")
    return rating, round(confidence, 6), entry_timing, target_weight_hint


def _rating_direction(rating: SignalRating) -> float:
    if rating in _BUYISH_RATINGS:
        return 1.0
    if rating in _SELLISH_RATINGS:
        return -1.0
    return 0.0


def _future_bars(provider, ticker: str, trade_date: str, *, horizon_days: int) -> pd.DataFrame:
    start_ts = pd.Timestamp(trade_date) + pd.Timedelta(days=1)
    end_ts = start_ts + pd.Timedelta(days=max(horizon_days * 4, 10))
    bars = provider.get_daily_bars(
        ticker,
        start_ts.strftime("%Y-%m-%d"),
        end_ts.strftime("%Y-%m-%d"),
    )
    if len(bars) < horizon_days:
        raise RuntimeError(
            f"Insufficient future bars for {ticker} after {trade_date} to label {horizon_days}d horizon."
        )
    return bars.iloc[:horizon_days].reset_index(drop=True)


def extract_signal_features(
    *,
    provider,
    signal: Signal,
    trade_date: str,
    lookback_days: int = 180,
) -> dict[str, float]:
    bars = provider.get_bars_until(signal.ticker, trade_date, lookback_days=lookback_days)
    if bars.empty:
        raise RuntimeError(f"No historical bars available for {signal.ticker} on {trade_date}.")

    closes = bars["close"].astype(float).reset_index(drop=True)
    latest_close = float(closes.iloc[-1])
    returns = closes.pct_change().fillna(0.0)

    def _window_return(window: int) -> float:
        if len(closes) <= window:
            return 0.0
        base = float(closes.iloc[-window - 1])
        if base <= 0:
            return 0.0
        return (latest_close / base) - 1.0

    def _moving_average(window: int) -> float:
        if len(closes) < window:
            return latest_close
        return float(closes.rolling(window).mean().iloc[-1])

    def _volatility(window: int) -> float:
        if len(returns) < window:
            return float(returns.std(ddof=0)) if len(returns) > 1 else 0.0
        return float(returns.tail(window).std(ddof=0))

    def _rsi(window: int) -> float:
        if len(closes) < window + 1:
            return 50.0
        delta = closes.diff()
        gain = delta.clip(lower=0).rolling(window).mean()
        loss = (-delta.clip(upper=0)).rolling(window).mean()
        loss_value = float(loss.iloc[-1] or 0.0)
        if loss_value == 0.0:
            return 100.0
        rs = float(gain.iloc[-1] or 0.0) / loss_value
        return float(100.0 - (100.0 / (1.0 + rs)))

    ma_5 = _moving_average(5)
    ma_20 = _moving_average(20)
    ma_60 = _moving_average(60)
    trailing_high_20 = float(closes.tail(min(20, len(closes))).max())
    trailing_low_20 = float(closes.tail(min(20, len(closes))).min())
    volume = bars["volume"].astype(float).reset_index(drop=True) if "volume" in bars.columns else pd.Series(dtype=float)
    volume_zscore = 0.0
    if not volume.empty and len(volume) >= 20:
        recent = volume.tail(20)
        std_value = float(recent.std(ddof=0) or 0.0)
        if std_value > 0:
            volume_zscore = float((recent.iloc[-1] - recent.mean()) / std_value)

    source = str(signal.metadata.get("source", "") or "").lower()
    graph_mode = str(signal.metadata.get("graph_execution_mode", "") or "").lower()

    return {
        "signal_confidence": float(signal.confidence),
        "signal_target_weight_hint": 0.0 if signal.target_weight_hint is None else float(signal.target_weight_hint),
        "signal_holding_horizon_days": float(signal.holding_horizon_days or 5),
        "signal_stop_loss_pct": 0.0 if signal.stop_loss_pct is None else float(signal.stop_loss_pct),
        "signal_take_profit_pct": 0.0 if signal.take_profit_pct is None else float(signal.take_profit_pct),
        "signal_direction": _rating_direction(signal.rating),
        "rating_buy": 1.0 if signal.rating == SignalRating.BUY else 0.0,
        "rating_overweight": 1.0 if signal.rating == SignalRating.OVERWEIGHT else 0.0,
        "rating_hold": 1.0 if signal.rating == SignalRating.HOLD else 0.0,
        "rating_underweight": 1.0 if signal.rating == SignalRating.UNDERWEIGHT else 0.0,
        "rating_sell": 1.0 if signal.rating == SignalRating.SELL else 0.0,
        "entry_next_open": 1.0 if signal.entry_timing == EntryTiming.NEXT_OPEN else 0.0,
        "entry_next_close": 1.0 if signal.entry_timing == EntryTiming.NEXT_CLOSE else 0.0,
        "entry_no_action": 1.0 if signal.entry_timing == EntryTiming.NO_ACTION else 0.0,
        "source_primary_graph": 1.0 if source == "primary_graph" else 0.0,
        "source_fallback_rule": 1.0 if source == "fallback_rule" else 0.0,
        "graph_mode_full": 1.0 if graph_mode == "full" else 0.0,
        "graph_mode_compressed": 1.0 if graph_mode == "compressed" else 0.0,
        "graph_mode_minimal": 1.0 if graph_mode == "minimal" else 0.0,
        "graph_mode_direct": 1.0 if graph_mode == "direct" else 0.0,
        "return_3d": _window_return(3),
        "return_5d": _window_return(5),
        "return_10d": _window_return(10),
        "return_20d": _window_return(20),
        "return_60d": _window_return(60),
        "ma_gap_5_20": 0.0 if ma_20 == 0 else (ma_5 / ma_20) - 1.0,
        "ma_gap_20_60": 0.0 if ma_60 == 0 else (ma_20 / ma_60) - 1.0,
        "distance_from_high_20": 0.0 if trailing_high_20 == 0 else (latest_close / trailing_high_20) - 1.0,
        "distance_from_low_20": 0.0 if trailing_low_20 == 0 else (latest_close / trailing_low_20) - 1.0,
        "volatility_10": _volatility(10),
        "volatility_20": _volatility(20),
        "rsi_14": _rsi(14) / 100.0,
        "volume_zscore_20": volume_zscore,
    }


def infer_market_regime(
    *,
    provider,
    trade_date: str,
    benchmark_ticker: str = "SPY",
    lookback_days: int = 180,
    short_window: int = 20,
    long_window: int = 60,
    volatility_window: int = 20,
) -> dict[str, Any]:
    bars = provider.get_bars_until(
        benchmark_ticker,
        trade_date,
        lookback_days=lookback_days,
    )
    if bars.empty:
        return {
            "regime_key": "unknown",
            "trend": "unknown",
            "high_volatility": False,
            "summary": "market_regime=unknown",
        }

    closes = bars["close"].astype(float).reset_index(drop=True)
    returns = closes.pct_change().fillna(0.0)
    short_ma = float(closes.rolling(short_window, min_periods=1).mean().iloc[-1])
    long_ma = float(closes.rolling(long_window, min_periods=1).mean().iloc[-1])
    trend = "bull" if short_ma >= long_ma else "bear"

    current_vol = float(
        returns.tail(max(volatility_window, 2)).std(ddof=0)
        if len(returns) >= 2
        else 0.0
    )
    rolling_vol = (
        returns.rolling(volatility_window, min_periods=2).std(ddof=0).fillna(0.0)
    )
    high_vol_threshold = float(rolling_vol.quantile(0.75)) if len(rolling_vol) > 1 else 0.0
    high_volatility = bool(current_vol >= high_vol_threshold and current_vol > 0.0)
    regime_key = "high_volatility" if high_volatility else trend
    return {
        "regime_key": regime_key,
        "trend": trend,
        "high_volatility": high_volatility,
        "benchmark_ticker": benchmark_ticker,
        "short_ma": short_ma,
        "long_ma": long_ma,
        "current_volatility": current_vol,
        "high_volatility_threshold": high_vol_threshold,
        "summary": (
            f"market_regime={regime_key} trend={trend} "
            f"high_vol={str(high_volatility).lower()} "
            f"short_ma={short_ma:.2f} long_ma={long_ma:.2f} vol={current_vol:.4f}"
        ),
    }


def build_learning_context(
    *,
    provider,
    ticker: str,
    trade_date: str,
    model: "TrendMetaModelBundle | TrendMetaModel | None" = None,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    if model is None and model_path is not None:
        model = load_meta_model(model_path)
    if model is None:
        return {
            "available": False,
            "reason": "model_unavailable",
        }
    regime = infer_market_regime(
        provider=provider,
        trade_date=trade_date,
    )

    base_kwargs = {
        "entry_timing": EntryTiming.NEXT_OPEN,
        "holding_horizon_days": getattr(model, "primary_horizon_days", None)
        or getattr(model, "horizon_days", PRIMARY_LABEL_HORIZON),
        "target_weight_hint": 0.08,
        "thesis": "learning context probe",
        "metadata": {
            "source": "learning_probe",
            "graph_execution_mode": "learning_probe",
        },
    }
    long_signal = Signal(
        ticker=ticker,
        rating=SignalRating.BUY,
        confidence=0.65,
        **base_kwargs,
    )
    short_signal = Signal(
        ticker=ticker,
        rating=SignalRating.SELL,
        confidence=0.65,
        **base_kwargs,
    )

    long_features = extract_signal_features(
        provider=provider,
        signal=long_signal,
        trade_date=trade_date,
    )
    short_features = extract_signal_features(
        provider=provider,
        signal=short_signal,
        trade_date=trade_date,
    )
    long_prediction = model.predict(long_features, regime_key=regime.get("regime_key"))
    short_prediction = model.predict(short_features, regime_key=regime.get("regime_key"))

    long_edge = (
        long_prediction.directional_success_probability
        * max(long_prediction.expected_return, 0.0)
    )
    short_edge = (
        short_prediction.directional_success_probability
        * max(short_prediction.expected_return, 0.0)
    )
    preferred_direction = "flat"
    if long_edge > short_edge * 1.1 and long_prediction.directional_success_probability >= 0.5:
        preferred_direction = "long"
    elif short_edge > long_edge * 1.1 and short_prediction.directional_success_probability >= 0.5:
        preferred_direction = "short"

    return {
        "available": True,
        "sample_count": model.sample_count,
        "horizon_days": getattr(model, "primary_horizon_days", None)
        or getattr(model, "horizon_days", PRIMARY_LABEL_HORIZON),
        "horizons": list(getattr(model, "horizons", [getattr(model, "horizon_days", PRIMARY_LABEL_HORIZON)])),
        "market_regime": regime,
        "preferred_direction": preferred_direction,
        "long_case": long_prediction.to_dict(),
        "short_case": short_prediction.to_dict(),
        "directional_edge": round(long_edge - short_edge, 6),
        "summary": (
            f"preferred={preferred_direction} "
            f"long_p={long_prediction.directional_success_probability:.3f} "
            f"short_p={short_prediction.directional_success_probability:.3f} "
            f"long_er={long_prediction.expected_return:.4f} "
            f"short_er={short_prediction.expected_return:.4f}"
        ),
    }


@dataclass(frozen=True)
class ExperienceLabel:
    horizon_days: int
    entry_price: float
    exit_price: float
    forward_return: float
    max_forward_return: float
    min_forward_return: float
    directional_success: int
    trend_up_label: int
    directional_return: float | None = None
    after_cost_directional_return: float | None = None
    after_cost_directional_success: int | None = None
    max_favorable_excursion: float | None = None
    max_adverse_excursion: float | None = None
    estimated_round_trip_cost_bps: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ExperienceLabel":
        return cls(
            horizon_days=int(payload["horizon_days"]),
            entry_price=float(payload["entry_price"]),
            exit_price=float(payload["exit_price"]),
            forward_return=float(payload["forward_return"]),
            max_forward_return=float(payload["max_forward_return"]),
            min_forward_return=float(payload["min_forward_return"]),
            directional_success=int(payload["directional_success"]),
            trend_up_label=int(payload["trend_up_label"]),
            directional_return=(
                None
                if payload.get("directional_return") is None
                else float(payload["directional_return"])
            ),
            after_cost_directional_return=(
                None
                if payload.get("after_cost_directional_return") is None
                else float(payload["after_cost_directional_return"])
            ),
            after_cost_directional_success=(
                None
                if payload.get("after_cost_directional_success") is None
                else int(payload["after_cost_directional_success"])
            ),
            max_favorable_excursion=(
                None
                if payload.get("max_favorable_excursion") is None
                else float(payload["max_favorable_excursion"])
            ),
            max_adverse_excursion=(
                None
                if payload.get("max_adverse_excursion") is None
                else float(payload["max_adverse_excursion"])
            ),
            estimated_round_trip_cost_bps=(
                None
                if payload.get("estimated_round_trip_cost_bps") is None
                else float(payload["estimated_round_trip_cost_bps"])
            ),
        )


@dataclass(frozen=True)
class LearningPrediction:
    directional_success_probability: float
    trend_up_probability: float
    expected_return: float
    sample_count: int
    horizon_predictions: dict[str, dict[str, Any]] = field(default_factory=dict)
    selected_regime: str | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LearningPrediction":
        return cls(
            directional_success_probability=float(payload["directional_success_probability"]),
            trend_up_probability=float(payload["trend_up_probability"]),
            expected_return=float(payload["expected_return"]),
            sample_count=int(payload.get("sample_count", 0) or 0),
            horizon_predictions=dict(payload.get("horizon_predictions", {}) or {}),
            selected_regime=None if payload.get("selected_regime") is None else str(payload.get("selected_regime")),
            notes=list(payload.get("notes", []) or []),
        )


@dataclass(frozen=True)
class SignalExperience:
    trade_date: str
    ticker: str
    channel: str
    run_tag: str
    signal_payload: dict[str, Any]
    adjusted_signal_payload: dict[str, Any]
    feature_values: dict[str, float]
    context: dict[str, Any]
    signal_id: str | None = None
    prediction: dict[str, Any] = field(default_factory=dict)
    created_at_utc: str = field(default_factory=_utc_now)
    id: int | None = None
    label: ExperienceLabel | None = None
    labels_by_horizon: dict[int, ExperienceLabel] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "trade_date": self.trade_date,
            "ticker": self.ticker,
            "channel": self.channel,
            "run_tag": self.run_tag,
            "signal_id": self.signal_id,
            "created_at_utc": self.created_at_utc,
            "signal_payload": dict(self.signal_payload),
            "adjusted_signal_payload": dict(self.adjusted_signal_payload),
            "feature_values": dict(self.feature_values),
            "context": dict(self.context),
            "prediction": dict(self.prediction),
            "label": None if self.label is None else self.label.to_dict(),
            "labels_by_horizon": {
                str(horizon): label.to_dict()
                for horizon, label in sorted(self.labels_by_horizon.items())
            },
        }


class ExperienceStore:
    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._initialize()

    def _initialize(self) -> None:
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS signal_experiences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trade_date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    run_tag TEXT NOT NULL,
                    signal_id TEXT,
                    created_at_utc TEXT NOT NULL,
                    signal_json TEXT NOT NULL,
                    adjusted_signal_json TEXT NOT NULL,
                    feature_json TEXT NOT NULL,
                    context_json TEXT NOT NULL,
                    prediction_json TEXT NOT NULL,
                    label_json TEXT,
                    labels_json TEXT,
                    label_status TEXT NOT NULL DEFAULT 'pending',
                    schema_version INTEGER NOT NULL DEFAULT 1,
                    UNIQUE(trade_date, ticker, channel, run_tag)
                )
                """
            )
            existing_columns = {
                row[1]
                for row in connection.execute(
                    "PRAGMA table_info(signal_experiences)"
                ).fetchall()
            }
            if "labels_json" not in existing_columns:
                connection.execute(
                    "ALTER TABLE signal_experiences ADD COLUMN labels_json TEXT"
                )
            if "signal_id" not in existing_columns:
                connection.execute(
                    "ALTER TABLE signal_experiences ADD COLUMN signal_id TEXT"
                )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_signal_experiences_label_status
                ON signal_experiences(label_status, trade_date)
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_signal_experiences_signal_id
                ON signal_experiences(signal_id)
                """
            )
            connection.commit()

    def write_experiences(self, experiences: Sequence[SignalExperience]) -> None:
        if not experiences:
            return
        with closing(sqlite3.connect(self.db_path)) as connection:
            for item in experiences:
                labels_by_horizon = dict(item.labels_by_horizon)
                primary_label = labels_by_horizon.get(PRIMARY_LABEL_HORIZON, item.label)
                label_status = "pending"
                if labels_by_horizon:
                    if all(horizon in labels_by_horizon for horizon in DEFAULT_LABEL_HORIZONS):
                        label_status = "labeled"
                    else:
                        label_status = "partial"
                elif item.label is not None:
                    label_status = "labeled"
                connection.execute(
                    """
                    INSERT OR REPLACE INTO signal_experiences (
                        trade_date, ticker, channel, run_tag, signal_id, created_at_utc,
                        signal_json, adjusted_signal_json, feature_json, context_json,
                        prediction_json, label_json, labels_json, label_status, schema_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item.trade_date,
                        item.ticker,
                        item.channel,
                        item.run_tag,
                        item.signal_id,
                        item.created_at_utc,
                        json.dumps(item.signal_payload, sort_keys=True),
                        json.dumps(item.adjusted_signal_payload, sort_keys=True),
                        json.dumps(item.feature_values, sort_keys=True),
                        json.dumps(item.context, sort_keys=True),
                        json.dumps(item.prediction, sort_keys=True),
                        None if primary_label is None else json.dumps(primary_label.to_dict(), sort_keys=True),
                        None
                        if not labels_by_horizon
                        else json.dumps(
                            {
                                str(horizon): label.to_dict()
                                for horizon, label in sorted(labels_by_horizon.items())
                            },
                            sort_keys=True,
                        ),
                        label_status,
                        LEARNING_SCHEMA_VERSION,
                    ),
                )
            connection.commit()

    def load_unlabeled(self) -> list[SignalExperience]:
        with closing(sqlite3.connect(self.db_path)) as connection:
            rows = connection.execute(
                """
                SELECT id, trade_date, ticker, channel, run_tag, signal_id, created_at_utc,
                       signal_json, adjusted_signal_json, feature_json, context_json,
                       prediction_json, label_json, labels_json
                FROM signal_experiences
                WHERE label_status != 'labeled'
                ORDER BY trade_date, ticker
                """
            ).fetchall()
        return [self._row_to_experience(row) for row in rows]

    def load_labeled(self) -> list[SignalExperience]:
        with closing(sqlite3.connect(self.db_path)) as connection:
            rows = connection.execute(
                """
                SELECT id, trade_date, ticker, channel, run_tag, signal_id, created_at_utc,
                       signal_json, adjusted_signal_json, feature_json, context_json,
                       prediction_json, label_json, labels_json
                FROM signal_experiences
                WHERE label_json IS NOT NULL OR labels_json IS NOT NULL
                ORDER BY trade_date, ticker
                """
            ).fetchall()
        return [self._row_to_experience(row) for row in rows]

    def update_label(self, experience_id: int, label: ExperienceLabel) -> None:
        self.update_labels(
            experience_id,
            labels_by_horizon={label.horizon_days: label},
            required_horizons=(label.horizon_days,),
        )

    def update_labels(
        self,
        experience_id: int,
        *,
        labels_by_horizon: dict[int, ExperienceLabel],
        required_horizons: Sequence[int] = DEFAULT_LABEL_HORIZONS,
    ) -> None:
        primary_label = labels_by_horizon.get(PRIMARY_LABEL_HORIZON)
        label_status = (
            "labeled"
            if all(int(horizon) in labels_by_horizon for horizon in required_horizons)
            else "partial"
        )
        with closing(sqlite3.connect(self.db_path)) as connection:
            connection.execute(
                """
                UPDATE signal_experiences
                SET label_json = ?, labels_json = ?, label_status = ?
                WHERE id = ?
                """,
                (
                    None if primary_label is None else json.dumps(primary_label.to_dict(), sort_keys=True),
                    json.dumps(
                        {
                            str(horizon): label.to_dict()
                            for horizon, label in sorted(labels_by_horizon.items())
                        },
                        sort_keys=True,
                    ),
                    label_status,
                    experience_id,
                ),
            )
            connection.commit()

    def summary(self) -> dict[str, int]:
        with closing(sqlite3.connect(self.db_path)) as connection:
            total = int(
                connection.execute("SELECT COUNT(*) FROM signal_experiences").fetchone()[0]
            )
            labeled = int(
                connection.execute(
                    "SELECT COUNT(*) FROM signal_experiences WHERE label_status = 'labeled'"
                ).fetchone()[0]
            )
        return {
            "total_experiences": total,
            "labeled_experiences": labeled,
            "pending_experiences": max(total - labeled, 0),
        }

    @staticmethod
    def _row_to_experience(row: tuple[Any, ...]) -> SignalExperience:
        label_payload = json.loads(row[12]) if row[12] else None
        labels_payload = json.loads(row[13]) if len(row) > 13 and row[13] else {}
        signal_payload = json.loads(row[7])
        adjusted_signal_payload = json.loads(row[8])
        signal_id = (
            None
            if row[5] in {None, ""}
            else str(row[5])
        )
        if signal_id is None:
            signal_id = (
                str(((adjusted_signal_payload.get("metadata") or {}).get("signal_id") or "")).strip()
                or str(((signal_payload.get("metadata") or {}).get("signal_id") or "")).strip()
                or None
            )
        return SignalExperience(
            id=int(row[0]),
            trade_date=str(row[1]),
            ticker=str(row[2]),
            channel=str(row[3]),
            run_tag=str(row[4]),
            signal_id=signal_id,
            created_at_utc=str(row[6]),
            signal_payload=signal_payload,
            adjusted_signal_payload=adjusted_signal_payload,
            feature_values={key: float(value) for key, value in json.loads(row[9]).items()},
            context=json.loads(row[10]),
            prediction=json.loads(row[11]),
            label=None if label_payload is None else ExperienceLabel.from_dict(label_payload),
            labels_by_horizon={
                int(horizon): ExperienceLabel.from_dict(payload)
                for horizon, payload in dict(labels_payload or {}).items()
            },
        )


def _estimate_experience_round_trip_cost_bps(experience: SignalExperience) -> float:
    signal_payload = dict(experience.signal_payload or {})
    signal_metadata = dict(signal_payload.get("metadata", {}) or {})
    context = dict(experience.context or {})
    explicit_cost = (
        signal_metadata.get("estimated_round_trip_cost_bps")
        if signal_metadata.get("estimated_round_trip_cost_bps") is not None
        else context.get("estimated_round_trip_cost_bps")
    )
    if explicit_cost is not None:
        return max(float(explicit_cost), 0.0)

    signal_rating = str(signal_payload.get("rating", "") or "").upper()
    if signal_rating not in {"BUY", "OVERWEIGHT", "SELL", "UNDERWEIGHT"}:
        return 0.0

    estimated_cost_bps = DEFAULT_ESTIMATED_ROUND_TRIP_COST_BPS
    regime_key = str(context.get("market_regime", "") or "").strip().lower()
    if regime_key == "high_volatility":
        estimated_cost_bps += 10.0
    elif regime_key == "bear":
        estimated_cost_bps += 2.0

    source = str(
        context.get("source", signal_metadata.get("source", "")) or ""
    ).strip().lower()
    if source == "fallback_rule":
        estimated_cost_bps += 5.0

    volatility_20 = abs(
        float((experience.feature_values or {}).get("volatility_20", 0.0) or 0.0)
    )
    if volatility_20 >= 0.03:
        estimated_cost_bps += 5.0

    return round(estimated_cost_bps, 6)


def _normalized_label_metrics(
    experience: SignalExperience,
    label: ExperienceLabel | None,
    *,
    directional_return_threshold: float = 0.01,
    hold_band_threshold: float = 0.01,
) -> dict[str, float | int]:
    if label is None:
        return {
            "directional_return": 0.0,
            "after_cost_directional_return": 0.0,
            "after_cost_directional_success": 0,
            "max_favorable_excursion": 0.0,
            "max_adverse_excursion": 0.0,
            "estimated_round_trip_cost_bps": 0.0,
        }

    signal_payload = dict(experience.signal_payload or {})
    signal_rating = str(signal_payload.get("rating", "") or "").upper()
    if signal_rating in {"BUY", "OVERWEIGHT"}:
        computed_directional_return = float(label.forward_return)
        computed_max_favorable_excursion = max(0.0, float(label.max_forward_return))
        computed_max_adverse_excursion = max(0.0, -float(label.min_forward_return))
        computed_after_cost_success = None
    elif signal_rating in {"SELL", "UNDERWEIGHT"}:
        computed_directional_return = -float(label.forward_return)
        computed_max_favorable_excursion = max(0.0, -float(label.min_forward_return))
        computed_max_adverse_excursion = max(0.0, float(label.max_forward_return))
        computed_after_cost_success = None
    else:
        computed_directional_return = -abs(float(label.forward_return))
        computed_max_favorable_excursion = 0.0
        computed_max_adverse_excursion = abs(float(label.forward_return))
        computed_after_cost_success = int(
            abs(float(label.forward_return)) <= hold_band_threshold
        )

    estimated_round_trip_cost_bps = (
        float(label.estimated_round_trip_cost_bps)
        if label.estimated_round_trip_cost_bps is not None
        else _estimate_experience_round_trip_cost_bps(experience)
    )
    directional_return = (
        float(label.directional_return)
        if label.directional_return is not None
        else computed_directional_return
    )
    after_cost_directional_return = (
        float(label.after_cost_directional_return)
        if label.after_cost_directional_return is not None
        else directional_return - (estimated_round_trip_cost_bps / 10000.0)
    )
    after_cost_directional_success = (
        int(label.after_cost_directional_success)
        if label.after_cost_directional_success is not None
        else (
            computed_after_cost_success
            if computed_after_cost_success is not None
            else int(after_cost_directional_return >= directional_return_threshold)
        )
    )
    max_favorable_excursion = (
        float(label.max_favorable_excursion)
        if label.max_favorable_excursion is not None
        else computed_max_favorable_excursion
    )
    max_adverse_excursion = (
        float(label.max_adverse_excursion)
        if label.max_adverse_excursion is not None
        else computed_max_adverse_excursion
    )
    return {
        "directional_return": directional_return,
        "after_cost_directional_return": after_cost_directional_return,
        "after_cost_directional_success": after_cost_directional_success,
        "max_favorable_excursion": max_favorable_excursion,
        "max_adverse_excursion": max_adverse_excursion,
        "estimated_round_trip_cost_bps": estimated_round_trip_cost_bps,
    }


def label_signal_experience(
    experience: SignalExperience,
    *,
    provider,
    horizon_days: int = 5,
    directional_return_threshold: float = 0.01,
    hold_band_threshold: float = 0.01,
) -> ExperienceLabel:
    signal = Signal.from_dict(experience.signal_payload)
    future_bars = _future_bars(provider, signal.ticker, experience.trade_date, horizon_days=horizon_days)
    entry_price = float(future_bars.iloc[0]["open"])
    exit_price = float(future_bars.iloc[-1]["close"])
    if entry_price <= 0:
        raise RuntimeError(f"Invalid entry price for {signal.ticker} on {experience.trade_date}.")
    forward_return = (exit_price / entry_price) - 1.0
    intra_returns = (future_bars["close"].astype(float) / entry_price) - 1.0
    max_forward_return = float(intra_returns.max())
    min_forward_return = float(intra_returns.min())

    direction = _rating_direction(signal.rating)
    if direction > 0:
        directional_success = int(forward_return >= directional_return_threshold)
    elif direction < 0:
        directional_success = int(forward_return <= -directional_return_threshold)
    else:
        directional_success = int(abs(forward_return) <= hold_band_threshold)

    trend_up_label = int(forward_return >= directional_return_threshold)
    signal_payload = dict(experience.signal_payload or {})
    signal_rating = str(signal_payload.get("rating", "") or "").upper()
    if signal_rating in {"BUY", "OVERWEIGHT"}:
        directional_return = forward_return
        max_favorable_excursion = max(0.0, max_forward_return)
        max_adverse_excursion = max(0.0, -min_forward_return)
        estimated_round_trip_cost_bps = _estimate_experience_round_trip_cost_bps(experience)
        after_cost_directional_return = directional_return - (
            estimated_round_trip_cost_bps / 10000.0
        )
        after_cost_directional_success = int(
            after_cost_directional_return >= directional_return_threshold
        )
    elif signal_rating in {"SELL", "UNDERWEIGHT"}:
        directional_return = -forward_return
        max_favorable_excursion = max(0.0, -min_forward_return)
        max_adverse_excursion = max(0.0, max_forward_return)
        estimated_round_trip_cost_bps = _estimate_experience_round_trip_cost_bps(experience)
        after_cost_directional_return = directional_return - (
            estimated_round_trip_cost_bps / 10000.0
        )
        after_cost_directional_success = int(
            after_cost_directional_return >= directional_return_threshold
        )
    else:
        directional_return = -abs(forward_return)
        max_favorable_excursion = 0.0
        max_adverse_excursion = abs(forward_return)
        estimated_round_trip_cost_bps = 0.0
        after_cost_directional_return = directional_return
        after_cost_directional_success = directional_success

    return ExperienceLabel(
        horizon_days=horizon_days,
        entry_price=entry_price,
        exit_price=exit_price,
        forward_return=forward_return,
        max_forward_return=max_forward_return,
        min_forward_return=min_forward_return,
        directional_success=directional_success,
        trend_up_label=trend_up_label,
        directional_return=directional_return,
        after_cost_directional_return=after_cost_directional_return,
        after_cost_directional_success=after_cost_directional_success,
        max_favorable_excursion=max_favorable_excursion,
        max_adverse_excursion=max_adverse_excursion,
        estimated_round_trip_cost_bps=estimated_round_trip_cost_bps,
    )


@dataclass(frozen=True)
class LinearFeatureModel:
    target_name: str
    target_kind: str
    feature_names: list[str]
    weights: list[float]
    bias: float
    feature_means: dict[str, float]
    feature_stds: dict[str, float]
    training_metrics: dict[str, float] = field(default_factory=dict)

    def predict(self, feature_values: dict[str, float]) -> float:
        if not self.feature_names:
            return 0.0
        vector = []
        for name in self.feature_names:
            value = float(feature_values.get(name, 0.0))
            mean = float(self.feature_means.get(name, 0.0))
            std = float(self.feature_stds.get(name, 1.0) or 1.0)
            vector.append((value - mean) / std)
        x = np.array(vector, dtype=float)
        score = float(np.dot(x, np.array(self.weights, dtype=float)) + self.bias)
        if self.target_kind == "classification":
            return float(_sigmoid(np.array([score], dtype=float))[0])
        return score

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "LinearFeatureModel":
        return cls(
            target_name=str(payload["target_name"]),
            target_kind=str(payload["target_kind"]),
            feature_names=list(payload.get("feature_names", []) or []),
            weights=[float(item) for item in payload.get("weights", []) or []],
            bias=float(payload.get("bias", 0.0) or 0.0),
            feature_means={key: float(value) for key, value in dict(payload.get("feature_means", {}) or {}).items()},
            feature_stds={key: float(value) for key, value in dict(payload.get("feature_stds", {}) or {}).items()},
            training_metrics={key: float(value) for key, value in dict(payload.get("training_metrics", {}) or {}).items()},
        )


@dataclass(frozen=True)
class TrendMetaModel:
    version: int
    trained_at_utc: str
    sample_count: int
    horizon_days: int
    directional_model: LinearFeatureModel
    trend_up_model: LinearFeatureModel
    return_model: LinearFeatureModel

    def predict(self, feature_values: dict[str, float]) -> LearningPrediction:
        directional_probability = self.directional_model.predict(feature_values)
        trend_up_probability = self.trend_up_model.predict(feature_values)
        expected_return = self.return_model.predict(feature_values)
        return LearningPrediction(
            directional_success_probability=float(max(0.0, min(directional_probability, 1.0))),
            trend_up_probability=float(max(0.0, min(trend_up_probability, 1.0))),
            expected_return=float(expected_return),
            sample_count=int(self.sample_count),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "trained_at_utc": self.trained_at_utc,
            "sample_count": self.sample_count,
            "horizon_days": self.horizon_days,
            "directional_model": self.directional_model.to_dict(),
            "trend_up_model": self.trend_up_model.to_dict(),
            "return_model": self.return_model.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TrendMetaModel":
        return cls(
            version=int(payload["version"]),
            trained_at_utc=str(payload["trained_at_utc"]),
            sample_count=int(payload["sample_count"]),
            horizon_days=int(payload["horizon_days"]),
            directional_model=LinearFeatureModel.from_dict(payload["directional_model"]),
            trend_up_model=LinearFeatureModel.from_dict(payload["trend_up_model"]),
            return_model=LinearFeatureModel.from_dict(payload["return_model"]),
        )

    def write_json(self, path: str | Path) -> None:
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        path_obj.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def read_json(cls, path: str | Path) -> "TrendMetaModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class TrendMetaModelBundle:
    version: int
    trained_at_utc: str
    sample_count: int
    primary_horizon_days: int
    horizons: list[int]
    models_by_horizon: dict[str, TrendMetaModel]
    validation_summary: dict[str, Any] = field(default_factory=dict)
    model_role: str = "champion"

    def predict(self, feature_values: dict[str, float]) -> LearningPrediction:
        horizon_predictions: dict[str, dict[str, Any]] = {}
        weighted_directional = 0.0
        weighted_trend_up = 0.0
        weighted_return = 0.0
        total_weight = 0.0

        for horizon in self.horizons:
            model = self.models_by_horizon.get(str(horizon))
            if model is None:
                continue
            prediction = model.predict(feature_values)
            weight = 2.0 if int(horizon) == int(self.primary_horizon_days) else 1.0
            horizon_predictions[str(horizon)] = prediction.to_dict()
            weighted_directional += prediction.directional_success_probability * weight
            weighted_trend_up += prediction.trend_up_probability * weight
            weighted_return += prediction.expected_return * weight
            total_weight += weight

        if total_weight <= 0:
            return LearningPrediction(
                directional_success_probability=0.0,
                trend_up_probability=0.0,
                expected_return=0.0,
                sample_count=self.sample_count,
                horizon_predictions=horizon_predictions,
            )

        return LearningPrediction(
            directional_success_probability=weighted_directional / total_weight,
            trend_up_probability=weighted_trend_up / total_weight,
            expected_return=weighted_return / total_weight,
            sample_count=self.sample_count,
            horizon_predictions=horizon_predictions,
        )

    def composite_validation_score(self) -> float:
        return float(self.validation_summary.get("score", float("-inf")))

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "trained_at_utc": self.trained_at_utc,
            "sample_count": self.sample_count,
            "primary_horizon_days": self.primary_horizon_days,
            "horizons": list(self.horizons),
            "models_by_horizon": {
                str(horizon): model.to_dict()
                for horizon, model in self.models_by_horizon.items()
            },
            "validation_summary": dict(self.validation_summary),
            "model_role": self.model_role,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TrendMetaModelBundle":
        return cls(
            version=int(payload["version"]),
            trained_at_utc=str(payload["trained_at_utc"]),
            sample_count=int(payload["sample_count"]),
            primary_horizon_days=int(payload.get("primary_horizon_days", PRIMARY_LABEL_HORIZON)),
            horizons=[int(item) for item in payload.get("horizons", []) or []],
            models_by_horizon={
                str(horizon): TrendMetaModel.from_dict(model_payload)
                for horizon, model_payload in dict(payload.get("models_by_horizon", {}) or {}).items()
            },
            validation_summary=dict(payload.get("validation_summary", {}) or {}),
            model_role=str(payload.get("model_role", "champion") or "champion"),
        )

    def write_json(self, path: str | Path) -> None:
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        path_obj.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def read_json(cls, path: str | Path) -> "TrendMetaModelBundle":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class RegimeAwareMetaModel:
    version: int
    trained_at_utc: str
    sample_count: int
    primary_horizon_days: int
    horizons: list[int]
    bundles_by_regime: dict[str, TrendMetaModelBundle]
    validation_summary: dict[str, Any] = field(default_factory=dict)
    model_role: str = "champion"

    def select_bundle(self, regime_key: str | None = None) -> tuple[str, TrendMetaModelBundle]:
        requested = str(regime_key or "").strip().lower()
        if requested and requested in self.bundles_by_regime:
            return requested, self.bundles_by_regime[requested]
        if "all" in self.bundles_by_regime:
            return "all", self.bundles_by_regime["all"]
        first_key = next(iter(self.bundles_by_regime))
        return first_key, self.bundles_by_regime[first_key]

    def predict(
        self,
        feature_values: dict[str, float],
        *,
        regime_key: str | None = None,
    ) -> LearningPrediction:
        selected_regime, bundle = self.select_bundle(regime_key)
        prediction = bundle.predict(feature_values)
        return LearningPrediction(
            directional_success_probability=prediction.directional_success_probability,
            trend_up_probability=prediction.trend_up_probability,
            expected_return=prediction.expected_return,
            sample_count=prediction.sample_count,
            horizon_predictions=dict(prediction.horizon_predictions),
            selected_regime=selected_regime,
            notes=list(prediction.notes),
        )

    def composite_validation_score(self) -> float:
        return float(self.validation_summary.get("score", float("-inf")))

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "trained_at_utc": self.trained_at_utc,
            "sample_count": self.sample_count,
            "primary_horizon_days": self.primary_horizon_days,
            "horizons": list(self.horizons),
            "bundles_by_regime": {
                key: bundle.to_dict()
                for key, bundle in self.bundles_by_regime.items()
            },
            "validation_summary": dict(self.validation_summary),
            "model_role": self.model_role,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "RegimeAwareMetaModel":
        return cls(
            version=int(payload["version"]),
            trained_at_utc=str(payload["trained_at_utc"]),
            sample_count=int(payload["sample_count"]),
            primary_horizon_days=int(payload.get("primary_horizon_days", PRIMARY_LABEL_HORIZON)),
            horizons=[int(item) for item in payload.get("horizons", []) or []],
            bundles_by_regime={
                str(key): TrendMetaModelBundle.from_dict(bundle_payload)
                for key, bundle_payload in dict(payload.get("bundles_by_regime", {}) or {}).items()
            },
            validation_summary=dict(payload.get("validation_summary", {}) or {}),
            model_role=str(payload.get("model_role", "champion") or "champion"),
        )

    def write_json(self, path: str | Path) -> None:
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        path_obj.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def read_json(cls, path: str | Path) -> "RegimeAwareMetaModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _fit_linear_feature_model(
    *,
    target_name: str,
    target_kind: str,
    rows: Sequence[dict[str, float]],
    targets: Sequence[float],
    epochs: int = 250,
    learning_rate: float = 0.05,
    l2_penalty: float = 0.001,
) -> LinearFeatureModel:
    if not rows:
        raise ValueError("At least one feature row is required.")

    feature_names = sorted({key for row in rows for key in row})
    matrix = np.array(
        [[float(row.get(name, 0.0)) for name in feature_names] for row in rows],
        dtype=float,
    )
    y = np.array([float(item) for item in targets], dtype=float)

    means = matrix.mean(axis=0)
    stds = matrix.std(axis=0)
    stds = np.where(stds < 1e-8, 1.0, stds)
    standardized = (matrix - means) / stds

    weights = np.zeros(standardized.shape[1], dtype=float)
    bias = 0.0
    sample_count = max(len(rows), 1)

    for _ in range(epochs):
        scores = standardized @ weights + bias
        if target_kind == "classification":
            predictions = _sigmoid(scores)
            residual = predictions - y
        else:
            predictions = scores
            residual = predictions - y

        grad_weights = (standardized.T @ residual) / sample_count + (l2_penalty * weights)
        grad_bias = float(residual.mean())
        weights -= learning_rate * grad_weights
        bias -= learning_rate * grad_bias

    final_scores = standardized @ weights + bias
    if target_kind == "classification":
        final_predictions = _sigmoid(final_scores)
        clipped = np.clip(final_predictions, 1e-6, 1.0 - 1e-6)
        loss = float(-np.mean((y * np.log(clipped)) + ((1.0 - y) * np.log(1.0 - clipped))))
        accuracy = float(np.mean((final_predictions >= 0.5) == (y >= 0.5)))
        metrics = {"loss": round(loss, 6), "accuracy": round(accuracy, 6)}
    else:
        final_predictions = final_scores
        mse = float(np.mean((final_predictions - y) ** 2))
        metrics = {"mse": round(mse, 6)}

    return LinearFeatureModel(
        target_name=target_name,
        target_kind=target_kind,
        feature_names=feature_names,
        weights=[float(item) for item in weights.tolist()],
        bias=float(bias),
        feature_means={name: float(value) for name, value in zip(feature_names, means.tolist())},
        feature_stds={name: float(value) for name, value in zip(feature_names, stds.tolist())},
        training_metrics=metrics,
    )


def _split_temporal_train_validation(
    experiences: Sequence[SignalExperience],
    *,
    validation_fraction: float = 0.2,
) -> tuple[list[SignalExperience], list[SignalExperience]]:
    ordered = sorted(
        experiences,
        key=lambda item: (item.trade_date, item.id or 0, item.ticker),
    )
    if len(ordered) < 5:
        return list(ordered), list(ordered)

    split_index = max(int(len(ordered) * (1.0 - validation_fraction)), 1)
    split_index = min(split_index, len(ordered) - 1)
    train_set = ordered[:split_index]
    validation_set = ordered[split_index:]
    if not validation_set:
        validation_set = list(train_set)
    return list(train_set), list(validation_set)


def _labeled_for_horizon(
    experiences: Sequence[SignalExperience],
    horizon_days: int,
) -> list[SignalExperience]:
    selected: list[SignalExperience] = []
    for item in experiences:
        if int(horizon_days) in item.labels_by_horizon:
            selected.append(item)
        elif item.label is not None and int(item.label.horizon_days) == int(horizon_days):
            selected.append(item)
    return selected


def _target_label(item: SignalExperience, horizon_days: int) -> ExperienceLabel | None:
    if int(horizon_days) in item.labels_by_horizon:
        return item.labels_by_horizon[int(horizon_days)]
    if item.label is not None and int(item.label.horizon_days) == int(horizon_days):
        return item.label
    return None


def _evaluate_trend_meta_model(
    model: TrendMetaModel,
    experiences: Sequence[SignalExperience],
    *,
    horizon_days: int,
) -> dict[str, float]:
    labeled = [item for item in experiences if _target_label(item, horizon_days) is not None]
    if not labeled:
        return {"sample_count": 0.0, "score": float("-inf")}

    normalized_metrics = [
        _normalized_label_metrics(item, _target_label(item, horizon_days))
        for item in labeled
    ]
    directional_targets = np.array(
        [float(item["after_cost_directional_success"]) for item in normalized_metrics],
        dtype=float,
    )
    trend_up_targets = np.array(
        [float(_target_label(item, horizon_days).trend_up_label) for item in labeled],
        dtype=float,
    )
    return_targets = np.array(
        [float(item["after_cost_directional_return"]) for item in normalized_metrics],
        dtype=float,
    )

    directional_predictions = np.array(
        [model.directional_model.predict(item.feature_values) for item in labeled],
        dtype=float,
    )
    trend_up_predictions = np.array(
        [model.trend_up_model.predict(item.feature_values) for item in labeled],
        dtype=float,
    )
    return_predictions = np.array(
        [model.return_model.predict(item.feature_values) for item in labeled],
        dtype=float,
    )

    directional_accuracy = float(
        np.mean((directional_predictions >= 0.5) == (directional_targets >= 0.5))
    )
    trend_up_accuracy = float(
        np.mean((trend_up_predictions >= 0.5) == (trend_up_targets >= 0.5))
    )
    return_mse = float(np.mean((return_predictions - return_targets) ** 2))
    score = (directional_accuracy * 2.0) + trend_up_accuracy - (return_mse * 25.0)
    return {
        "sample_count": float(len(labeled)),
        "directional_accuracy": round(directional_accuracy, 6),
        "trend_up_accuracy": round(trend_up_accuracy, 6),
        "return_mse": round(return_mse, 6),
        "avg_after_cost_directional_return": round(float(return_targets.mean()), 6),
        "score": round(score, 6),
    }


def _label_for_monitoring(
    experience: SignalExperience,
    horizon_days: int,
) -> ExperienceLabel | None:
    return _target_label(experience, horizon_days)


def _is_buyish_signal(signal_payload: dict[str, Any]) -> bool:
    rating = str(signal_payload.get("rating", "") or "").upper()
    return rating in {"BUY", "OVERWEIGHT"}


def _is_sellish_signal(signal_payload: dict[str, Any]) -> bool:
    rating = str(signal_payload.get("rating", "") or "").upper()
    return rating in {"SELL", "UNDERWEIGHT"}


def _is_hold_signal(signal_payload: dict[str, Any]) -> bool:
    rating = str(signal_payload.get("rating", "") or "").upper()
    return rating == "HOLD"


def _is_breakout_candidate(experience: SignalExperience) -> bool:
    features = experience.feature_values or {}
    return _feature_snapshot_is_breakout_candidate(features)


def _feature_snapshot_is_breakout_candidate(features: dict[str, Any] | None) -> bool:
    features = dict(features or {})
    return bool(
        float(features.get("distance_from_high_20", -1.0) or -1.0) >= -0.015
        or float(features.get("return_5d", 0.0) or 0.0) >= 0.03
        or (
            float(features.get("ma_gap_5_20", 0.0) or 0.0) > 0
            and float(features.get("ma_gap_20_60", 0.0) or 0.0) > 0
            and float(features.get("return_20d", 0.0) or 0.0) >= 0.05
        )
    )


def _learning_feature_snapshot(feature_values: dict[str, float] | None) -> dict[str, float]:
    feature_values = dict(feature_values or {})
    keys = (
        "return_5d",
        "return_20d",
        "ma_gap_5_20",
        "ma_gap_20_60",
        "distance_from_high_20",
        "volatility_20",
        "signal_confidence",
    )
    return {
        key: float(feature_values[key])
        for key in keys
        if key in feature_values and feature_values[key] is not None
    }


def _learning_failure_mode_flags(
    signal: Signal,
    prediction: LearningPrediction,
    *,
    market_regime: dict[str, Any] | None = None,
    feature_values: dict[str, float] | None = None,
) -> list[str]:
    metadata = dict(signal.metadata or {})
    source = str(metadata.get("source", "") or "").strip().lower()
    regime_key = str(
        ((market_regime or {}).get("regime_key"))
        or ((metadata.get("learning_runtime_context") or {}).get("market_regime"))
        or ""
    ).strip().lower()
    features = dict(feature_values or {})
    flags: list[str] = []
    actionable_rating = signal.rating in (_BUYISH_RATINGS | _SELLISH_RATINGS)
    if (
        actionable_rating
        and source == "fallback_rule"
        and (
            prediction.directional_success_probability < 0.55
            or prediction.expected_return < 0.012
        )
    ):
        flags.append("fallback_signal_requires_stronger_edge")

    breakout_candidate = signal.rating in _BUYISH_RATINGS and _feature_snapshot_is_breakout_candidate(features)
    if (
        breakout_candidate
        and regime_key == "high_volatility"
        and (
            prediction.directional_success_probability < 0.65
            or prediction.expected_return < 0.02
        )
    ):
        flags.append("high_volatility_breakout_suppressed")

    if (
        breakout_candidate
        and float(features.get("return_5d", 0.0) or 0.0) >= 0.05
        and float(features.get("distance_from_high_20", -1.0) or -1.0) >= -0.005
        and prediction.expected_return < 0.012
    ):
        flags.append("weak_breakout_chase_suppressed")

    return list(dict.fromkeys(flags))


def summarize_live_learning_metrics(
    experiences: Sequence[SignalExperience],
    *,
    horizon_days: int = PRIMARY_LABEL_HORIZON,
    action_scope: str = "all",
) -> dict[str, Any]:
    action_scope = str(action_scope or "all").strip().lower() or "all"
    if action_scope not in {"all", "long_only", "short_only"}:
        raise ValueError("learning action_scope must be one of: all, long_only, short_only")

    labeled = [
        item
        for item in experiences
        if _label_for_monitoring(item, horizon_days) is not None
    ]
    if not labeled:
        return {
            "action_scope": action_scope,
            "sample_count": 0,
            "actionable_count": 0,
            "ignored_actionable_count": 0,
            "buyish_count": 0,
            "sellish_count": 0,
            "hold_count": 0,
            "win_rate": None,
            "trend_capture_rate": None,
            "false_breakout_rate": None,
            "avg_forward_return": None,
            "avg_after_cost_directional_return": None,
            "avg_expected_return": None,
            "avg_max_favorable_excursion": None,
            "avg_max_adverse_excursion": None,
        }

    normalized_label_metrics = {
        id(item): _normalized_label_metrics(item, _label_for_monitoring(item, horizon_days))
        for item in labeled
    }
    actionable_candidates = [
        item
        for item in labeled
        if not _is_hold_signal(item.adjusted_signal_payload or item.signal_payload)
    ]
    actionable = [
        item
        for item in actionable_candidates
        if (
            action_scope == "all"
            or (action_scope == "long_only" and _is_buyish_signal(item.adjusted_signal_payload or item.signal_payload))
            or (action_scope == "short_only" and _is_sellish_signal(item.adjusted_signal_payload or item.signal_payload))
        )
    ]
    buyish = [
        item
        for item in actionable
        if _is_buyish_signal(item.adjusted_signal_payload or item.signal_payload)
    ]
    sellish = [
        item
        for item in actionable
        if _is_sellish_signal(item.adjusted_signal_payload or item.signal_payload)
    ]
    trend_events = [
        item
        for item in actionable
        if abs(float(normalized_label_metrics[id(item)]["after_cost_directional_return"])) >= 0.01
    ]
    breakout_signals = [
        item
        for item in buyish
        if _is_breakout_candidate(item)
    ]
    false_breakouts = [
        item
        for item in breakout_signals
        if float(normalized_label_metrics[id(item)]["after_cost_directional_return"]) <= -0.01
    ]
    return {
        "action_scope": action_scope,
        "sample_count": len(labeled),
        "actionable_count": len(actionable),
        "ignored_actionable_count": max(len(actionable_candidates) - len(actionable), 0),
        "buyish_count": len(buyish),
        "sellish_count": len(sellish),
        "hold_count": len(labeled) - len(actionable_candidates),
        "win_rate": round(
            sum(int(normalized_label_metrics[id(item)]["after_cost_directional_success"]) for item in actionable)
            / len(actionable),
            6,
        )
        if actionable
        else None,
        "trend_capture_rate": round(
            sum(int(normalized_label_metrics[id(item)]["after_cost_directional_success"]) for item in trend_events)
            / len(trend_events),
            6,
        )
        if trend_events
        else None,
        "false_breakout_rate": round(len(false_breakouts) / len(breakout_signals), 6)
        if breakout_signals
        else None,
        "avg_forward_return": round(
            sum(float(_label_for_monitoring(item, horizon_days).forward_return) for item in actionable) / len(actionable),
            6,
        )
        if actionable
        else None,
        "avg_after_cost_directional_return": round(
            sum(
                float(normalized_label_metrics[id(item)]["after_cost_directional_return"])
                for item in actionable
            )
            / len(actionable),
            6,
        )
        if actionable
        else None,
        "avg_expected_return": round(
            sum(float((item.prediction or {}).get("expected_return", 0.0) or 0.0) for item in actionable) / len(actionable),
            6,
        )
        if actionable
        else None,
        "avg_max_favorable_excursion": round(
            sum(float(_label_for_monitoring(item, horizon_days).max_favorable_excursion or 0.0) for item in actionable)
            / len(actionable),
            6,
        )
        if actionable
        else None,
        "avg_max_adverse_excursion": round(
            sum(abs(float(_label_for_monitoring(item, horizon_days).max_adverse_excursion or 0.0)) for item in actionable)
            / len(actionable),
            6,
        )
        if actionable
        else None,
    }


def _recent_experiences(
    experiences: Sequence[SignalExperience],
    *,
    recent_days: int,
) -> list[SignalExperience]:
    trade_dates = sorted({str(item.trade_date) for item in experiences if item.trade_date})
    if not trade_dates:
        return []
    reference_date = pd.Timestamp(trade_dates[-1])
    threshold = reference_date - pd.Timedelta(days=max(int(recent_days), 1))
    return [
        item
        for item in experiences
        if pd.Timestamp(item.trade_date) >= threshold
    ]


def _group_summary_by_key(
    experiences: Sequence[SignalExperience],
    *,
    key_fn,
    horizon_days: int,
    action_scope: str = "all",
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[SignalExperience]] = {}
    for item in experiences:
        groups.setdefault(str(key_fn(item)), []).append(item)
    return {
        key: summarize_live_learning_metrics(
            items,
            horizon_days=horizon_days,
            action_scope=action_scope,
        )
        for key, items in groups.items()
    }


def build_learning_alerts(
    metrics: dict[str, Any],
) -> list[dict[str, str]]:
    alerts: list[dict[str, str]] = []
    action_scope = str(metrics.get("action_scope", "all") or "all").strip().lower() or "all"
    sample_count = int(metrics.get("sample_count", 0) or 0)
    actionable_count = int(metrics.get("actionable_count", 0) or 0)
    relevant_sample_count = actionable_count if action_scope != "all" else sample_count
    if relevant_sample_count < 20:
        alerts.append(
            {
                "severity": "medium",
                "key": "insufficient_labeled_samples",
                "message": (
                    "Recent deployable-signal sample count is too low to trust live learning metrics."
                    if action_scope != "all"
                    else "Recent labeled sample count is too low to trust live learning metrics."
                ),
            }
        )
    win_rate = metrics.get("win_rate")
    if win_rate is not None and float(win_rate) < 0.45:
        alerts.append(
            {
                "severity": "high",
                "key": "low_win_rate",
                "message": "Recent directional win rate has fallen below 45%.",
            }
        )
    capture_rate = metrics.get("trend_capture_rate")
    if capture_rate is not None and float(capture_rate) < 0.4:
        alerts.append(
            {
                "severity": "medium",
                "key": "low_trend_capture",
                "message": "Recent trend capture rate is below 40%.",
            }
        )
    false_breakout_rate = metrics.get("false_breakout_rate")
    if false_breakout_rate is not None and float(false_breakout_rate) > 0.35:
        alerts.append(
            {
                "severity": "high",
                "key": "high_false_breakout_rate",
                "message": "Recent false breakout rate is above 35%.",
            }
        )
    avg_after_cost_directional_return = metrics.get("avg_after_cost_directional_return")
    if (
        avg_after_cost_directional_return is not None
        and float(avg_after_cost_directional_return) < 0.0
    ):
        alerts.append(
            {
                "severity": "high",
                "key": "negative_after_cost_return",
                "message": "Recent average after-cost directional return is negative.",
            }
        )
    return alerts


def train_meta_model(
    experiences: Sequence[SignalExperience],
    *,
    horizon_days: int = 5,
) -> TrendMetaModel:
    labeled = _labeled_for_horizon(experiences, horizon_days)
    if len(labeled) < 20:
        raise ValueError("At least 20 labeled experiences are required to train the meta model.")

    feature_rows = [item.feature_values for item in labeled]
    normalized_metrics = [
        _normalized_label_metrics(item, _target_label(item, horizon_days))
        for item in labeled
    ]
    directional_targets = [
        float(item["after_cost_directional_success"]) for item in normalized_metrics
    ]
    trend_up_targets = [float(_target_label(item, horizon_days).trend_up_label) for item in labeled]
    return_targets = [
        float(item["after_cost_directional_return"]) for item in normalized_metrics
    ]

    directional_model = _fit_linear_feature_model(
        target_name="after_cost_directional_success",
        target_kind="classification",
        rows=feature_rows,
        targets=directional_targets,
    )
    trend_up_model = _fit_linear_feature_model(
        target_name="trend_up",
        target_kind="classification",
        rows=feature_rows,
        targets=trend_up_targets,
    )
    return_model = _fit_linear_feature_model(
        target_name="after_cost_directional_return",
        target_kind="regression",
        rows=feature_rows,
        targets=return_targets,
        epochs=300,
        learning_rate=0.03,
    )
    return TrendMetaModel(
        version=LEARNING_SCHEMA_VERSION,
        trained_at_utc=_utc_now(),
        sample_count=len(labeled),
        horizon_days=horizon_days,
        directional_model=directional_model,
        trend_up_model=trend_up_model,
        return_model=return_model,
    )


def train_meta_model_bundle(
    experiences: Sequence[SignalExperience],
    *,
    horizons: Sequence[int] = DEFAULT_LABEL_HORIZONS,
    primary_horizon_days: int = PRIMARY_LABEL_HORIZON,
    validation_fraction: float = 0.2,
    model_role: str = "challenger",
) -> TrendMetaModelBundle:
    unique_horizons = [int(item) for item in dict.fromkeys(horizons)]
    labeled_any = [item for item in experiences if item.labels_by_horizon or item.label is not None]
    if len(labeled_any) < 20:
        raise ValueError("At least 20 labeled experiences are required to train the meta model bundle.")

    train_set, validation_set = _split_temporal_train_validation(
        labeled_any,
        validation_fraction=validation_fraction,
    )
    models_by_horizon: dict[str, TrendMetaModel] = {}
    validation_per_horizon: dict[str, dict[str, float]] = {}
    available_horizons: list[int] = []

    for horizon in unique_horizons:
        horizon_train = _labeled_for_horizon(train_set, horizon)
        horizon_validation = _labeled_for_horizon(validation_set, horizon)
        if len(horizon_train) < 20:
            continue
        model = train_meta_model(horizon_train, horizon_days=horizon)
        models_by_horizon[str(horizon)] = model
        available_horizons.append(horizon)
        validation_per_horizon[str(horizon)] = _evaluate_trend_meta_model(
            model,
            horizon_validation or horizon_train,
            horizon_days=horizon,
        )

    if not models_by_horizon:
        raise ValueError("No horizon had enough labeled samples to train a model bundle.")

    if int(primary_horizon_days) not in available_horizons:
        primary_horizon_days = min(
            available_horizons,
            key=lambda item: abs(int(item) - int(primary_horizon_days)),
        )

    score_values = [
        float(metrics.get("score", float("-inf")))
        for metrics in validation_per_horizon.values()
        if metrics.get("sample_count", 0.0) > 0
    ]
    validation_summary = {
        "score": round(sum(score_values) / len(score_values), 6) if score_values else float("-inf"),
        "per_horizon": validation_per_horizon,
        "validation_fraction": float(validation_fraction),
    }

    return TrendMetaModelBundle(
        version=LEARNING_SCHEMA_VERSION,
        trained_at_utc=_utc_now(),
        sample_count=len(labeled_any),
        primary_horizon_days=int(primary_horizon_days),
        horizons=available_horizons,
        models_by_horizon=models_by_horizon,
        validation_summary=validation_summary,
        model_role=model_role,
    )


def train_regime_aware_meta_model(
    experiences: Sequence[SignalExperience],
    *,
    horizons: Sequence[int] = DEFAULT_LABEL_HORIZONS,
    primary_horizon_days: int = PRIMARY_LABEL_HORIZON,
    validation_fraction: float = 0.2,
    min_samples_per_regime: int = 20,
    model_role: str = "challenger",
) -> RegimeAwareMetaModel:
    labeled_any = [item for item in experiences if item.labels_by_horizon or item.label is not None]
    if len(labeled_any) < 20:
        raise ValueError("At least 20 labeled experiences are required to train the regime-aware model.")

    regimes: dict[str, list[SignalExperience]] = {"all": list(labeled_any)}
    for item in labeled_any:
        regime_key = str((item.context or {}).get("market_regime", "") or "").strip().lower()
        if regime_key:
            regimes.setdefault(regime_key, []).append(item)

    bundles_by_regime: dict[str, TrendMetaModelBundle] = {}
    validation_summary: dict[str, Any] = {"per_regime": {}}
    score_values: list[float] = []
    total_sample_count = len(labeled_any)
    available_horizons: set[int] = set()

    for regime_key, subset in regimes.items():
        if len(subset) < min_samples_per_regime:
            continue
        bundle = train_meta_model_bundle(
            subset,
            horizons=horizons,
            primary_horizon_days=primary_horizon_days,
            validation_fraction=validation_fraction,
            model_role=model_role,
        )
        bundles_by_regime[regime_key] = bundle
        available_horizons.update(bundle.horizons)
        metrics = dict(bundle.validation_summary)
        metrics["sample_count"] = len(subset)
        validation_summary["per_regime"][regime_key] = metrics
        if metrics.get("score") is not None:
            score_values.append(float(metrics["score"]))

    if "all" not in bundles_by_regime:
        raise ValueError("Unable to train baseline all-regime model.")

    validation_summary["score"] = (
        round(sum(score_values) / len(score_values), 6) if score_values else float("-inf")
    )
    return RegimeAwareMetaModel(
        version=LEARNING_SCHEMA_VERSION,
        trained_at_utc=_utc_now(),
        sample_count=total_sample_count,
        primary_horizon_days=int(primary_horizon_days),
        horizons=sorted(available_horizons or bundles_by_regime["all"].horizons),
        bundles_by_regime=bundles_by_regime,
        validation_summary=validation_summary,
        model_role=model_role,
    )


def load_meta_model(path: str | Path) -> RegimeAwareMetaModel | None:
    path_obj = Path(path)
    if not path_obj.exists():
        return None
    payload = json.loads(path_obj.read_text(encoding="utf-8"))
    if "bundles_by_regime" in payload:
        return RegimeAwareMetaModel.from_dict(payload)
    if "models_by_horizon" in payload:
        bundle = TrendMetaModelBundle.from_dict(payload)
        return RegimeAwareMetaModel(
            version=bundle.version,
            trained_at_utc=bundle.trained_at_utc,
            sample_count=bundle.sample_count,
            primary_horizon_days=bundle.primary_horizon_days,
            horizons=list(bundle.horizons),
            bundles_by_regime={"all": bundle},
            validation_summary=dict(bundle.validation_summary),
            model_role=bundle.model_role,
        )
    single = TrendMetaModel.from_dict(payload)
    bundle = TrendMetaModelBundle(
        version=single.version,
        trained_at_utc=single.trained_at_utc,
        sample_count=single.sample_count,
        primary_horizon_days=single.horizon_days,
        horizons=[single.horizon_days],
        models_by_horizon={str(single.horizon_days): single},
        validation_summary={},
        model_role="champion",
    )
    return RegimeAwareMetaModel(
        version=bundle.version,
        trained_at_utc=bundle.trained_at_utc,
        sample_count=bundle.sample_count,
        primary_horizon_days=bundle.primary_horizon_days,
        horizons=list(bundle.horizons),
        bundles_by_regime={"all": bundle},
        validation_summary=dict(bundle.validation_summary),
        model_role="champion",
    )


def safe_load_meta_model(path: str | Path) -> tuple[RegimeAwareMetaModel | None, str | None]:
    try:
        return load_meta_model(path), None
    except Exception as exc:
        return None, str(exc)


def apply_meta_overlay_to_signal(
    signal: Signal,
    prediction: LearningPrediction | None,
    *,
    market_regime: dict[str, Any] | None = None,
    feature_values: dict[str, float] | None = None,
) -> Signal:
    metadata = dict(signal.metadata)
    metadata["learning_overlay"] = {
        "applied": prediction is not None,
        "original_rating": signal.rating.value,
        "original_entry_timing": signal.entry_timing.value,
        "original_target_weight_hint": signal.target_weight_hint,
        "original_confidence": float(signal.confidence),
    }
    runtime_context = dict(metadata.get("learning_runtime_context", {}) or {})
    if market_regime is not None:
        runtime_context["market_regime"] = (market_regime or {}).get("regime_key")
        runtime_context["market_regime_details"] = dict(market_regime or {})
    feature_snapshot = _learning_feature_snapshot(feature_values)
    if feature_snapshot:
        runtime_context["feature_snapshot"] = feature_snapshot
    if runtime_context:
        metadata["learning_runtime_context"] = runtime_context

    if prediction is None:
        return Signal(
            ticker=signal.ticker,
            rating=signal.rating,
            confidence=signal.confidence,
            entry_timing=signal.entry_timing,
            target_weight_hint=signal.target_weight_hint,
            holding_horizon_days=signal.holding_horizon_days,
            stop_loss_pct=signal.stop_loss_pct,
            take_profit_pct=signal.take_profit_pct,
            thesis=signal.thesis,
            metadata=metadata,
        )

    metadata["learning_prediction"] = prediction.to_dict()
    notes: list[str] = []
    rating = signal.rating
    entry_timing = signal.entry_timing
    target_weight_hint = signal.target_weight_hint
    holding_horizon_days = signal.holding_horizon_days
    stop_loss_pct = signal.stop_loss_pct
    take_profit_pct = signal.take_profit_pct
    adaptive_candidate_context = dict(metadata.get("adaptive_candidate_context", {}) or {})
    flat_context_probe = dict(metadata.get("flat_context_probe", {}) or {})
    confidence = max(0.0, min((signal.confidence * 0.55) + (prediction.directional_success_probability * 0.45), 1.0))
    horizon_predictions = {
        int(horizon): LearningPrediction.from_dict(payload)
        for horizon, payload in dict(prediction.horizon_predictions or {}).items()
    }
    if horizon_predictions:
        strongest_horizon = max(
            horizon_predictions,
            key=lambda horizon: (
                horizon_predictions[horizon].directional_success_probability
                * abs(horizon_predictions[horizon].expected_return)
            ),
        )
        strongest_prediction = horizon_predictions[strongest_horizon]
        if strongest_prediction.directional_success_probability >= 0.58:
            holding_horizon_days = max(int(holding_horizon_days or 0), int(strongest_horizon))
        elif strongest_prediction.directional_success_probability <= 0.4:
            holding_horizon_days = min(
                int(holding_horizon_days or strongest_horizon),
                int(strongest_horizon),
            )
        if stop_loss_pct is None:
            stop_loss_pct = 0.06 if strongest_prediction.directional_success_probability >= 0.6 else 0.04
        else:
            stop_loss_pct = max(
                0.02,
                min(
                    0.15,
                    stop_loss_pct * (1.1 if strongest_prediction.directional_success_probability >= 0.65 else 0.9),
                ),
            )
        if take_profit_pct is None and strongest_prediction.expected_return > 0:
            take_profit_pct = max(0.05, min(0.25, strongest_prediction.expected_return * 1.8))

    suppressor_flags = _learning_failure_mode_flags(
        signal,
        prediction,
        market_regime=market_regime,
        feature_values=feature_values,
    )

    if suppressor_flags:
        rating = SignalRating.HOLD
        entry_timing = EntryTiming.NO_ACTION
        target_weight_hint = None
        confidence = min(confidence, 0.45)
        notes.extend(suppressor_flags)
    elif signal.rating in _BUYISH_RATINGS:
        scale = max(0.45, min(1.25, 0.55 + prediction.directional_success_probability))
        scale *= max(0.75, min(1.2, 1.0 + (prediction.expected_return * 3.0)))
        if target_weight_hint is not None:
            target_weight_hint = max(0.0, min(1.0, target_weight_hint * scale))
        if (
            prediction.directional_success_probability < 0.35
            and prediction.expected_return < -0.01
        ):
            rating = SignalRating.HOLD
            entry_timing = EntryTiming.NO_ACTION
            target_weight_hint = None
            confidence = min(confidence, 0.5)
            notes.append("downgraded_to_hold_by_learning")
        adaptive_long_expected_return = _safe_float(
            adaptive_candidate_context.get("long_expected_return"),
            default=0.0,
        )
        if (
            bool(adaptive_candidate_context.get("used"))
            and bool(adaptive_candidate_context.get("selected_external"))
            and adaptive_long_expected_return > 0.0
            and float(prediction.expected_return) > 0.0
        ):
            confidence = max(confidence, float(signal.confidence))
            notes.append("adaptive_external_confidence_floor_applied")
    elif signal.rating in _SELLISH_RATINGS:
        scale = max(0.45, min(1.25, 0.55 + prediction.directional_success_probability))
        scale *= max(0.75, min(1.2, 1.0 + (prediction.expected_return * 3.0)))
        if target_weight_hint is not None:
            target_weight_hint = max(0.0, min(1.0, target_weight_hint * scale))
        if (
            prediction.directional_success_probability < 0.35
            and prediction.expected_return < -0.005
        ):
            rating = SignalRating.HOLD
            entry_timing = EntryTiming.NO_ACTION
            target_weight_hint = None
            confidence = min(confidence, 0.5)
            notes.append("sell_downgraded_to_hold_by_learning")

    if (
        rating in _BUYISH_RATINGS
        and bool(flat_context_probe.get("used"))
        and float(signal.target_weight_hint or 0.0) <= 0.02
        and not suppressor_flags
    ):
        probe_floor = min(max(float(signal.confidence or 0.0), 0.0), 0.60)
        if confidence < probe_floor:
            confidence = probe_floor
            notes.append("flat_context_probe_confidence_floor_applied")

    rating, confidence, entry_timing, target_weight_hint = _canonicalize_overlay_signal(
        rating=rating,
        confidence=confidence,
        entry_timing=entry_timing,
        target_weight_hint=target_weight_hint,
        notes=notes,
    )

    metadata["learning_overlay"] = {
        "applied": True,
        "failure_mode_suppressed": bool(suppressor_flags),
        "suppressor_flags": list(suppressor_flags),
        "original_rating": signal.rating.value,
        "original_entry_timing": signal.entry_timing.value,
        "original_target_weight_hint": signal.target_weight_hint,
        "original_confidence": float(signal.confidence),
        "adjusted_confidence": round(confidence, 6),
        "adjusted_holding_horizon_days": holding_horizon_days,
        "adjusted_stop_loss_pct": stop_loss_pct,
        "adjusted_take_profit_pct": take_profit_pct,
        "notes": notes,
    }
    if notes:
        metadata["learning_prediction"]["notes"] = list(
            dict.fromkeys([*prediction.notes, *notes])
        )

    return Signal(
        ticker=signal.ticker,
        rating=rating,
        confidence=round(confidence, 6),
        entry_timing=entry_timing,
        target_weight_hint=target_weight_hint,
        holding_horizon_days=holding_horizon_days,
        stop_loss_pct=stop_loss_pct,
        take_profit_pct=take_profit_pct,
        thesis=signal.thesis,
        metadata=metadata,
    )


def backfill_experience_labels(
    *,
    store: ExperienceStore,
    provider,
    horizon_days: int | Sequence[int] = DEFAULT_LABEL_HORIZONS,
) -> dict[str, int]:
    requested_horizons = (
        [int(horizon_days)]
        if isinstance(horizon_days, int)
        else [int(item) for item in horizon_days]
    )
    labeled_count = 0
    partial_count = 0
    skipped_count = 0
    for experience in store.load_unlabeled():
        labels_by_horizon = dict(experience.labels_by_horizon)
        if experience.label is not None:
            labels_by_horizon.setdefault(int(experience.label.horizon_days), experience.label)
        updated = False
        missing_horizons = [
            int(horizon)
            for horizon in requested_horizons
            if int(horizon) not in labels_by_horizon
        ]
        if not missing_horizons:
            if experience.id is not None:
                store.update_labels(
                    experience.id,
                    labels_by_horizon=labels_by_horizon,
                    required_horizons=requested_horizons,
                )
                labeled_count += 1
            continue
        try:
            for horizon in missing_horizons:
                labels_by_horizon[horizon] = label_signal_experience(
                    experience,
                    provider=provider,
                    horizon_days=horizon,
                )
                updated = True
        except Exception:
            if not updated:
                skipped_count += 1
                continue
        if experience.id is None:
            skipped_count += 1
            continue
        store.update_labels(
            experience.id,
            labels_by_horizon=labels_by_horizon,
            required_horizons=requested_horizons,
        )
        if all(int(horizon) in labels_by_horizon for horizon in requested_horizons):
            labeled_count += 1
        else:
            partial_count += 1
    return {
        "labeled_count": labeled_count,
        "partial_count": partial_count,
        "skipped_count": skipped_count,
    }


def build_meta_model_from_store(
    *,
    store: ExperienceStore,
    model_path: str | Path,
    challenger_model_path: str | Path | None = None,
    minimum_sample_count: int = 20,
    horizon_days: int | Sequence[int] = DEFAULT_LABEL_HORIZONS,
) -> dict[str, Any]:
    labeled = store.load_labeled()
    if len(labeled) < minimum_sample_count:
        return {
            "status": "insufficient_samples",
            "sample_count": len(labeled),
            "minimum_sample_count": minimum_sample_count,
            "model_path": str(model_path),
        }

    requested_horizons = (
        [int(horizon_days)]
        if isinstance(horizon_days, int)
        else [int(item) for item in horizon_days]
    )
    challenger_bundle = train_regime_aware_meta_model(
        labeled,
        horizons=requested_horizons,
        primary_horizon_days=PRIMARY_LABEL_HORIZON,
        model_role="challenger",
    )
    challenger_target = Path(challenger_model_path or default_challenger_meta_model_path())
    challenger_bundle.write_json(challenger_target)
    existing_bundle = load_meta_model(model_path)
    champion_score_before = None if existing_bundle is None else existing_bundle.composite_validation_score()
    challenger_score = challenger_bundle.composite_validation_score()
    promoted_regimes: list[str] = []
    retained_regimes: list[str] = []
    existing_regime_metrics = (
        {}
        if existing_bundle is None
        else dict((existing_bundle.validation_summary or {}).get("per_regime", {}) or {})
    )
    challenger_regime_metrics = dict(
        (challenger_bundle.validation_summary or {}).get("per_regime", {}) or {}
    )
    final_bundles = {} if existing_bundle is None else dict(existing_bundle.bundles_by_regime)
    final_regime_metrics = {} if existing_bundle is None else dict(existing_regime_metrics)

    for regime_key, challenger_regime_bundle in challenger_bundle.bundles_by_regime.items():
        challenger_metric = dict(challenger_regime_metrics.get(regime_key, {}) or {})
        challenger_regime_score = float(challenger_metric.get("score", float("-inf")))
        champion_metric = dict(existing_regime_metrics.get(regime_key, {}) or {})
        champion_regime_score = float(champion_metric.get("score", float("-inf")))
        if existing_bundle is None or regime_key not in final_bundles or challenger_regime_score > champion_regime_score:
            final_bundles[regime_key] = challenger_regime_bundle
            final_regime_metrics[regime_key] = challenger_metric
            promoted_regimes.append(regime_key)
        else:
            retained_regimes.append(regime_key)

    final_score_values = [
        float(metrics.get("score", float("-inf")))
        for metrics in final_regime_metrics.values()
        if metrics.get("score") is not None
    ]
    final_validation_summary = {
        "score": round(sum(final_score_values) / len(final_score_values), 6)
        if final_score_values
        else float("-inf"),
        "per_regime": final_regime_metrics,
    }
    promoted = bool(promoted_regimes)
    final_bundle = RegimeAwareMetaModel(
        version=challenger_bundle.version,
        trained_at_utc=challenger_bundle.trained_at_utc,
        sample_count=max(
            challenger_bundle.sample_count,
            0 if existing_bundle is None else existing_bundle.sample_count,
        ),
        primary_horizon_days=challenger_bundle.primary_horizon_days,
        horizons=sorted(
            {
                *challenger_bundle.horizons,
                *([] if existing_bundle is None else existing_bundle.horizons),
            }
        ),
        bundles_by_regime=final_bundles,
        validation_summary=final_validation_summary,
        model_role="champion",
    )
    if promoted:
        final_bundle.write_json(model_path)
    return {
        "status": "trained_and_promoted" if promoted else "trained_candidate_only",
        "sample_count": len(labeled),
        "minimum_sample_count": minimum_sample_count,
        "model_path": str(Path(model_path).resolve()),
        "challenger_model_path": str(challenger_target.resolve()),
        "promoted": promoted,
        "promoted_regimes": promoted_regimes,
        "retained_regimes": retained_regimes,
        "champion_score_before": champion_score_before,
        "challenger_score": challenger_score,
        "training_metrics": dict(final_bundle.validation_summary),
    }


def build_learning_monitor_payload(
    *,
    experience_db_path: str | Path | None = None,
    meta_model_path: str | Path | None = None,
    challenger_model_path: str | Path | None = None,
    batch_summary_path: str | Path | None = None,
    run_tag_filter: str | None = None,
    action_scope: str = "all",
) -> dict[str, Any]:
    action_scope = str(action_scope or "all").strip().lower() or "all"
    if action_scope not in {"all", "long_only", "short_only"}:
        raise ValueError("learning action_scope must be one of: all, long_only, short_only")
    experience_path = Path(
        experience_db_path or default_experience_db_path()
    )
    champion_path = Path(meta_model_path or default_meta_model_path())
    challenger_path = Path(
        challenger_model_path or default_challenger_meta_model_path()
    )
    store = ExperienceStore(str(experience_path))
    champion, champion_load_error = safe_load_meta_model(champion_path)
    challenger, challenger_load_error = safe_load_meta_model(challenger_path)
    full_summary = store.summary()
    resolved_run_tag_filter = (
        str(Path(batch_summary_path).resolve().parent)
        if batch_summary_path is not None
        else (None if not run_tag_filter else str(run_tag_filter))
    )
    primary_horizon = (
        challenger.primary_horizon_days
        if challenger is not None
        else (
            champion.primary_horizon_days
            if champion is not None
            else PRIMARY_LABEL_HORIZON
        )
    )
    labeled_experiences = store.load_labeled()
    unlabeled_experiences = store.load_unlabeled()
    if resolved_run_tag_filter:
        labeled_experiences = [
            item for item in labeled_experiences if str(item.run_tag) == resolved_run_tag_filter
        ]
        unlabeled_experiences = [
            item for item in unlabeled_experiences if str(item.run_tag) == resolved_run_tag_filter
        ]
        summary = {
            "total_experiences": len(labeled_experiences) + len(unlabeled_experiences),
            "labeled_experiences": len(labeled_experiences),
            "pending_experiences": len(unlabeled_experiences),
        }
    else:
        summary = full_summary
    recent_labeled = _recent_experiences(labeled_experiences, recent_days=30)
    overall_metrics = summarize_live_learning_metrics(
        labeled_experiences,
        horizon_days=primary_horizon,
        action_scope=action_scope,
    )
    recent_metrics = summarize_live_learning_metrics(
        recent_labeled,
        horizon_days=primary_horizon,
        action_scope=action_scope,
    )
    return {
        "experience_db_path": str(experience_path.resolve()),
        "meta_model_path": str(champion_path.resolve()),
        "challenger_meta_model_path": str(challenger_path.resolve()),
        "experience_summary": summary,
        "full_experience_summary": full_summary,
        "run_tag_filter": resolved_run_tag_filter,
        "primary_horizon_days": primary_horizon,
        "action_scope": action_scope,
        "champion_load_error": champion_load_error,
        "challenger_load_error": challenger_load_error,
        "online_metrics": {
            "overall": overall_metrics,
            "recent_30d": recent_metrics,
            "by_channel": _group_summary_by_key(
                recent_labeled,
                key_fn=lambda item: item.channel,
                horizon_days=primary_horizon,
                action_scope=action_scope,
            ),
            "by_regime": _group_summary_by_key(
                recent_labeled,
                key_fn=lambda item: (item.context or {}).get("market_regime", "unknown"),
                horizon_days=primary_horizon,
                action_scope=action_scope,
            ),
            "alerts": build_learning_alerts(recent_metrics),
        },
        "champion": (
            None
            if champion is None
            else {
                "sample_count": champion.sample_count,
                "horizons": list(champion.horizons),
                "primary_horizon_days": champion.primary_horizon_days,
                "validation_summary": dict(champion.validation_summary),
                "available_regimes": sorted(champion.bundles_by_regime.keys()),
            }
        ),
        "challenger": (
            None
            if challenger is None
            else {
                "sample_count": challenger.sample_count,
                "horizons": list(challenger.horizons),
                "primary_horizon_days": challenger.primary_horizon_days,
                "validation_summary": dict(challenger.validation_summary),
                "available_regimes": sorted(challenger.bundles_by_regime.keys()),
            }
        ),
    }
