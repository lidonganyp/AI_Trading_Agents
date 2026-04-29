from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Sequence

from tradingagents.backtest import ParameterSweepResult

_ALLOWED_GRAPH_MODES = {"full", "compressed", "minimal", "direct"}
_DEFAULT_ANALYSTS = ["market", "social", "news", "fundamentals"]


def normalize_graph_mode(value: str | bool | None) -> str:
    if isinstance(value, bool):
        return "compressed" if value else "full"

    lowered = str(value or "").strip().lower()
    mapping = {
        "": "full",
        "0": "full",
        "false": "full",
        "full": "full",
        "1": "compressed",
        "true": "compressed",
        "yes": "compressed",
        "fast": "compressed",
        "compressed": "compressed",
        "minimal": "minimal",
        "direct": "direct",
    }
    if lowered not in mapping:
        raise ValueError(
            "graph_mode must be one of: full, compressed, minimal, direct"
        )
    return mapping[lowered]


def _normalize_analysts(raw: Sequence[str] | None) -> list[str]:
    analysts = [str(item).strip().lower() for item in (raw or []) if str(item).strip()]
    deduped = list(dict.fromkeys(analysts))
    if not deduped:
        raise ValueError("selected_analysts must contain at least one analyst.")
    return deduped


@dataclass(frozen=True)
class StrategyProfile:
    name: str
    selected_analysts: list[str]
    graph_mode: str = "compressed"
    max_positions: int = 10
    max_position_weight: float = 0.15
    total_long_exposure: float = 1.0
    min_confidence: float = 0.55
    min_rebalance_weight_delta: float = 0.01
    probe_min_rebalance_weight_delta: float = 0.01
    flat_context_probe_target_weight_floor: float = 0.02
    strong_flat_context_probe_target_weight_floor: float = 0.02
    enable_selective_hold_upgrade: bool = False
    selective_hold_upgrade_target_weight: float = 0.03
    enable_selective_source_long_promotion: bool = False
    selective_source_long_promotion_target_weight: float = 0.03
    enable_native_long_quality_veto: bool = False
    native_long_quality_veto_prediction_expected_return_max: float = 0.02
    native_long_quality_veto_long_expected_return_max: float = 0.01
    native_long_quality_veto_long_h10_expected_return_max: float = 0.01
    native_long_quality_veto_short_h10_expected_return_max: float = 0.01
    native_long_quality_veto_prediction_probability_max: float = 0.2
    native_long_quality_veto_flat_long_probability_max: float = 0.3
    native_long_quality_veto_flat_probability_edge_max: float = 0.03
    native_long_quality_veto_flat_expected_return_edge_max: float = 0.03
    native_long_quality_veto_flat_short_h10_edge_max: float = 0.045
    enable_native_long_quality_tier_veto: bool = False
    enable_bear_buyish_density_quota: bool = False
    bear_buyish_daily_quota: int = 5
    bear_buyish_selected_external_quota: int = 1
    bear_buyish_flat_probe_quota: int = 1
    bear_buyish_native_quota: int = 3
    enable_hold_pilot_positions: bool = False
    hold_pilot_target_weight: float = 0.04
    hold_pilot_probability_threshold: float = 0.15
    hold_pilot_expected_return_threshold: float = 0.005
    hold_pilot_confidence_relaxation: float = 0.12
    enable_buyish_confidence_relief: bool = True
    buyish_confidence_relief_weight_cap: float = 0.04
    buyish_confidence_relief_threshold: float = 0.12
    buyish_confidence_relief_probability_threshold: float = 0.25
    buyish_confidence_relief_expected_return_threshold: float = 0.005
    buyish_confidence_relief_min_net_edge: float = 0.002
    enable_single_name_short_probe: bool = False
    total_short_exposure: float = 0.06
    max_short_positions: int = 2
    max_short_probe_weight: float = 0.03
    short_probe_probability_threshold: float = 0.65
    short_probe_expected_return_threshold: float = 0.015
    short_probe_confidence_floor: float = 0.55
    short_probe_min_net_edge: float = 0.003
    adaptive_universe: bool = False
    adaptive_universe_target_size: int = 6
    adaptive_universe_file: str = ""
    notes: str = ""
    source: str = ""
    promotion_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", str(self.name).strip())
        object.__setattr__(self, "selected_analysts", _normalize_analysts(self.selected_analysts))
        object.__setattr__(self, "graph_mode", normalize_graph_mode(self.graph_mode))
        object.__setattr__(self, "adaptive_universe", bool(self.adaptive_universe))
        object.__setattr__(self, "adaptive_universe_target_size", int(self.adaptive_universe_target_size))
        object.__setattr__(self, "adaptive_universe_file", str(self.adaptive_universe_file or "").strip())
        object.__setattr__(self, "notes", str(self.notes or "").strip())
        object.__setattr__(self, "source", str(self.source or "").strip())
        object.__setattr__(self, "promotion_metadata", dict(self.promotion_metadata or {}))

        if not self.name:
            raise ValueError("Strategy profile name must be non-empty.")
        if self.max_positions <= 0:
            raise ValueError("max_positions must be positive.")
        if not 0 < self.max_position_weight <= 1:
            raise ValueError("max_position_weight must be between 0 and 1.")
        if not 0 < self.total_long_exposure <= 1:
            raise ValueError("total_long_exposure must be between 0 and 1.")
        if not 0 <= self.min_confidence <= 1:
            raise ValueError("min_confidence must be between 0 and 1.")
        if not 0 <= self.total_short_exposure <= 1:
            raise ValueError("total_short_exposure must be between 0 and 1.")
        if self.max_short_positions <= 0:
            raise ValueError("max_short_positions must be positive.")
        if not 0 < self.max_short_probe_weight <= 1:
            raise ValueError("max_short_probe_weight must be between 0 and 1.")
        if self.min_rebalance_weight_delta < 0:
            raise ValueError("min_rebalance_weight_delta must be non-negative.")
        if self.probe_min_rebalance_weight_delta < 0:
            raise ValueError("probe_min_rebalance_weight_delta must be non-negative.")
        if not 0 < self.flat_context_probe_target_weight_floor <= 1:
            raise ValueError("flat_context_probe_target_weight_floor must be between 0 and 1.")
        if not 0 < self.strong_flat_context_probe_target_weight_floor <= 1:
            raise ValueError("strong_flat_context_probe_target_weight_floor must be between 0 and 1.")
        if not 0 < self.selective_hold_upgrade_target_weight <= 1:
            raise ValueError("selective_hold_upgrade_target_weight must be between 0 and 1.")
        if not 0 < self.selective_source_long_promotion_target_weight <= 1:
            raise ValueError("selective_source_long_promotion_target_weight must be between 0 and 1.")
        if not 0 < self.hold_pilot_target_weight <= 1:
            raise ValueError("hold_pilot_target_weight must be between 0 and 1.")
        if not 0 <= self.hold_pilot_probability_threshold <= 1:
            raise ValueError("hold_pilot_probability_threshold must be between 0 and 1.")
        if self.hold_pilot_expected_return_threshold < 0:
            raise ValueError("hold_pilot_expected_return_threshold must be non-negative.")
        if not 0 <= self.hold_pilot_confidence_relaxation <= 1:
            raise ValueError("hold_pilot_confidence_relaxation must be between 0 and 1.")
        if not 0 < self.buyish_confidence_relief_weight_cap <= 1:
            raise ValueError("buyish_confidence_relief_weight_cap must be between 0 and 1.")
        if not 0 <= self.buyish_confidence_relief_threshold <= 1:
            raise ValueError("buyish_confidence_relief_threshold must be between 0 and 1.")
        if not 0 <= self.buyish_confidence_relief_probability_threshold <= 1:
            raise ValueError("buyish_confidence_relief_probability_threshold must be between 0 and 1.")
        if self.buyish_confidence_relief_expected_return_threshold < 0:
            raise ValueError("buyish_confidence_relief_expected_return_threshold must be non-negative.")
        if self.buyish_confidence_relief_min_net_edge < 0:
            raise ValueError("buyish_confidence_relief_min_net_edge must be non-negative.")
        if self.bear_buyish_daily_quota <= 0:
            raise ValueError("bear_buyish_daily_quota must be positive.")
        if self.bear_buyish_selected_external_quota < 0:
            raise ValueError("bear_buyish_selected_external_quota must be non-negative.")
        if self.bear_buyish_flat_probe_quota < 0:
            raise ValueError("bear_buyish_flat_probe_quota must be non-negative.")
        if self.bear_buyish_native_quota < 0:
            raise ValueError("bear_buyish_native_quota must be non-negative.")
        if self.adaptive_universe_target_size <= 0:
            raise ValueError("adaptive_universe_target_size must be positive.")

    @property
    def fast_mode(self) -> bool | str:
        return False if self.graph_mode == "full" else self.graph_mode

    def allocator_kwargs(self) -> dict[str, float | int]:
        return {
            "max_positions": int(self.max_positions),
            "max_position_weight": float(self.max_position_weight),
            "total_long_exposure": float(self.total_long_exposure),
            "min_confidence": float(self.min_confidence),
            "min_rebalance_weight_delta": float(self.min_rebalance_weight_delta),
            "probe_min_rebalance_weight_delta": float(self.probe_min_rebalance_weight_delta),
            "flat_context_probe_target_weight_floor": float(self.flat_context_probe_target_weight_floor),
            "strong_flat_context_probe_target_weight_floor": float(self.strong_flat_context_probe_target_weight_floor),
            "enable_selective_hold_upgrade": bool(self.enable_selective_hold_upgrade),
            "selective_hold_upgrade_target_weight": float(self.selective_hold_upgrade_target_weight),
            "enable_selective_source_long_promotion": bool(self.enable_selective_source_long_promotion),
            "selective_source_long_promotion_target_weight": float(self.selective_source_long_promotion_target_weight),
            "enable_native_long_quality_veto": bool(self.enable_native_long_quality_veto),
            "native_long_quality_veto_prediction_expected_return_max": float(self.native_long_quality_veto_prediction_expected_return_max),
            "native_long_quality_veto_long_expected_return_max": float(self.native_long_quality_veto_long_expected_return_max),
            "native_long_quality_veto_long_h10_expected_return_max": float(self.native_long_quality_veto_long_h10_expected_return_max),
            "native_long_quality_veto_short_h10_expected_return_max": float(self.native_long_quality_veto_short_h10_expected_return_max),
            "native_long_quality_veto_prediction_probability_max": float(self.native_long_quality_veto_prediction_probability_max),
            "native_long_quality_veto_flat_long_probability_max": float(
                self.native_long_quality_veto_flat_long_probability_max
            ),
            "native_long_quality_veto_flat_probability_edge_max": float(
                self.native_long_quality_veto_flat_probability_edge_max
            ),
            "native_long_quality_veto_flat_expected_return_edge_max": float(
                self.native_long_quality_veto_flat_expected_return_edge_max
            ),
            "native_long_quality_veto_flat_short_h10_edge_max": float(
                self.native_long_quality_veto_flat_short_h10_edge_max
            ),
            "enable_native_long_quality_tier_veto": bool(self.enable_native_long_quality_tier_veto),
            "enable_bear_buyish_density_quota": bool(self.enable_bear_buyish_density_quota),
            "bear_buyish_daily_quota": int(self.bear_buyish_daily_quota),
            "bear_buyish_selected_external_quota": int(self.bear_buyish_selected_external_quota),
            "bear_buyish_flat_probe_quota": int(self.bear_buyish_flat_probe_quota),
            "bear_buyish_native_quota": int(self.bear_buyish_native_quota),
            "enable_hold_pilot_positions": bool(self.enable_hold_pilot_positions),
            "hold_pilot_target_weight": float(self.hold_pilot_target_weight),
            "hold_pilot_probability_threshold": float(self.hold_pilot_probability_threshold),
            "hold_pilot_expected_return_threshold": float(self.hold_pilot_expected_return_threshold),
            "hold_pilot_confidence_relaxation": float(self.hold_pilot_confidence_relaxation),
            "enable_buyish_confidence_relief": bool(self.enable_buyish_confidence_relief),
            "buyish_confidence_relief_weight_cap": float(self.buyish_confidence_relief_weight_cap),
            "buyish_confidence_relief_threshold": float(self.buyish_confidence_relief_threshold),
            "buyish_confidence_relief_probability_threshold": float(self.buyish_confidence_relief_probability_threshold),
            "buyish_confidence_relief_expected_return_threshold": float(self.buyish_confidence_relief_expected_return_threshold),
            "buyish_confidence_relief_min_net_edge": float(self.buyish_confidence_relief_min_net_edge),
            "enable_single_name_short_probe": bool(self.enable_single_name_short_probe),
            "total_short_exposure": float(self.total_short_exposure),
            "max_short_positions": int(self.max_short_positions),
            "max_short_probe_weight": float(self.max_short_probe_weight),
            "short_probe_probability_threshold": float(self.short_probe_probability_threshold),
            "short_probe_expected_return_threshold": float(self.short_probe_expected_return_threshold),
            "short_probe_confidence_floor": float(self.short_probe_confidence_floor),
            "short_probe_min_net_edge": float(self.short_probe_min_net_edge),
        }

    def candidate_params(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "selected_analysts": list(self.selected_analysts),
            "graph_mode": self.graph_mode,
            "adaptive_universe": bool(self.adaptive_universe),
            "adaptive_universe_target_size": int(self.adaptive_universe_target_size),
            "adaptive_universe_file": self.adaptive_universe_file,
            **self.allocator_kwargs(),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "StrategyProfile":
        return cls(
            name=str(payload.get("name", "")).strip(),
            selected_analysts=list(payload.get("selected_analysts", []) or []),
            graph_mode=payload.get("graph_mode", "compressed"),
            max_positions=int(payload.get("max_positions", 10)),
            max_position_weight=float(payload.get("max_position_weight", 0.15)),
            total_long_exposure=float(payload.get("total_long_exposure", 1.0)),
            min_confidence=float(payload.get("min_confidence", 0.55)),
            min_rebalance_weight_delta=float(
                payload.get("min_rebalance_weight_delta", 0.01)
            ),
            probe_min_rebalance_weight_delta=float(
                payload.get("probe_min_rebalance_weight_delta", 0.01)
            ),
            flat_context_probe_target_weight_floor=float(
                payload.get("flat_context_probe_target_weight_floor", 0.02)
            ),
            strong_flat_context_probe_target_weight_floor=float(
                payload.get("strong_flat_context_probe_target_weight_floor", 0.02)
            ),
            enable_selective_hold_upgrade=bool(payload.get("enable_selective_hold_upgrade", False)),
            selective_hold_upgrade_target_weight=float(
                payload.get("selective_hold_upgrade_target_weight", 0.03)
            ),
            enable_selective_source_long_promotion=bool(
                payload.get("enable_selective_source_long_promotion", False)
            ),
            selective_source_long_promotion_target_weight=float(
                payload.get("selective_source_long_promotion_target_weight", 0.03)
            ),
            enable_native_long_quality_veto=bool(
                payload.get("enable_native_long_quality_veto", False)
            ),
            native_long_quality_veto_prediction_expected_return_max=float(
                payload.get("native_long_quality_veto_prediction_expected_return_max", 0.02)
            ),
            native_long_quality_veto_long_expected_return_max=float(
                payload.get("native_long_quality_veto_long_expected_return_max", 0.01)
            ),
            native_long_quality_veto_long_h10_expected_return_max=float(
                payload.get("native_long_quality_veto_long_h10_expected_return_max", 0.01)
            ),
            native_long_quality_veto_short_h10_expected_return_max=float(
                payload.get("native_long_quality_veto_short_h10_expected_return_max", 0.01)
            ),
            native_long_quality_veto_prediction_probability_max=float(
                payload.get("native_long_quality_veto_prediction_probability_max", 0.2)
            ),
            native_long_quality_veto_flat_long_probability_max=float(
                payload.get("native_long_quality_veto_flat_long_probability_max", 0.3)
            ),
            native_long_quality_veto_flat_probability_edge_max=float(
                payload.get("native_long_quality_veto_flat_probability_edge_max", 0.03)
            ),
            native_long_quality_veto_flat_expected_return_edge_max=float(
                payload.get("native_long_quality_veto_flat_expected_return_edge_max", 0.03)
            ),
            native_long_quality_veto_flat_short_h10_edge_max=float(
                payload.get("native_long_quality_veto_flat_short_h10_edge_max", 0.045)
            ),
            enable_native_long_quality_tier_veto=bool(
                payload.get("enable_native_long_quality_tier_veto", False)
            ),
            enable_bear_buyish_density_quota=bool(
                payload.get("enable_bear_buyish_density_quota", False)
            ),
            bear_buyish_daily_quota=int(
                payload.get("bear_buyish_daily_quota", 5)
            ),
            bear_buyish_selected_external_quota=int(
                payload.get("bear_buyish_selected_external_quota", 1)
            ),
            bear_buyish_flat_probe_quota=int(
                payload.get("bear_buyish_flat_probe_quota", 1)
            ),
            bear_buyish_native_quota=int(
                payload.get("bear_buyish_native_quota", 3)
            ),
            enable_hold_pilot_positions=bool(payload.get("enable_hold_pilot_positions", False)),
            hold_pilot_target_weight=float(payload.get("hold_pilot_target_weight", 0.04)),
            hold_pilot_probability_threshold=float(payload.get("hold_pilot_probability_threshold", 0.15)),
            hold_pilot_expected_return_threshold=float(
                payload.get("hold_pilot_expected_return_threshold", 0.005)
            ),
            hold_pilot_confidence_relaxation=float(
                payload.get("hold_pilot_confidence_relaxation", 0.12)
            ),
            enable_buyish_confidence_relief=bool(
                payload.get("enable_buyish_confidence_relief", True)
            ),
            buyish_confidence_relief_weight_cap=float(
                payload.get("buyish_confidence_relief_weight_cap", 0.04)
            ),
            buyish_confidence_relief_threshold=float(
                payload.get("buyish_confidence_relief_threshold", 0.12)
            ),
            buyish_confidence_relief_probability_threshold=float(
                payload.get("buyish_confidence_relief_probability_threshold", 0.25)
            ),
            buyish_confidence_relief_expected_return_threshold=float(
                payload.get("buyish_confidence_relief_expected_return_threshold", 0.005)
            ),
            buyish_confidence_relief_min_net_edge=float(
                payload.get("buyish_confidence_relief_min_net_edge", 0.002)
            ),
            enable_single_name_short_probe=bool(payload.get("enable_single_name_short_probe", False)),
            total_short_exposure=float(payload.get("total_short_exposure", 0.06)),
            max_short_positions=int(payload.get("max_short_positions", 2)),
            max_short_probe_weight=float(payload.get("max_short_probe_weight", 0.03)),
            short_probe_probability_threshold=float(payload.get("short_probe_probability_threshold", 0.65)),
            short_probe_expected_return_threshold=float(payload.get("short_probe_expected_return_threshold", 0.015)),
            short_probe_confidence_floor=float(payload.get("short_probe_confidence_floor", 0.55)),
            short_probe_min_net_edge=float(payload.get("short_probe_min_net_edge", 0.003)),
            adaptive_universe=bool(payload.get("adaptive_universe", False)),
            adaptive_universe_target_size=int(payload.get("adaptive_universe_target_size", 6)),
            adaptive_universe_file=str(payload.get("adaptive_universe_file", "") or ""),
            notes=str(payload.get("notes", "") or ""),
            source=str(payload.get("source", "") or ""),
            promotion_metadata=dict(payload.get("promotion_metadata", {}) or {}),
        )

    def write_json(self, path: str | Path) -> None:
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        path_obj.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @classmethod
    def read_json(cls, path: str | Path) -> "StrategyProfile":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class StrategyCandidateEvaluation:
    profile: StrategyProfile
    train_metrics: dict[str, Any]
    validation_metrics: dict[str, Any]
    test_metrics: dict[str, Any] | None
    train_score: float
    validation_score: float
    test_score: float | None
    eligible_for_promotion: bool
    promotion_blockers: list[str] = field(default_factory=list)

    def to_parameter_sweep_result(self) -> ParameterSweepResult:
        return ParameterSweepResult(
            params=self.profile.candidate_params(),
            train_score=float(self.train_score),
            validation_score=float(self.validation_score),
            test_score=None if self.test_score is None else float(self.test_score),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["profile"] = self.profile.to_dict()
        return payload


def default_strategy_profiles(
    base_analysts: Sequence[str] | None = None,
) -> list[StrategyProfile]:
    analysts = _normalize_analysts(base_analysts or _DEFAULT_ANALYSTS)
    focused = [item for item in analysts if item in {"market", "news", "fundamentals"}]
    if not focused:
        focused = analysts

    return [
        StrategyProfile(
            name="balanced_full",
            selected_analysts=analysts,
            graph_mode="full",
            max_positions=8,
            max_position_weight=0.15,
            total_long_exposure=1.0,
            min_confidence=0.55,
            notes="Highest-research candidate with full debate depth.",
            source="default_catalog",
        ),
        StrategyProfile(
            name="compressed_balanced",
            selected_analysts=analysts,
            graph_mode="compressed",
            max_positions=6,
            max_position_weight=0.16,
            total_long_exposure=0.9,
            min_confidence=0.6,
            notes="Balanced fast-path candidate for operational stability.",
            source="default_catalog",
        ),
        StrategyProfile(
            name="minimal_defensive",
            selected_analysts=focused,
            graph_mode="minimal",
            max_positions=4,
            max_position_weight=0.12,
            total_long_exposure=0.65,
            min_confidence=0.65,
            notes="Defensive candidate that favors concentration and higher confidence.",
            source="default_catalog",
        ),
        StrategyProfile(
            name="pm_context_adaptive",
            selected_analysts=focused,
            graph_mode="minimal",
            max_positions=6,
            max_position_weight=0.15,
            total_long_exposure=0.75,
            min_confidence=0.6,
            adaptive_universe=True,
            adaptive_universe_target_size=6,
            adaptive_universe_file="./assets/bootstrap_universe_us_liquid_expanded.txt",
            notes="Adaptive-universe candidate that passes pre-screened external context into the portfolio manager.",
            source="default_catalog",
        ),
    ]


def read_strategy_profile_list(path: str | Path) -> list[StrategyProfile]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Strategy profile catalog must be a JSON list.")
    return [StrategyProfile.from_dict(item) for item in payload]


def summarize_batch_metrics(batch_summary: dict[str, Any]) -> dict[str, Any]:
    performance = dict(
        batch_summary.get("after_cost_performance", batch_summary.get("performance", {})) or {}
    )
    cost_stress_summary = dict(batch_summary.get("cost_stress_summary", {}) or {})
    stressed_performance = dict(cost_stress_summary.get("performance", {}) or {})
    turnover_summary = dict(batch_summary.get("turnover_summary", {}) or {})
    trade_activity = dict(batch_summary.get("trade_activity", {}) or {})
    learning_runtime = dict(batch_summary.get("learning_runtime", {}) or {})
    learning_refresh = dict(learning_runtime.get("refresh", {}) or {})
    recent_online_metrics = dict(learning_refresh.get("recent_online_metrics", {}) or {})
    if not recent_online_metrics:
        recent_online_metrics = dict(
            (((learning_refresh.get("status") or {}).get("online_metrics") or {}).get("recent_30d") or {})
        )
    primary_count = int(batch_summary.get("total_primary_signal_count", 0) or 0)
    fallback_count = int(batch_summary.get("total_fallback_signal_count", 0) or 0)
    total_signals = primary_count + fallback_count
    total_return = float(performance.get("total_return", 0.0) or 0.0)
    excess_total_return = float(performance.get("excess_total_return", 0.0) or 0.0)
    sharpe = float(performance.get("sharpe", 0.0) or 0.0)
    max_drawdown = abs(float(performance.get("max_drawdown", 0.0) or 0.0))

    return {
        "completed_count": int(batch_summary.get("completed_count", 0) or 0),
        "error_count": int(batch_summary.get("error_count", 0) or 0),
        "total_return": total_return,
        "after_cost_total_return": total_return,
        "excess_total_return": excess_total_return,
        "after_cost_excess_total_return": excess_total_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "fallback_ratio": 0.0
        if total_signals == 0
        else fallback_count / total_signals,
        "primary_signal_count": primary_count,
        "fallback_signal_count": fallback_count,
        "has_trade_evidence": 1.0 if bool(trade_activity.get("has_trade_evidence")) else 0.0,
        "days_with_trade_evidence": float(trade_activity.get("days_with_trade_evidence", 0) or 0.0),
        "days_with_executions": float(trade_activity.get("days_with_executions", 0) or 0.0),
        "days_with_exposure": float(trade_activity.get("days_with_exposure", 0) or 0.0),
        "trade_evidence_day_ratio": float(trade_activity.get("trade_evidence_day_ratio", 0.0) or 0.0),
        "execution_day_ratio": float(trade_activity.get("execution_day_ratio", 0.0) or 0.0),
        "avg_gross_exposure_ratio": float(trade_activity.get("avg_gross_exposure_ratio", 0.0) or 0.0),
        "max_gross_exposure_ratio": float(trade_activity.get("max_gross_exposure_ratio", 0.0) or 0.0),
        "avg_daily_turnover_ratio": float(turnover_summary.get("avg_daily_turnover_ratio", 0.0) or 0.0),
        "max_daily_turnover_ratio": float(turnover_summary.get("max_daily_turnover_ratio", 0.0) or 0.0),
        "stressed_after_cost_excess_total_return": (
            None
            if stressed_performance.get("excess_total_return") is None
            else float(stressed_performance.get("excess_total_return", 0.0) or 0.0)
        ),
        "false_breakout_rate": (
            None
            if recent_online_metrics.get("false_breakout_rate") is None
            else float(recent_online_metrics.get("false_breakout_rate", 0.0) or 0.0)
        ),
    }


def score_batch_metrics(metrics: dict[str, Any]) -> float:
    completed_count = int(metrics.get("completed_count", 0) or 0)
    if completed_count <= 0:
        return float("-1000000000")

    total_return = float(
        metrics.get("after_cost_total_return", metrics.get("total_return", 0.0)) or 0.0
    )
    excess_total_return = float(
        metrics.get(
            "after_cost_excess_total_return",
            metrics.get("excess_total_return", 0.0),
        )
        or 0.0
    )
    sharpe = float(metrics.get("sharpe", 0.0) or 0.0)
    max_drawdown = abs(float(metrics.get("max_drawdown", 0.0) or 0.0))
    fallback_ratio = float(metrics.get("fallback_ratio", 0.0) or 0.0)
    error_count = int(metrics.get("error_count", 0) or 0)
    trade_evidence_day_ratio = float(metrics.get("trade_evidence_day_ratio", 0.0) or 0.0)
    execution_day_ratio = float(metrics.get("execution_day_ratio", 0.0) or 0.0)
    avg_gross_exposure_ratio = float(metrics.get("avg_gross_exposure_ratio", 0.0) or 0.0)
    has_trade_evidence = float(metrics.get("has_trade_evidence", 0.0) or 0.0)
    no_trade_penalty = 20.0 if has_trade_evidence <= 0.0 and avg_gross_exposure_ratio <= 1e-9 else 0.0

    return round(
        (excess_total_return * 120.0)
        + (sharpe * 10.0)
        + (total_return * 100.0)
        + (trade_evidence_day_ratio * 12.0)
        + (execution_day_ratio * 8.0)
        + (avg_gross_exposure_ratio * 10.0)
        - (max_drawdown * 35.0)
        - (fallback_ratio * 5.0)
        - float(error_count)
        - no_trade_penalty,
        6,
    )


def average_metric_maps(metric_maps: Sequence[dict[str, Any]]) -> dict[str, float]:
    if not metric_maps:
        return {}

    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for metric_map in metric_maps:
        for key, value in metric_map.items():
            if value is None:
                continue
            totals[key] = totals.get(key, 0.0) + float(value)
            counts[key] = counts.get(key, 0) + 1

    return {
        key: round(totals[key] / counts[key], 6)
        for key in totals
        if counts.get(key, 0) > 0
    }


def _after_cost_total_return(metrics: dict[str, Any]) -> float:
    return float(
        metrics.get("after_cost_total_return", metrics.get("total_return", 0.0)) or 0.0
    )


def _after_cost_excess_total_return(metrics: dict[str, Any]) -> float:
    return float(
        metrics.get(
            "after_cost_excess_total_return",
            metrics.get("excess_total_return", 0.0),
        )
        or 0.0
    )


def _metric_float(metrics: dict[str, Any] | None, key: str) -> float:
    if not metrics:
        return 0.0
    return float(metrics.get(key, 0.0) or 0.0)


def _has_meaningful_trade_activity(metrics: dict[str, Any] | None) -> bool:
    if not metrics:
        return False
    return bool(
        _metric_float(metrics, "has_trade_evidence") >= 0.5
        or _metric_float(metrics, "days_with_trade_evidence") >= 1.0
        or _metric_float(metrics, "days_with_executions") >= 1.0
        or _metric_float(metrics, "avg_gross_exposure_ratio") >= 0.05
        or _metric_float(metrics, "trade_evidence_day_ratio") >= 0.2
    )


def evaluate_promotion_eligibility(
    validation_metrics: dict[str, Any],
    *,
    min_completed_count: int = 5,
    min_total_return: float = 0.0,
    min_excess_total_return: float = 0.0,
    min_stressed_excess_total_return: float | None = None,
    min_sharpe: float = 0.0,
    max_drawdown: float = 0.2,
    max_fallback_ratio: float = 0.5,
    max_avg_daily_turnover_ratio: float = 0.25,
    max_false_breakout_rate: float | None = None,
    min_days_with_trade_evidence: int = 2,
    min_days_with_executions: int = 1,
    min_trade_evidence_day_ratio: float = 0.35,
    min_avg_gross_exposure_ratio: float = 0.10,
) -> tuple[bool, list[str]]:
    blockers: list[str] = []
    after_cost_total_return = _after_cost_total_return(validation_metrics)
    after_cost_excess_total_return = _after_cost_excess_total_return(validation_metrics)
    stressed_after_cost_excess_total_return = validation_metrics.get(
        "stressed_after_cost_excess_total_return"
    )
    false_breakout_rate = validation_metrics.get("false_breakout_rate")
    avg_daily_turnover_ratio = float(
        validation_metrics.get("avg_daily_turnover_ratio", 0.0) or 0.0
    )
    days_with_trade_evidence = int(
        validation_metrics.get("days_with_trade_evidence", 0.0) or 0.0
    )
    days_with_executions = int(
        validation_metrics.get("days_with_executions", 0.0) or 0.0
    )
    trade_evidence_day_ratio = float(
        validation_metrics.get("trade_evidence_day_ratio", 0.0) or 0.0
    )
    avg_gross_exposure_ratio = float(
        validation_metrics.get("avg_gross_exposure_ratio", 0.0) or 0.0
    )

    if float(validation_metrics.get("completed_count", 0.0) or 0.0) < min_completed_count:
        blockers.append(f"completed_count<{min_completed_count}")
    if after_cost_total_return < min_total_return:
        blockers.append(f"after_cost_total_return<{min_total_return}")
    if after_cost_excess_total_return < min_excess_total_return:
        blockers.append(f"after_cost_excess_total_return<{min_excess_total_return}")
    if (
        min_stressed_excess_total_return is not None
        and stressed_after_cost_excess_total_return is not None
        and float(stressed_after_cost_excess_total_return) < float(min_stressed_excess_total_return)
    ):
        blockers.append(
            "stressed_after_cost_excess_total_return"
            f"<{float(min_stressed_excess_total_return)}"
        )
    if float(validation_metrics.get("sharpe", 0.0) or 0.0) < min_sharpe:
        blockers.append(f"sharpe<{min_sharpe}")
    if abs(float(validation_metrics.get("max_drawdown", 0.0) or 0.0)) > max_drawdown:
        blockers.append(f"max_drawdown>{max_drawdown}")
    if float(validation_metrics.get("fallback_ratio", 0.0) or 0.0) > max_fallback_ratio:
        blockers.append(f"fallback_ratio>{max_fallback_ratio}")
    if avg_daily_turnover_ratio > max_avg_daily_turnover_ratio:
        blockers.append(f"avg_daily_turnover_ratio>{max_avg_daily_turnover_ratio}")
    if (
        max_false_breakout_rate is not None
        and false_breakout_rate is not None
        and float(false_breakout_rate) > float(max_false_breakout_rate)
    ):
        blockers.append(f"false_breakout_rate>{float(max_false_breakout_rate)}")
    if days_with_trade_evidence < min_days_with_trade_evidence:
        blockers.append(f"days_with_trade_evidence<{min_days_with_trade_evidence}")
    if days_with_executions < min_days_with_executions:
        blockers.append(f"days_with_executions<{min_days_with_executions}")
    if trade_evidence_day_ratio < min_trade_evidence_day_ratio:
        blockers.append(f"trade_evidence_day_ratio<{min_trade_evidence_day_ratio}")
    if avg_gross_exposure_ratio < min_avg_gross_exposure_ratio:
        blockers.append(f"avg_gross_exposure_ratio<{min_avg_gross_exposure_ratio}")

    return not blockers, blockers


def select_champion_candidate(
    evaluations: Sequence[StrategyCandidateEvaluation],
) -> StrategyCandidateEvaluation | None:
    if not evaluations:
        return None

    eligible = [item for item in evaluations if item.eligible_for_promotion]
    evidence_pool = [
        item
        for item in evaluations
        if _has_meaningful_trade_activity(item.validation_metrics)
    ]
    pool = eligible or evidence_pool or list(evaluations)
    return max(
        pool,
        key=lambda item: (
            _after_cost_excess_total_return(item.validation_metrics),
            _after_cost_total_return(item.validation_metrics),
            _metric_float(item.validation_metrics, "stressed_after_cost_excess_total_return"),
            float(item.validation_metrics.get("sharpe", 0.0) or 0.0),
            -abs(float(item.validation_metrics.get("max_drawdown", 0.0) or 0.0)),
            _metric_float(item.validation_metrics, "trade_evidence_day_ratio"),
            _metric_float(item.validation_metrics, "avg_gross_exposure_ratio"),
            _metric_float(item.validation_metrics, "days_with_executions"),
            -_metric_float(item.validation_metrics, "false_breakout_rate"),
            _after_cost_excess_total_return(item.test_metrics or {}),
            _after_cost_total_return(item.test_metrics or {}),
            float((item.test_metrics or {}).get("sharpe", 0.0) or 0.0),
            -float(item.validation_metrics.get("avg_daily_turnover_ratio", 0.0) or 0.0),
            float(item.validation_score),
            float(item.test_score if item.test_score is not None else float("-inf")),
            float(item.train_score),
            -float(item.validation_metrics.get("fallback_ratio", 0.0) or 0.0),
        ),
    )
