from __future__ import annotations

from dataclasses import dataclass

from .gateways import GatewayCapabilityRegistry


@dataclass
class PaperRuntimeBundle:
    snapshot_store: object
    state_store: object
    historical_provider: object | None
    signal_provider: object
    feed: object | None


@dataclass
class CurrentDateRuntimeBundle:
    strategy_runtime: dict[str, object]
    effective_tickers: list[str]
    adaptive_universe_summary: dict[str, object]
    learning_provider: object
    learning_control_state: dict[str, object]


@dataclass
class CurrentDateSignalPlanBundle:
    effective_signals: list[object]
    learning_runtime: dict[str, object]
    learning_control_state: dict[str, object]
    signal_errors: dict[str, str]
    signal_sources: dict[str, str]
    signal_runtime: dict[str, object]
    signal_diagnostics_artifact_paths: dict[str, str]
    allocation_diagnostics_artifact_paths: dict[str, str]
    cross_sectional_selection: dict[str, object]
    adaptive_external_override_summary: dict[str, object]
    risk_runtime: dict[str, object]
    allocation_tickers: list[str]
    quotes: dict[str, dict]
    decision_prices: dict[str, float]
    final_intents: list[object]


@dataclass
class LiveExecutionBundle:
    approval_request_id: str
    approval_status: str | None
    order_count: int
    orders: list[object]
    submission: dict[str, object] | None
    gateway_registry: GatewayCapabilityRegistry
    watchlist_summary: dict[str, object]
    watchlist_artifact_paths: dict[str, str]
    reconciliation_summary: dict[str, object]
    reconciliation_artifact_paths: dict[str, str]
    operator_artifact_paths: dict[str, str]


@dataclass
class SignalEnrichmentBundle:
    allocator_config: object
    effective_signals: list[object]
    learning_runtime: dict[str, object]
    learning_control_state: dict[str, object]
    signal_errors: dict[str, str]
    signal_sources: dict[str, str]
    signal_runtime: dict[str, object]
    signal_diagnostics_artifact_paths: dict[str, str]
    cross_sectional_selection: dict[str, object]
    adaptive_external_override_summary: dict[str, object]


@dataclass
class AllocationPlanBundle:
    allocation_tickers: list[str]
    quotes: dict[str, dict]
    decision_prices: dict[str, float]
    current_weights: dict[str, float]
    market_snapshot: object
    preliminary_targets: list[object]


@dataclass
class RiskPlanBundle:
    allocation_diagnostics_artifact_paths: dict[str, str]
    risk_runtime: dict[str, object]
    adjusted_targets: list[object]
    final_intents: list[object]


@dataclass
class PaperBatchAggregationState:
    results: list[dict[str, object]]
    signal_sources_by_date: list[dict[str, object]]
    snapshot_cache_counts_by_date: list[dict[str, object]]
    prefetch_summaries_by_date: list[dict[str, object]]
    signal_generation_durations: list[float]
    primary_signal_counts: list[int]
    fallback_signal_counts: list[int]
    cross_sectional_selection_summaries: list[dict[str, object]]
    adaptive_universe_summaries: list[dict[str, object]]
    adaptive_external_override_summaries: list[dict[str, object]]
    native_long_quality_summaries: list[dict[str, object]]
    runtime_contracts: list[dict[str, object]]
    signal_diagnostics_paths_by_date: dict[str, str]
    allocation_diagnostics_paths_by_date: dict[str, str]
    learning_runtimes: list[dict[str, object]]


@dataclass
class LearningBootstrapAggregationState:
    runs: list[dict[str, object]]
    signal_source_summaries: list[dict[str, str]]
