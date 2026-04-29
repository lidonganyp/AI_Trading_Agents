from __future__ import annotations

from pathlib import Path

from .runtime_types import AllocationPlanBundle, RiskPlanBundle, SignalEnrichmentBundle


def build_signal_enrichment_bundle(
    *,
    batch,
    channel: str,
    trade_date: str,
    output_dir: Path,
    requested_tickers: list[str],
    effective_tickers: list[str],
    strategy_runtime: dict[str, object],
    learning_provider,
    learning_control_state: dict[str, object],
    adaptive_universe_summary: dict[str, object],
    allocator_config,
    apply_learning_overlay,
    attach_learning_runtime_context,
    apply_runtime_learning_suppressor_controls,
    apply_global_no_action_signals,
    apply_learning_portfolio_constraints_to_signals,
    annotate_signals_with_adaptive_universe,
    apply_native_long_quality_tier_veto,
    apply_native_long_quality_veto,
    apply_adaptive_external_signal_adjustments,
    cross_sectional_long_selection_from_signals,
    attach_signal_ids,
    extract_execution_profiles,
    native_long_quality_summary_from_signals,
    summarize_execution_profiles,
    write_signal_diagnostics_artifacts,
    allocator_config_factory=None,
    signal_mode: str | None = None,
    kill_switch_state: dict[str, object] | None = None,
    additional_signal_runtime_fields: dict[str, object] | None = None,
    enable_learning_overlay: bool = True,
) -> SignalEnrichmentBundle:
    if enable_learning_overlay:
        effective_signals, learning_runtime = apply_learning_overlay(
            signals=list(getattr(batch, "signals", []) or []),
            trade_date=trade_date,
            channel=channel,
            run_tag=str(output_dir.resolve()),
            graph_mode=strategy_runtime["graph_mode"],
            selected_analysts=strategy_runtime["selected_analysts"],
            provider=learning_provider,
        )
    else:
        effective_signals = list(getattr(batch, "signals", []) or [])
        learning_runtime = {
            "status": "disabled",
            "reason": "enable_learning_false",
        }
    effective_signals = attach_learning_runtime_context(
        signals=effective_signals,
        trade_date=trade_date,
        provider=learning_provider,
    )
    learning_control_state = apply_runtime_learning_suppressor_controls(
        learning_control_state,
        learning_runtime,
    )
    kill_switch_state = dict(kill_switch_state or {})
    if kill_switch_state.get("active"):
        effective_signals = apply_global_no_action_signals(
            effective_signals,
            reason="learning_kill_switch",
        )
    effective_signals = apply_learning_portfolio_constraints_to_signals(
        effective_signals,
        learning_control_state,
    )
    effective_signals = annotate_signals_with_adaptive_universe(
        effective_signals,
        adaptive_universe_summary,
    )
    effective_allocator_config = (
        allocator_config
        if allocator_config_factory is None
        else allocator_config_factory(learning_control_state)
    )
    effective_signals, native_long_quality_tier_veto_summary = (
        apply_native_long_quality_tier_veto(
            effective_signals,
            allocator_config=effective_allocator_config,
        )
    )
    effective_signals, native_long_quality_veto_summary = apply_native_long_quality_veto(
        effective_signals,
        allocator_config=effective_allocator_config,
    )
    effective_signals, adaptive_external_override_summary = (
        apply_adaptive_external_signal_adjustments(
            effective_signals,
            allocator_config=effective_allocator_config,
        )
    )
    effective_signals, cross_sectional_selection = (
        cross_sectional_long_selection_from_signals(
            effective_signals,
            allocator_config=effective_allocator_config,
            signal_mode=signal_mode,
        )
    )
    effective_signals = attach_signal_ids(
        effective_signals,
        trade_date=trade_date,
        channel=channel,
    )
    signal_errors = dict(getattr(batch, "errors", {}) or {})
    signal_sources = {
        signal.ticker: signal.metadata.get("source", "unknown")
        for signal in effective_signals
    }
    signal_metadata_by_ticker = dict(getattr(batch, "signal_metadata_by_ticker", {}) or {})
    execution_profiles_by_ticker = extract_execution_profiles(signal_metadata_by_ticker)
    native_long_quality_summary = native_long_quality_summary_from_signals(
        effective_signals
    )
    signal_runtime = {
        "signal_generation_duration_seconds": float(
            getattr(batch, "signal_generation_duration_seconds", 0.0) or 0.0
        ),
        "primary_signal_count": int(getattr(batch, "primary_signal_count", 0) or 0),
        "fallback_signal_count": int(getattr(batch, "fallback_signal_count", 0) or 0),
        "snapshot_cache_status_counts": dict(
            getattr(batch, "snapshot_cache_status_counts", {}) or {}
        ),
        "signal_metadata_by_ticker": signal_metadata_by_ticker,
        "snapshot_prefetch_summary": dict(
            getattr(batch, "snapshot_prefetch_summary", {}) or {}
        ),
        "execution_profiles_by_ticker": execution_profiles_by_ticker,
        "execution_profile_summary": summarize_execution_profiles(
            execution_profiles_by_ticker
        ),
        "learning_runtime": learning_runtime,
        "cross_sectional_selection": cross_sectional_selection,
        "adaptive_universe": adaptive_universe_summary,
        "adaptive_external_override": adaptive_external_override_summary,
        "native_long_quality_tier_veto": native_long_quality_tier_veto_summary,
        "native_long_quality_veto": native_long_quality_veto_summary,
        "native_long_quality": native_long_quality_summary,
    }
    if additional_signal_runtime_fields:
        signal_runtime.update(dict(additional_signal_runtime_fields))
    signal_diagnostics_artifact_paths = write_signal_diagnostics_artifacts(
        output_dir=output_dir,
        trade_date=trade_date,
        requested_tickers=requested_tickers,
        effective_tickers=effective_tickers,
        signals=effective_signals,
        signal_errors=signal_errors,
        adaptive_universe=adaptive_universe_summary,
        cross_sectional_selection=cross_sectional_selection,
    )
    signal_runtime["signal_diagnostics_artifact_paths"] = (
        signal_diagnostics_artifact_paths
    )
    return SignalEnrichmentBundle(
        allocator_config=effective_allocator_config,
        effective_signals=effective_signals,
        learning_runtime=learning_runtime,
        learning_control_state=learning_control_state,
        signal_errors=signal_errors,
        signal_sources=signal_sources,
        signal_runtime=signal_runtime,
        signal_diagnostics_artifact_paths=signal_diagnostics_artifact_paths,
        cross_sectional_selection=cross_sectional_selection,
        adaptive_external_override_summary=adaptive_external_override_summary,
    )


def build_allocation_plan(
    *,
    base_tickers: list[str],
    effective_signals: list[object],
    trade_date: str,
    learning_provider,
    account,
    allocator,
    allocation_tickers_fn,
    build_allocator_market_snapshot,
    quote_provider,
    quote_seed: dict[str, dict] | None = None,
    current_weights_provider=None,
) -> AllocationPlanBundle:
    allocation_tickers = allocation_tickers_fn(
        base_tickers=base_tickers,
        account=account,
        allocator_config=allocator.config,
    )
    quotes = {
        str(ticker).strip().upper(): dict(payload)
        for ticker, payload in dict(quote_seed or {}).items()
        if str(ticker).strip()
    }
    missing_quote_tickers = [
        ticker for ticker in allocation_tickers if ticker not in quotes
    ]
    if missing_quote_tickers:
        quotes.update(dict(quote_provider(missing_quote_tickers) or {}))
    decision_prices = {
        ticker: float(payload["price"])
        for ticker, payload in quotes.items()
        if ticker in allocation_tickers and payload.get("price") is not None
    }
    current_weights = (
        {}
        if current_weights_provider is None
        else dict(current_weights_provider(decision_prices) or {})
    )
    market_snapshot = build_allocator_market_snapshot(
        provider=learning_provider,
        tickers=allocation_tickers,
        trade_date=trade_date,
    )
    preliminary_targets = allocator.generate_targets(
        effective_signals,
        current_weights=current_weights,
        market_snapshot=market_snapshot,
    )
    return AllocationPlanBundle(
        allocation_tickers=allocation_tickers,
        quotes=quotes,
        decision_prices=decision_prices,
        current_weights=current_weights,
        market_snapshot=market_snapshot,
        preliminary_targets=preliminary_targets,
    )


def build_risk_plan(
    *,
    trade_date: str,
    output_dir: Path,
    effective_signals: list[object],
    account,
    allocator,
    allocation_plan: AllocationPlanBundle,
    learning_control_state: dict[str, object],
    build_signal_sector_map,
    risk_engine_factory,
    write_allocation_diagnostics_artifacts,
    nav_history: list[float] | None = None,
    kill_switch_state: dict[str, object] | None = None,
    include_runtime_suppressor_summary: bool = True,
) -> RiskPlanBundle:
    sector_map = build_signal_sector_map(
        signals=effective_signals,
        market_snapshot=allocation_plan.market_snapshot,
        account=account,
    )
    risk_engine = risk_engine_factory()
    risk_evaluation = risk_engine.evaluate(
        account,
        allocation_plan.preliminary_targets,
        prices=allocation_plan.decision_prices,
        sector_map=sector_map,
        beta_by_ticker=dict(allocation_plan.market_snapshot.beta_by_ticker),
        nav_history=list(nav_history or []),
    )
    adjusted_intents = allocator.generate_rebalance_intents(
        account,
        risk_evaluation.adjusted_targets,
        prices=allocation_plan.decision_prices,
    )
    intents_by_ticker = {intent.ticker: intent for intent in adjusted_intents}
    for intent in risk_evaluation.forced_exit_intents:
        intents_by_ticker[intent.ticker] = intent
    final_intents = list(intents_by_ticker.values())
    kill_switch_state = dict(kill_switch_state or {})
    if kill_switch_state.get("active"):
        final_intents = []
    risk_runtime = {
        "pre_risk_target_count": len(allocation_plan.preliminary_targets),
        "adjusted_target_count": len(risk_evaluation.adjusted_targets),
        "forced_exit_count": len(risk_evaluation.forced_exit_intents),
        "final_intent_count": len(final_intents),
        "circuit_breaker_triggered": risk_evaluation.circuit_breaker_triggered,
        "net_beta_before_cap": risk_evaluation.net_beta_before_cap,
        "projected_portfolio_beta": risk_evaluation.projected_portfolio_beta,
        "beta_cap_triggered": risk_evaluation.beta_cap_triggered,
        "beta_scaling_factor": risk_evaluation.beta_scaling_factor,
        "hedge_summary": risk_evaluation.hedge_summary,
        "learning_risk_scale": learning_control_state.get("risk_scale"),
        "learning_risk_reasons": learning_control_state.get("reasons"),
    }
    if include_runtime_suppressor_summary:
        risk_runtime["runtime_suppressor_summary"] = learning_control_state.get(
            "runtime_suppressor_summary"
        )
    if kill_switch_state:
        risk_runtime["kill_switch_active"] = bool(kill_switch_state.get("active"))
        risk_runtime["kill_switch_reasons"] = kill_switch_state.get("reasons")
    allocation_diagnostics_artifact_paths = write_allocation_diagnostics_artifacts(
        output_dir=output_dir,
        trade_date=trade_date,
        signals=effective_signals,
        prices=allocation_plan.decision_prices,
        current_weights=allocation_plan.current_weights,
        allocator=allocator,
        market_snapshot=allocation_plan.market_snapshot,
        preliminary_targets=allocation_plan.preliminary_targets,
        adjusted_targets=risk_evaluation.adjusted_targets,
        final_intents=final_intents,
        forced_exit_intents=risk_evaluation.forced_exit_intents,
        risk_runtime=risk_runtime,
    )
    return RiskPlanBundle(
        allocation_diagnostics_artifact_paths=allocation_diagnostics_artifact_paths,
        risk_runtime=risk_runtime,
        adjusted_targets=list(risk_evaluation.adjusted_targets),
        final_intents=final_intents,
    )
