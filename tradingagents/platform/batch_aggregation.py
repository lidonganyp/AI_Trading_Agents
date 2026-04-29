from __future__ import annotations

from pathlib import Path

from .gateways import summarize_gateway_registries
from .lifecycle import summarize_lifecycle_traces
from .modes import get_runtime_mode_spec
from .runtime_types import (
    LearningBootstrapAggregationState,
    PaperBatchAggregationState,
)


def record_paper_batch_result(
    *,
    aggregation: PaperBatchAggregationState,
    result: dict[str, object],
) -> None:
    aggregation.results.append(result)
    aggregation.runtime_contracts.append(dict(result.get("runtime_contract", {}) or {}))
    aggregation.signal_sources_by_date.append(dict(result.get("signal_sources", {}) or {}))
    runtime = dict(result.get("signal_runtime", {}) or {})
    aggregation.snapshot_cache_counts_by_date.append(
        dict(runtime.get("snapshot_cache_status_counts", {}) or {})
    )
    aggregation.prefetch_summaries_by_date.append(
        dict(runtime.get("snapshot_prefetch_summary", {}) or {})
    )
    aggregation.cross_sectional_selection_summaries.append(
        dict(runtime.get("cross_sectional_selection", {}) or {})
    )
    aggregation.adaptive_universe_summaries.append(
        dict(runtime.get("adaptive_universe", {}) or {})
    )
    aggregation.adaptive_external_override_summaries.append(
        dict(runtime.get("adaptive_external_override", {}) or {})
    )
    aggregation.native_long_quality_summaries.append(
        dict(runtime.get("native_long_quality", {}) or {})
    )
    diagnostics_path = (
        (runtime.get("signal_diagnostics_artifact_paths") or {}).get(
            "signal_diagnostics_json"
        )
    )
    if diagnostics_path:
        aggregation.signal_diagnostics_paths_by_date[str(result.get("trade_date"))] = str(
            diagnostics_path
        )
    allocation_path = (
        (runtime.get("allocation_diagnostics_artifact_paths") or {}).get(
            "allocation_diagnostics_json"
        )
    )
    if allocation_path:
        aggregation.allocation_diagnostics_paths_by_date[str(result.get("trade_date"))] = str(
            allocation_path
        )
    aggregation.learning_runtimes.append(dict(result.get("learning_runtime", {}) or {}))
    if runtime.get("signal_generation_duration_seconds") is not None:
        aggregation.signal_generation_durations.append(
            float(runtime.get("signal_generation_duration_seconds", 0.0))
        )
    aggregation.primary_signal_counts.append(int(runtime.get("primary_signal_count", 0) or 0))
    aggregation.fallback_signal_counts.append(int(runtime.get("fallback_signal_count", 0) or 0))


def build_paper_batch_summary(
    *,
    aggregation: PaperBatchAggregationState,
    trade_dates: list[str],
    output_dir: Path,
    snapshot_store,
    historical_provider,
    strategy_runtime: dict[str, object],
    historical_graph_fast_mode,
    effective_selected_analysts: list[str],
    enable_learning: bool,
    refresh_learning_after_run: bool,
    graph_mode_label,
    refresh_learning_state,
    build_learning_status,
    write_learning_snapshot_artifacts,
    summarize_beta_hedge_runtime,
    summarize_turnover_summary,
    summarize_cost_stress_summary,
    summarize_trade_activity,
    build_batch_accounting_summary,
    summarize_signal_sources,
    summarize_count_maps,
    summarize_prefetch_summaries,
    summarize_cross_sectional_selection,
    summarize_adaptive_universe,
    summarize_native_long_quality,
    summarize_execution_profiles,
    aggregate_learning_runtime_summary,
) -> tuple[dict[str, object], dict[str, object]]:
    from tradingagents.backtest import compute_performance_summary

    equity_curve = snapshot_store.load_equity_curve()
    risk_runtime_history, beta_hedge_summary = summarize_beta_hedge_runtime(aggregation.results)
    benchmark_curve = []
    for trade_date in trade_dates:
        benchmark_bar = historical_provider.get_latest_bar_on_or_before("SPY", trade_date)
        benchmark_curve.append({"snapshot_date": trade_date, "close": float(benchmark_bar["close"])})

    performance = None
    if equity_curve:
        performance = compute_performance_summary(equity_curve, benchmark_curve)

    total_primary_signal_count = sum(aggregation.primary_signal_counts)
    total_fallback_signal_count = sum(aggregation.fallback_signal_counts)
    execution_profiles = {
        f"{result.get('trade_date', 'unknown')}:{ticker}": profile
        for result in aggregation.results
        for ticker, profile in (
            (result.get("signal_runtime", {}) or {}).get(
                "execution_profiles_by_ticker", {}
            )
            or {}
        ).items()
    }
    execution_profile_summary = summarize_execution_profiles(execution_profiles)
    tickers_with_profiles = int(execution_profile_summary.get("tickers_with_profiles", 0) or 0)
    comparison_blockers: list[str] = []
    if (
        trade_dates
        and int(total_primary_signal_count or 0) == 0
        and int(total_fallback_signal_count or 0) > 0
        and tickers_with_profiles == 0
    ):
        comparison_blockers.append("primary_graph_absent_fallback_only")
    elif (
        trade_dates
        and int(total_fallback_signal_count or 0) >= max(20, int(total_primary_signal_count or 0))
    ):
        comparison_blockers.append("fallback_rule_dominates_signal_mix")

    strategy_comparison_valid = not comparison_blockers
    learning_refresh = (
        refresh_learning_state(provider=historical_provider)
        if enable_learning and refresh_learning_after_run and strategy_comparison_valid
        else (
            {
                "status": "skipped",
                "reason": "invalid_strategy_comparison",
                "comparison_blockers": comparison_blockers,
            }
            if enable_learning and refresh_learning_after_run and not strategy_comparison_valid
            else (
            {"status": "skipped", "reason": "refresh_learning_after_run_false"}
            if enable_learning
            else {"status": "disabled", "reason": "enable_learning_false"}
            )
        )
    )
    learning_status = build_learning_status()
    learning_artifact_paths = write_learning_snapshot_artifacts(
        output_dir=output_dir,
        learning_status=learning_status,
        learning_runtime={
            "refresh": learning_refresh,
        },
        learning_control_state={},
        kill_switch_state={},
        trade_date=(trade_dates[-1] if trade_dates else None),
    )
    turnover_summary = summarize_turnover_summary(aggregation.results, equity_curve)

    summary = {
        "status": "ok" if trade_dates else "empty",
        "trade_dates": trade_dates,
        "completed_count": sum(
            1
            for result in aggregation.results
            if result["status"] == "ok" and result["result"] is not None
        ),
        "error_count": sum(1 for result in aggregation.results if result["status"] == "error"),
        "performance": None if performance is None else performance.__dict__,
        "after_cost_performance": None if performance is None else performance.__dict__,
        "turnover_summary": turnover_summary,
        "cost_stress_summary": summarize_cost_stress_summary(
            aggregation.results,
            equity_curve,
            benchmark_curve,
        ),
        "trade_activity": summarize_trade_activity(
            aggregation.results,
            equity_curve,
            snapshot_store=snapshot_store,
        ),
        "beta_hedge_summary": beta_hedge_summary,
        "accounting_summary": build_batch_accounting_summary(
            equity_curve=equity_curve,
            performance=performance,
            turnover_summary=turnover_summary,
        ),
        "risk_runtime_history": risk_runtime_history,
        "signal_source_summary": summarize_signal_sources(aggregation.signal_sources_by_date),
        "snapshot_cache_status_summary": summarize_count_maps(
            aggregation.snapshot_cache_counts_by_date
        ),
        "snapshot_prefetch_summary": summarize_prefetch_summaries(
            aggregation.prefetch_summaries_by_date
        ),
        "cross_sectional_selection_summary": summarize_cross_sectional_selection(
            aggregation.cross_sectional_selection_summaries
        ),
        "adaptive_universe_summary": summarize_adaptive_universe(
            aggregation.adaptive_universe_summaries
        ),
        "native_long_quality_summary": summarize_native_long_quality(
            aggregation.native_long_quality_summaries
        ),
        "adaptive_external_override_summary": {
            "applied_count": sum(
                int(item.get("applied_count", 0) or 0)
                for item in aggregation.adaptive_external_override_summaries
                if isinstance(item, dict)
            ),
            "applied_tickers": sorted(
                {
                    str(ticker).strip().upper()
                    for item in aggregation.adaptive_external_override_summaries
                    if isinstance(item, dict)
                    for ticker in list(item.get("applied_tickers", []) or [])
                    if str(ticker).strip()
                }
            ),
        },
        "signal_diagnostics_paths": aggregation.signal_diagnostics_paths_by_date,
        "allocation_diagnostics_paths": aggregation.allocation_diagnostics_paths_by_date,
        "avg_signal_generation_duration_seconds": (
            0.0
            if not aggregation.signal_generation_durations
            else sum(aggregation.signal_generation_durations)
            / len(aggregation.signal_generation_durations)
        ),
        "total_primary_signal_count": total_primary_signal_count,
        "total_fallback_signal_count": total_fallback_signal_count,
        "execution_profile_summary": execution_profile_summary,
        "strategy_profile": (
            None
            if strategy_runtime["profile"] is None
            else strategy_runtime["profile"].to_dict()
        ),
        "strategy_profile_path": strategy_runtime["profile_path"],
        "graph_mode": graph_mode_label(historical_graph_fast_mode),
        "effective_selected_analysts": effective_selected_analysts,
        "learning_runtime": aggregate_learning_runtime_summary(
            aggregation.learning_runtimes,
            refresh=learning_refresh,
        ),
        "runtime_contract": {
            "mode": get_runtime_mode_spec("paper").to_dict(),
            "gateway_registry": summarize_gateway_registries(
                [item.get("gateway_registry") for item in aggregation.runtime_contracts]
            ),
            "lifecycle": summarize_lifecycle_traces(
                [item.get("lifecycle") for item in aggregation.runtime_contracts]
            ),
        },
        "learning_artifact_paths": learning_artifact_paths,
        "strategy_comparison_valid": strategy_comparison_valid,
        "comparison_blockers": comparison_blockers,
        "warning": None
        if trade_dates
        else "No executable trade dates were found in the requested range.",
    }
    if not strategy_comparison_valid:
        if "primary_graph_absent_fallback_only" in comparison_blockers:
            summary["warning"] = (
                "Primary graph produced zero signals and the run relied entirely on fallback_rule; "
                "treat this batch as an invalid strategy comparison until runtime/provider issues are fixed."
            )
        elif "fallback_rule_dominates_signal_mix" in comparison_blockers:
            summary["warning"] = (
                "Fallback-rule signals dominate this batch; treat it as an invalid strategy comparison "
                "until primary graph coverage is restored."
            )
    return summary, learning_artifact_paths


def record_learning_bootstrap_run(
    *,
    aggregation: LearningBootstrapAggregationState,
    trade_date: str,
    status: str,
    signal_errors: dict[str, object] | None,
    signal_sources: dict[str, str] | None,
    learning_runtime: dict[str, object] | None,
    runtime_error: str | None = None,
    signal_count: int | None = None,
) -> None:
    run_payload = {
        "trade_date": trade_date,
        "status": status,
        "signal_errors": dict(signal_errors or {}),
        "signal_sources": dict(signal_sources or {}),
        "learning_runtime": dict(learning_runtime or {}),
    }
    if runtime_error is not None:
        run_payload["runtime_error"] = runtime_error
    if signal_count is not None:
        run_payload["signal_count"] = int(signal_count)
    aggregation.runs.append(run_payload)
    if signal_sources:
        aggregation.signal_source_summaries.append(dict(signal_sources))


def build_learning_bootstrap_summary(
    *,
    aggregation: LearningBootstrapAggregationState,
    trade_dates: list[str],
    output_dir: Path,
    strategy_runtime: dict[str, object],
    effective_selected_analysts: list[str],
    historical_provider,
    pipeline_summary: dict[str, object],
    minimum_sample_count: int,
    horizon_days: list[int],
    use_existing_model_overlay: bool,
    refresh_learning_state,
    build_learning_status,
    write_learning_snapshot_artifacts,
    summarize_signal_sources,
    experience_db_path: str | Path | None = None,
    meta_model_path: str | Path | None = None,
) -> tuple[dict[str, object], dict[str, object]]:
    learning_refresh = refresh_learning_state(
        provider=historical_provider,
        experience_db_path=experience_db_path,
        meta_model_path=meta_model_path,
        minimum_sample_count=minimum_sample_count,
        horizon_days=horizon_days,
    )
    learning_status = build_learning_status(
        experience_db_path=Path(experience_db_path) if experience_db_path else None,
        meta_model_path=Path(meta_model_path) if meta_model_path else None,
    )
    learning_artifact_paths = write_learning_snapshot_artifacts(
        output_dir=output_dir,
        learning_status=learning_status,
        learning_runtime={
            "refresh": learning_refresh,
            "bootstrap": {
                "use_existing_model_overlay": use_existing_model_overlay,
                "prefetch_summary": pipeline_summary,
            },
        },
        trade_date=(trade_dates[-1] if trade_dates else None),
    )

    summary = {
        "status": "ok" if trade_dates else "empty",
        "trade_dates": trade_dates,
        "bootstrap_run_count": len(aggregation.runs),
        "completed_count": sum(1 for item in aggregation.runs if item.get("status") == "ok"),
        "error_count": sum(1 for item in aggregation.runs if item.get("status") == "error"),
        "signal_source_summary": summarize_signal_sources(aggregation.signal_source_summaries),
        "pipeline_summary": pipeline_summary,
        "strategy_profile": (
            None
            if strategy_runtime["profile"] is None
            else strategy_runtime["profile"].to_dict()
        ),
        "strategy_profile_path": strategy_runtime["profile_path"],
        "graph_mode": strategy_runtime["graph_mode"],
        "effective_selected_analysts": effective_selected_analysts,
        "learning_refresh": learning_refresh,
        "learning_status": learning_status,
        "learning_artifact_paths": learning_artifact_paths,
        "warning": None if trade_dates else "No executable trade dates were found in the requested range.",
    }
    return summary, learning_artifact_paths
