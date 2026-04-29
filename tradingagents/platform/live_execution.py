from __future__ import annotations

import os
from pathlib import Path

from .runtime_types import LiveExecutionBundle


def serialize_live_submission_result(
    submission_result,
    *,
    use_real_orders: bool,
) -> dict[str, object] | None:
    if submission_result is None:
        return None
    return {
        "request_id": submission_result.request_id,
        "submitted_count": submission_result.submitted_count,
        "status": submission_result.status,
        "reason": submission_result.reason,
        "execution_mode": (
            "alpaca_live" if use_real_orders else "noop_simulated_submission"
        ),
    }


def execute_live_smoke_flow(
    *,
    trade_date: str,
    output_dir: Path,
    final_intents: list[object],
    auto_approve: bool,
    submit_approved: bool,
    use_real_orders: bool,
    paper: bool,
    broker_base_url: str | None,
    checklist,
    approval_queue,
    readiness_gate: dict[str, object],
    broker,
    market_data_feed,
    signal_provider,
    learning_provider,
    effective_signals: list[object],
    signal_sources: dict[str, str],
    signal_errors: dict[str, str],
    execution_profiles_by_ticker: dict[str, dict],
    cross_sectional_selection: dict[str, object],
    adaptive_universe_summary: dict[str, object],
    learning_runtime: dict[str, object],
    learning_control_state: dict[str, object],
    kill_switch_state: dict[str, object],
    live_mode_override: dict[str, object],
    broker_snapshot: dict[str, object],
    broker_positions: list[dict],
    account,
    projected_account,
    signal_runtime: dict[str, object],
    risk_runtime: dict[str, object],
    live_order_execution_adapter_factory,
    approval_gated_order_service_factory,
    live_order_result_factory,
    noop_order_execution_adapter_factory,
    build_live_gateway_registry,
    build_watchlist_summary,
    build_reconciliation_summary,
    write_watchlist_summary_artifacts,
    write_reconciliation_artifacts,
    write_live_operator_artifacts,
) -> LiveExecutionBundle:
    approval_request = approval_queue.submit(
        trade_date,
        final_intents,
        notes="live_smoke_request",
    )
    if auto_approve:
        approval_request = approval_queue.approve(
            approval_request.request_id,
            notes="auto_approved_for_live_smoke",
        )

    execution_adapter = (
        live_order_execution_adapter_factory(
            api_key=os.getenv("APCA_API_KEY_ID", ""),
            secret_key=os.getenv("APCA_API_SECRET_KEY", ""),
            paper=paper,
            base_url=broker_base_url,
        )
        if use_real_orders and readiness_gate.get("real_order_submission_allowed", True)
        else noop_order_execution_adapter_factory()
    )
    order_service = approval_gated_order_service_factory(
        checklist=checklist,
        approval_queue=approval_queue,
        execution_adapter=execution_adapter,
    )
    if submit_approved and use_real_orders and not readiness_gate.get(
        "real_order_submission_allowed", False
    ):
        submission_result = live_order_result_factory(
            request_id=approval_request.request_id,
            submitted_count=0,
            status="blocked",
            reason="readiness_gate_not_passed",
        )
    else:
        submission_result = (
            order_service.submit(approval_request.request_id) if submit_approved else None
        )

    final_request = approval_queue.get(approval_request.request_id)
    submission_payload = serialize_live_submission_result(
        submission_result,
        use_real_orders=use_real_orders,
    )
    gateway_registry = build_live_gateway_registry(
        broker=broker,
        market_data_component=market_data_feed,
        signal_provider=signal_provider,
        learning_provider=learning_provider,
        approval_queue=approval_queue,
        execution_adapter=execution_adapter,
    )
    watchlist_summary = build_watchlist_summary(
        signals=list(effective_signals),
        signal_sources=signal_sources,
        signal_errors=signal_errors,
        execution_profiles_by_ticker=execution_profiles_by_ticker,
        orders=list(final_request.orders),
        cross_sectional_selection=cross_sectional_selection,
        adaptive_universe=adaptive_universe_summary,
        learning_runtime=learning_runtime,
        learning_control_state=learning_control_state,
        kill_switch_state=kill_switch_state,
        live_mode_override=live_mode_override,
    )
    reconciliation_summary = build_reconciliation_summary(
        broker_snapshot=broker_snapshot,
        broker_positions=broker_positions,
        internal_account=account,
        projected_account=projected_account,
    )
    watchlist_artifact_paths = write_watchlist_summary_artifacts(
        summary=watchlist_summary,
        output_dir=output_dir,
    )
    reconciliation_artifact_paths = write_reconciliation_artifacts(
        output_dir=output_dir,
        reconciliation_summary=reconciliation_summary,
    )
    operator_artifact_paths = write_live_operator_artifacts(
        output_dir=output_dir,
        trade_date=trade_date,
        watchlist_summary=watchlist_summary,
        watchlist_artifact_paths=watchlist_artifact_paths,
        reconciliation_summary=reconciliation_summary,
        reconciliation_artifact_paths=reconciliation_artifact_paths,
        readiness_gate=readiness_gate,
        submission=submission_payload,
        approval_request_id=approval_request.request_id,
        approval_status=final_request.status,
        order_count=len(final_request.orders),
        signal_runtime=signal_runtime,
        risk_runtime=risk_runtime,
        learning_control_state=learning_control_state,
        kill_switch_state=kill_switch_state,
        live_mode_override=live_mode_override,
    )
    return LiveExecutionBundle(
        approval_request_id=approval_request.request_id,
        approval_status=final_request.status,
        order_count=len(final_request.orders),
        orders=list(final_request.orders),
        submission=submission_payload,
        gateway_registry=gateway_registry,
        watchlist_summary=watchlist_summary,
        watchlist_artifact_paths=watchlist_artifact_paths,
        reconciliation_summary=reconciliation_summary,
        reconciliation_artifact_paths=reconciliation_artifact_paths,
        operator_artifact_paths=operator_artifact_paths,
    )
