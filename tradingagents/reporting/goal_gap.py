from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from tradingagents.live.approval import resolve_approval_status


def _read_json(path: Path | None) -> dict[str, object]:
    if path is None or not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _resolve_live_smoke_approval_status(
    live_smoke: dict[str, object],
    *,
    live_smoke_result_path: Path | None,
) -> str | None:
    fallback_status = live_smoke.get("approval_status")
    raw_queue_path = live_smoke.get("approval_queue_path")
    request_id = live_smoke.get("approval_request_id")
    if not raw_queue_path or not request_id:
        return fallback_status

    candidates = [Path(str(raw_queue_path))]
    if live_smoke_result_path is not None:
        candidates.append(live_smoke_result_path.parent / str(raw_queue_path))

    for candidate in candidates:
        status = resolve_approval_status(
            str(candidate),
            str(request_id),
            fallback_status=None,
        )
        if status is not None:
            return status
    return fallback_status


def _clip_score(value: float) -> float:
    return round(max(0.0, min(value, 1.0)), 6)


def _score_threshold(
    observed: float | None,
    *,
    target: float,
    floor: float = 0.0,
) -> float:
    if observed is None:
        return 0.0
    if target <= floor:
        return 1.0
    return _clip_score((float(observed) - floor) / (target - floor))


def _score_inverse_threshold(
    observed: float | None,
    *,
    good: float,
    bad: float,
) -> float:
    if observed is None:
        return 0.0
    if bad <= good:
        return 1.0
    return _clip_score((bad - float(observed)) / (bad - good))


def _mean(values: list[float]) -> float:
    return 0.0 if not values else round(sum(values) / len(values), 6)


def _classify_stage(
    *,
    autonomous_low_freq_readiness: float,
    sample_generation: float,
    positive_return_evidence: float,
    high_frequency_readiness: float,
) -> str:
    if high_frequency_readiness < 0.25:
        if autonomous_low_freq_readiness < 0.5:
            return "research_platform_not_ready_for_autonomous_trading"
        if sample_generation < 0.6 or positive_return_evidence < 0.7:
            return "autonomous_low_frequency_possible_but_alpha_not_proven"
        return "autonomous_low_frequency_nearly_ready_but_not_hft_capable"
    if autonomous_low_freq_readiness < 0.5:
        return "execution_stack_not_ready"
    if positive_return_evidence < 0.5:
        return "alpha_not_proven"
    return "near_target"


def build_autonomy_goal_gap_report(
    *,
    batch_summary_path: Path,
    live_smoke_result_path: Path | None = None,
    go_live_package_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, object]:
    batch_summary = _read_json(batch_summary_path)
    live_smoke = dict(_read_json(live_smoke_result_path))
    live_smoke["approval_status"] = _resolve_live_smoke_approval_status(
        live_smoke,
        live_smoke_result_path=live_smoke_result_path,
    )
    go_live = _read_json(go_live_package_path)

    trade_activity = dict(batch_summary.get("trade_activity", {}) or {})
    performance = dict(
        batch_summary.get("after_cost_performance", batch_summary.get("performance", {}))
        or {}
    )
    learning_runtime = dict(batch_summary.get("learning_runtime", {}) or {})
    reconciliation_summary = dict(live_smoke.get("reconciliation_summary", {}) or {})
    projected_target_difference = dict(
        reconciliation_summary.get("projected_target_difference", {}) or {}
    )
    kill_switch_state = dict(live_smoke.get("kill_switch_state", {}) or {})

    platform_stability = _mean(
        [
            1.0 if int(batch_summary.get("error_count", 0) or 0) == 0 else 0.0,
            _score_inverse_threshold(
                float(batch_summary.get("fallback_ratio", 0.0) or 0.0),
                good=0.0,
                bad=0.2,
            ),
            1.0 if batch_summary.get("runtime_contract") else 0.3,
            1.0 if live_smoke.get("status") == "ok" else 0.2,
        ]
    )
    autonomous_execution = _mean(
        [
            1.0 if live_smoke.get("status") == "ok" else 0.0,
            1.0 if live_smoke.get("approval_status") in {"pending", "approved", "submitted"} else 0.3,
            1.0 if reconciliation_summary.get("status") == "matched" else 0.3,
            1.0 if projected_target_difference.get("status") == "matched" else 0.4,
            0.0 if kill_switch_state.get("active") else 1.0,
        ]
    )
    sample_generation = _mean(
        [
            _score_threshold(
                float(trade_activity.get("days_with_executions", 0) or 0.0),
                target=20.0,
                floor=0.0,
            ),
            _score_threshold(
                float(trade_activity.get("days_with_trade_evidence", 0) or 0.0),
                target=20.0,
                floor=0.0,
            ),
            _score_threshold(
                float(trade_activity.get("avg_gross_exposure_ratio", 0.0) or 0.0),
                target=0.05,
                floor=0.0,
            ),
        ]
    )
    positive_return_evidence = _mean(
        [
            _score_threshold(
                float(performance.get("total_return", 0.0) or 0.0),
                target=0.05,
                floor=0.0,
            ),
            _score_threshold(
                float(performance.get("excess_total_return", 0.0) or 0.0),
                target=0.05,
                floor=0.0,
            ),
            _score_threshold(
                float(performance.get("sharpe", 0.0) or 0.0),
                target=2.0,
                floor=0.0,
            ),
            _score_inverse_threshold(
                abs(float(performance.get("max_drawdown", 0.0) or 0.0)),
                good=0.05,
                bad=0.20,
            ),
        ]
    )
    learning_readiness = _mean(
        [
            _score_threshold(
                float(learning_runtime.get("model_loaded_runs", 0) or 0.0),
                target=10.0,
                floor=0.0,
            ),
            _score_threshold(
                float(learning_runtime.get("prediction_count", 0) or 0.0),
                target=50.0,
                floor=0.0,
            ),
            _score_threshold(
                float(learning_runtime.get("adjusted_count", 0) or 0.0),
                target=20.0,
                floor=0.0,
            ),
        ]
    )
    high_frequency_readiness = _mean([0.05, 0.1, 0.1])

    blockers: list[str] = []
    if float(trade_activity.get("avg_gross_exposure_ratio", 0.0) or 0.0) < 0.05:
        blockers.append("insufficient_exposure_to_validate_alpha")
    if float(trade_activity.get("days_with_executions", 0) or 0.0) < 20:
        blockers.append("insufficient_trade_count")
    if float(performance.get("total_return", 0.0) or 0.0) <= 0.0:
        blockers.append("after_cost_return_not_proven_positive")
    if float(performance.get("sharpe", 0.0) or 0.0) < 1.5:
        blockers.append("risk_adjusted_return_not_strong_enough")
    if live_smoke.get("status") != "ok":
        blockers.append("live_smoke_not_clean")
    if reconciliation_summary.get("status") != "matched":
        blockers.append("broker_sync_not_clean")
    if projected_target_difference.get("status") not in {"matched", None}:
        blockers.append("broker_state_still_far_from_internal_target")
    if bool(kill_switch_state.get("active")):
        blockers.append("learning_kill_switch_active")
    if go_live.get("overall_status") != "eligible_for_small_capital_go_live":
        blockers.append("go_live_gate_not_passed")
    blockers.append("current_architecture_not_suitable_for_hft")

    priority_actions = [
        {
            "priority": "P0",
            "focus": "提升有效交易频次并验证正期望",
            "why": "当前最大短板是执行样本和平均暴露不足，无法证明更高频主线是否具备 after-cost alpha。",
            "action": "优先提升 days_with_executions、days_with_trade_evidence、avg_gross_exposure_ratio，并把 after-cost 正收益保持为硬约束。",
        },
        {
            "priority": "P0",
            "focus": "目标状态闭环",
            "why": "当前 live 运维已能看到 projected target difference，但还未证明 broker 状态能稳定追上内部目标。",
            "action": "围绕 projected_target_difference 持续监控 drift，确认目标仓位与实际仓位收敛。",
        },
        {
            "priority": "P1",
            "focus": "学习闭环有效性",
            "why": "learning 已有预测/调整计数，但是否稳定改善收益仍需更长样本验证。",
            "action": "继续做 sample-out 窗口验证，要求 learning 对 after-cost 和 Sharpe 带来一致改善。",
        },
        {
            "priority": "P2",
            "focus": "高频目标重定义",
            "why": "当前 LLM 研究图架构并不适合高频执行。",
            "action": "把高频交易视为单独系统，不要在当前架构上直接追求 HFT。",
        },
    ]

    autonomous_low_frequency_readiness = _mean(
        [platform_stability, autonomous_execution, sample_generation, positive_return_evidence]
    )
    stage = _classify_stage(
        autonomous_low_freq_readiness=autonomous_low_frequency_readiness,
        sample_generation=sample_generation,
        positive_return_evidence=positive_return_evidence,
        high_frequency_readiness=high_frequency_readiness,
    )

    report = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "artifact_paths": {
            "batch_summary_path": str(batch_summary_path),
            "live_smoke_result_path": None if live_smoke_result_path is None else str(live_smoke_result_path),
            "go_live_package_path": None if go_live_package_path is None else str(go_live_package_path),
        },
        "target_definition": {
            "primary_goal": "bounded_higher_frequency_positive_after_cost_returns",
            "stretch_goal": "true_high_frequency_autonomous_trading",
        },
        "dimension_scores": {
            "platform_stability": platform_stability,
            "autonomous_execution": autonomous_execution,
            "sample_generation": sample_generation,
            "positive_return_evidence": positive_return_evidence,
            "learning_readiness": learning_readiness,
            "high_frequency_readiness": high_frequency_readiness,
        },
        "observed": {
            "trade_activity": trade_activity,
            "after_cost_performance": performance,
            "live_smoke": {
                "status": live_smoke.get("status"),
                "approval_status": live_smoke.get("approval_status"),
                "reconciliation_status": reconciliation_summary.get("status"),
                "projected_target_difference_status": projected_target_difference.get("status"),
                "kill_switch_active": bool(kill_switch_state.get("active")),
            },
            "go_live": {
                "overall_status": go_live.get("overall_status"),
                "failed_readiness_checks": go_live.get("failed_readiness_checks"),
            },
            "learning_runtime": learning_runtime,
        },
        "overall_assessment": {
            "stage": stage,
            "autonomous_low_frequency_readiness": autonomous_low_frequency_readiness,
            "high_frequency_readiness": high_frequency_readiness,
            "gap_summary": (
                "System is becoming a capable autonomous low-frequency research/execution platform, "
                "but positive after-cost alpha is not yet proven at sufficient exposure, and the stack is not suitable for HFT."
            ),
        },
        "blockers": blockers,
        "priority_actions": priority_actions,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report
