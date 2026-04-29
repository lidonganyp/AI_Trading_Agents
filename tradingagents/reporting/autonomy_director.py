from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from tradingagents.optimizer import StrategyProfile

from .goal_gap import build_autonomy_goal_gap_report


def _read_json(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _append_note(existing: str, note: str) -> str:
    existing = str(existing or "").strip()
    note = str(note or "").strip()
    if not existing:
        return note
    if not note:
        return existing
    return f"{existing} {note}".strip()


def _candidate_signature(profile: StrategyProfile) -> tuple[Any, ...]:
    payload = profile.to_dict()
    keys = (
        "selected_analysts",
        "graph_mode",
        "max_positions",
        "max_position_weight",
        "total_long_exposure",
        "min_confidence",
        "min_rebalance_weight_delta",
        "probe_min_rebalance_weight_delta",
        "enable_selective_hold_upgrade",
        "enable_selective_source_long_promotion",
        "enable_native_long_quality_veto",
        "enable_native_long_quality_tier_veto",
        "enable_hold_pilot_positions",
        "hold_pilot_target_weight",
        "hold_pilot_probability_threshold",
        "hold_pilot_expected_return_threshold",
        "hold_pilot_confidence_relaxation",
        "enable_buyish_confidence_relief",
        "buyish_confidence_relief_weight_cap",
        "buyish_confidence_relief_threshold",
        "buyish_confidence_relief_probability_threshold",
        "buyish_confidence_relief_expected_return_threshold",
        "buyish_confidence_relief_min_net_edge",
        "enable_single_name_short_probe",
        "total_short_exposure",
        "max_short_positions",
        "max_short_probe_weight",
        "short_probe_probability_threshold",
        "short_probe_expected_return_threshold",
        "short_probe_confidence_floor",
        "short_probe_min_net_edge",
        "adaptive_universe",
        "adaptive_universe_target_size",
        "adaptive_universe_file",
    )
    signature: list[Any] = []
    for key in keys:
        value = payload.get(key)
        if isinstance(value, list):
            signature.append(tuple(value))
        elif isinstance(value, dict):
            signature.append(tuple(sorted(value.items())))
        else:
            signature.append(value)
    return tuple(signature)


def _profile_diff(base: StrategyProfile, candidate: StrategyProfile) -> dict[str, Any]:
    base_payload = base.to_dict()
    candidate_payload = candidate.to_dict()
    ignored = {"name", "notes", "source", "promotion_metadata"}
    return {
        key: candidate_payload[key]
        for key in sorted(candidate_payload)
        if key not in ignored and candidate_payload.get(key) != base_payload.get(key)
    }


def _mutate_profile(
    base_profile: StrategyProfile,
    *,
    suffix: str,
    mutation_type: str,
    hypothesis: str,
    updates: dict[str, Any],
) -> StrategyProfile:
    payload = base_profile.to_dict()
    metadata = dict(payload.get("promotion_metadata", {}) or {})
    metadata["autonomy_mutation"] = {
        "mutation_type": mutation_type,
        "hypothesis": hypothesis,
        "base_profile": base_profile.name,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    payload.update(updates)
    payload["name"] = f"{base_profile.name}_{suffix}"
    payload["source"] = "autonomy_director"
    payload["notes"] = _append_note(
        payload.get("notes", ""),
        f"[autonomy_director:{mutation_type}] {hypothesis}",
    )
    payload["promotion_metadata"] = metadata
    return StrategyProfile.from_dict(payload)


def _dedupe_candidates(candidates: list[StrategyProfile]) -> list[StrategyProfile]:
    unique: list[StrategyProfile] = []
    seen: set[tuple[Any, ...]] = set()
    for candidate in candidates:
        signature = _candidate_signature(candidate)
        if signature in seen:
            continue
        seen.add(signature)
        unique.append(candidate)
    return unique


def _default_expansion_universe_path() -> str:
    candidate = Path("./assets/bootstrap_universe_us_largecap.txt")
    return str(candidate) if candidate.exists() else "./assets/bootstrap_universe_us_largecap.txt"


def generate_strategy_repair_candidates(
    *,
    base_profile: StrategyProfile,
    batch_summary: dict[str, Any],
    live_smoke_result: dict[str, Any] | None = None,
    go_live_package: dict[str, Any] | None = None,
) -> list[StrategyProfile]:
    live_smoke_result = dict(live_smoke_result or {})
    go_live_package = dict(go_live_package or {})

    performance = dict(
        batch_summary.get("after_cost_performance", batch_summary.get("performance", {}))
        or {}
    )
    trade_activity = dict(batch_summary.get("trade_activity", {}) or {})
    learning_monitor = dict(
        (((live_smoke_result.get("learning_runtime") or {}).get("monitor")) or {})
    )
    recent_metrics = dict(
        ((((learning_monitor.get("online_metrics") or {}).get("recent_30d")) or {}))
    )
    false_breakout_rate = recent_metrics.get("false_breakout_rate")

    total_return = _to_float(performance.get("total_return"))
    sharpe = _to_float(performance.get("sharpe"))
    avg_gross_exposure_ratio = _to_float(trade_activity.get("avg_gross_exposure_ratio"))
    days_with_executions = _to_int(trade_activity.get("days_with_executions"))
    go_live_status = str(go_live_package.get("overall_status", "") or "").strip().lower()

    candidates: list[StrategyProfile] = []

    if avg_gross_exposure_ratio < 0.05 or days_with_executions < 12:
        candidates.append(
            _mutate_profile(
                base_profile,
                suffix="auto_density_relief",
                mutation_type="increase_signal_density",
                hypothesis="Relax long-entry gating slightly to produce more deployable longs without broad strategy rewrite.",
                updates={
                    "max_positions": min(int(base_profile.max_positions) + 2, 10),
                    "total_long_exposure": min(float(base_profile.total_long_exposure) + 0.10, 0.70),
                    "min_confidence": max(float(base_profile.min_confidence) - 0.04, 0.56),
                    "min_rebalance_weight_delta": max(float(base_profile.min_rebalance_weight_delta) - 0.005, 0.01),
                    "probe_min_rebalance_weight_delta": min(
                        float(base_profile.probe_min_rebalance_weight_delta),
                        0.006,
                    ),
                    "enable_buyish_confidence_relief": True,
                    "buyish_confidence_relief_weight_cap": max(
                        float(base_profile.buyish_confidence_relief_weight_cap),
                        0.03,
                    ),
                    "buyish_confidence_relief_threshold": min(
                        float(base_profile.buyish_confidence_relief_threshold),
                        0.10,
                    ),
                    "buyish_confidence_relief_probability_threshold": min(
                        float(base_profile.buyish_confidence_relief_probability_threshold),
                        0.22,
                    ),
                },
            )
        )
        candidates.append(
            _mutate_profile(
                base_profile,
                suffix="auto_hold_pilot",
                mutation_type="increase_actionability",
                hypothesis="Convert borderline HOLD names into tiny pilot positions so the system can learn faster and validate alpha density.",
                updates={
                    "max_positions": min(int(base_profile.max_positions) + 1, 10),
                    "total_long_exposure": min(float(base_profile.total_long_exposure) + 0.05, 0.65),
                    "probe_min_rebalance_weight_delta": min(
                        float(base_profile.probe_min_rebalance_weight_delta),
                        0.005,
                    ),
                    "enable_hold_pilot_positions": True,
                    "hold_pilot_target_weight": min(max(float(base_profile.hold_pilot_target_weight), 0.02), 0.05),
                    "hold_pilot_probability_threshold": min(
                        float(base_profile.hold_pilot_probability_threshold),
                        0.12,
                    ),
                    "hold_pilot_expected_return_threshold": min(
                        float(base_profile.hold_pilot_expected_return_threshold),
                        0.004,
                    ),
                    "hold_pilot_confidence_relaxation": max(
                        float(base_profile.hold_pilot_confidence_relaxation),
                        0.16,
                    ),
                },
            )
        )
        if total_return > 0.0:
            candidates.append(
                _mutate_profile(
                    base_profile,
                    suffix="auto_mainline_frequency",
                    mutation_type="increase_frequency_with_positive_edge",
                    hypothesis="Push the mainline toward higher deployable trade frequency with small probes and finer rebalance granularity, while still requiring positive after-cost sample-out performance.",
                    updates={
                        "max_positions": min(int(base_profile.max_positions) + 2, 10),
                        "total_long_exposure": min(float(base_profile.total_long_exposure) + 0.05, 0.65),
                        "min_confidence": max(float(base_profile.min_confidence) - 0.02, 0.58),
                        "min_rebalance_weight_delta": min(
                            float(base_profile.min_rebalance_weight_delta),
                            0.008,
                        ),
                        "probe_min_rebalance_weight_delta": min(
                            float(base_profile.probe_min_rebalance_weight_delta),
                            0.004,
                        ),
                        "enable_hold_pilot_positions": True,
                        "hold_pilot_target_weight": min(
                            max(float(base_profile.hold_pilot_target_weight), 0.03),
                            0.05,
                        ),
                        "hold_pilot_probability_threshold": min(
                            float(base_profile.hold_pilot_probability_threshold),
                            0.12,
                        ),
                        "hold_pilot_expected_return_threshold": min(
                            float(base_profile.hold_pilot_expected_return_threshold),
                            0.004,
                        ),
                        "hold_pilot_confidence_relaxation": max(
                            float(base_profile.hold_pilot_confidence_relaxation),
                            0.16,
                        ),
                        "enable_buyish_confidence_relief": True,
                        "buyish_confidence_relief_weight_cap": max(
                            float(base_profile.buyish_confidence_relief_weight_cap),
                            0.03,
                        ),
                        "buyish_confidence_relief_threshold": min(
                            float(base_profile.buyish_confidence_relief_threshold),
                            0.10,
                        ),
                        "buyish_confidence_relief_probability_threshold": min(
                            float(base_profile.buyish_confidence_relief_probability_threshold),
                            0.22,
                        ),
                        "buyish_confidence_relief_expected_return_threshold": min(
                            float(base_profile.buyish_confidence_relief_expected_return_threshold),
                            0.004,
                        ),
                        "enable_selective_hold_upgrade": True,
                    },
                )
            )

    if not bool(base_profile.adaptive_universe):
        expansion_universe_path = _default_expansion_universe_path()
        if Path(expansion_universe_path).exists():
            candidates.append(
                _mutate_profile(
                    base_profile,
                    suffix="auto_adaptive_universe",
                    mutation_type="broaden_search_space",
                    hypothesis="Expand the watchlist with a larger but still bounded large-cap universe to reduce single-name dependence.",
                    updates={
                        "adaptive_universe": True,
                        "adaptive_universe_file": expansion_universe_path,
                        "adaptive_universe_target_size": max(
                            int(base_profile.adaptive_universe_target_size),
                            min(int(base_profile.max_positions) + 3, 8),
                        ),
                        "max_positions": min(int(base_profile.max_positions) + 2, 8),
                        "min_confidence": max(float(base_profile.min_confidence) - 0.02, 0.58),
                        "enable_native_long_quality_veto": True,
                        "enable_native_long_quality_tier_veto": True,
                    },
                )
            )

    if total_return <= 0.0 or sharpe < 1.0:
        candidates.append(
            _mutate_profile(
                base_profile,
                suffix="auto_quality_reset",
                mutation_type="protect_against_false_breakouts",
                hypothesis="Keep the system long-only but rebalance quality filters so extra activity does not come from weak breakout chasing.",
                updates={
                    "min_confidence": min(float(base_profile.min_confidence) + 0.02, 0.78),
                    "total_long_exposure": max(float(base_profile.total_long_exposure) - 0.05, 0.30),
                    "enable_native_long_quality_veto": True,
                    "enable_native_long_quality_tier_veto": True,
                    "enable_buyish_confidence_relief": False,
                    "enable_hold_pilot_positions": False,
                },
            )
        )

    if false_breakout_rate is not None and _to_float(false_breakout_rate, default=0.0) >= 0.20:
        candidates.append(
            _mutate_profile(
                base_profile,
                suffix="auto_breakout_defense",
                mutation_type="suppress_recent_breakout_failures",
                hypothesis="Recent breakout failures justify a more defensive long filter before any autonomy expansion.",
                updates={
                    "min_confidence": min(float(base_profile.min_confidence) + 0.03, 0.80),
                    "total_long_exposure": max(float(base_profile.total_long_exposure) - 0.08, 0.25),
                    "enable_native_long_quality_veto": True,
                    "enable_native_long_quality_tier_veto": True,
                    "enable_buyish_confidence_relief": False,
                    "enable_hold_pilot_positions": False,
                },
            )
        )

    if not candidates:
        candidates.append(
            _mutate_profile(
                base_profile,
                suffix="auto_walk_forward_refresh",
                mutation_type="refresh_search_space",
                hypothesis="No obvious single failure mode was detected, so run a broader walk-forward search around the current profile.",
                updates={
                    "max_positions": min(int(base_profile.max_positions) + 1, 10),
                    "min_confidence": max(float(base_profile.min_confidence) - 0.02, 0.55),
                },
            )
        )

    if go_live_status == "eligible_for_small_capital_go_live":
        candidates.append(
            _mutate_profile(
                base_profile,
                suffix="auto_live_candidate",
                mutation_type="prepare_bounded_live_autonomy",
                hypothesis="If gates are already passing, prepare a bounded next candidate for shadow-to-live autonomy comparison.",
                updates={
                    "total_long_exposure": min(float(base_profile.total_long_exposure) + 0.05, 0.60),
                    "min_confidence": max(float(base_profile.min_confidence) - 0.01, 0.58),
                },
            )
        )

    return _dedupe_candidates(candidates)


def _control_phase(goal_gap: dict[str, Any]) -> str:
    blockers = set(goal_gap.get("blockers", []) or [])
    if {
        "after_cost_return_not_proven_positive",
        "risk_adjusted_return_not_strong_enough",
        "insufficient_trade_count",
        "insufficient_exposure_to_validate_alpha",
    } & blockers:
        return "paper_repair_loop"
    if {
        "live_smoke_not_clean",
        "broker_sync_not_clean",
        "broker_state_still_far_from_internal_target",
    } & blockers:
        return "shadow_repair_loop"
    return "bounded_live_autonomy_candidate"


def _autonomous_order_submission_allowed(
    *,
    goal_gap: dict[str, Any],
    live_smoke_result: dict[str, Any],
    go_live_package: dict[str, Any],
) -> bool:
    blockers = set(goal_gap.get("blockers", []) or [])
    live_smoke_status = str(live_smoke_result.get("status", "") or "").strip().lower()
    kill_switch_active = bool(((live_smoke_result.get("kill_switch_state") or {}).get("active")))
    go_live_status = str(go_live_package.get("overall_status", "") or "").strip().lower()
    hard_blockers = {
        "after_cost_return_not_proven_positive",
        "risk_adjusted_return_not_strong_enough",
        "insufficient_trade_count",
        "insufficient_exposure_to_validate_alpha",
        "live_smoke_not_clean",
        "broker_sync_not_clean",
        "broker_state_still_far_from_internal_target",
        "go_live_gate_not_passed",
    }
    return (
        live_smoke_status == "ok"
        and not kill_switch_active
        and go_live_status == "eligible_for_small_capital_go_live"
        and not (hard_blockers & blockers)
    )


def build_autonomy_director_report(
    *,
    strategy_profile_path: Path,
    batch_summary_path: Path,
    live_smoke_result_path: Path | None = None,
    go_live_package_path: Path | None = None,
    output_path: Path | None = None,
    candidate_catalog_path: Path | None = None,
) -> dict[str, Any]:
    base_profile = StrategyProfile.read_json(strategy_profile_path)
    live_smoke_result = _read_json(live_smoke_result_path)
    go_live_package = _read_json(go_live_package_path)
    batch_summary = _read_json(batch_summary_path)
    goal_gap = build_autonomy_goal_gap_report(
        batch_summary_path=batch_summary_path,
        live_smoke_result_path=live_smoke_result_path,
        go_live_package_path=go_live_package_path,
    )

    candidates = generate_strategy_repair_candidates(
        base_profile=base_profile,
        batch_summary=batch_summary,
        live_smoke_result=live_smoke_result,
        go_live_package=go_live_package,
    )
    resolved_candidate_catalog_path = (
        None if candidate_catalog_path is None else candidate_catalog_path.resolve()
    )
    if resolved_candidate_catalog_path is not None:
        resolved_candidate_catalog_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_candidate_catalog_path.write_text(
            json.dumps([candidate.to_dict() for candidate in candidates], indent=2, sort_keys=True),
            encoding="utf-8",
        )

    autonomous_live_allowed = _autonomous_order_submission_allowed(
        goal_gap=goal_gap,
        live_smoke_result=live_smoke_result,
        go_live_package=go_live_package,
    )
    current_phase = _control_phase(goal_gap)
    candidate_entries = [
        {
            "name": candidate.name,
            "hypothesis": (
                (((candidate.to_dict().get("promotion_metadata") or {}).get("autonomy_mutation")) or {}).get("hypothesis")
            ),
            "mutation_type": (
                (((candidate.to_dict().get("promotion_metadata") or {}).get("autonomy_mutation")) or {}).get("mutation_type")
            ),
            "parameter_changes": _profile_diff(base_profile, candidate),
        }
        for candidate in candidates
    ]
    actions = [
        {
            "priority": "P0",
            "action": "re-architect_on_existing_stack",
            "reason": "The repo already contains backtest, learning, shadow, live broker, checklist, and order services.",
        },
        {
            "priority": "P0",
            "action": "keep_live_order_autonomy_disabled",
            "reason": (
                "Current evidence does not yet justify autonomous real-money order submission."
                if not autonomous_live_allowed
                else "Current gates pass, but bounded rollout and automatic reversion should still remain in force."
            ),
        },
        {
            "priority": "P0",
            "action": "run_self_repair_candidate_cycle",
            "reason": "Use bounded strategy mutations to repair signal density and/or quality before any broader autonomy step.",
            "candidate_count": len(candidates),
            "candidate_catalog_path": (
                None
                if resolved_candidate_catalog_path is None
                else str(resolved_candidate_catalog_path)
            ),
        },
        {
            "priority": "P1",
            "action": "promote_only_after_sample_out_pass",
            "reason": "Autonomy must be tied to sample-out promotion gates, not in-sample score improvements.",
        },
    ]

    payload = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_strategy_profile_path": str(strategy_profile_path.resolve()),
        "base_strategy_profile": base_profile.to_dict(),
        "architecture_decision": {
            "recommended_path": "re-architect_on_existing_stack",
            "rewrite_recommended": False,
            "reasons": [
                "Existing repo already implements execution, learning, paper, shadow, live, and readiness gates.",
                "The missing layer is an autonomy control plane with self-repair loops, not a brand-new broker/research stack.",
                "Deleting the repo would discard validated operational controls without solving the alpha-quality problem.",
            ],
        },
        "control_plane": {
            "target_architecture": "planner_evaluator_mutator_control_plane",
            "current_phase": current_phase,
            "autonomous_order_submission_allowed": autonomous_live_allowed,
            "required_before_live_autonomy": [
                "positive_after_cost_sample_out_return",
                "strong_sample_out_sharpe",
                "sufficient_trade_count_and_exposure",
                "clean_live_smoke_and_broker_reconciliation",
                "automatic_reversion_and_kill_switch_enforcement",
            ],
        },
        "goal_gap": goal_gap,
        "candidate_count": len(candidates),
        "candidate_catalog_path": (
            None if resolved_candidate_catalog_path is None else str(resolved_candidate_catalog_path)
        ),
        "candidate_profiles": candidate_entries,
        "actions": actions,
    }
    if output_path is not None:
        resolved_output_path = output_path.resolve()
        resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_output_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        payload["output_path"] = str(resolved_output_path)
    return payload
