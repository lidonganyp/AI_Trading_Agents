from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from tradingagents.live.approval import ManualApprovalQueue
from tradingagents.live.checklist import LiveTradingChecklist


def _resolve_path(repo_root: Path, raw_path: str | Path | None) -> Path | None:
    if raw_path is None:
        return None
    text = str(raw_path).strip()
    if not text:
        return None
    candidate = Path(text)
    if candidate.is_absolute():
        return candidate.resolve()
    return (repo_root / candidate).resolve()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_utc_timestamp(raw_value: Any) -> datetime | None:
    raw = str(raw_value or "").strip()
    if not raw:
        return None
    normalized = raw.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def sync_checklist_with_product_controls(
    *,
    controls_path: str | Path,
    checklist_path: str | Path,
    report_path: str | Path | None = None,
    repo_root: str | Path | None = None,
    current_time_utc: datetime | None = None,
) -> dict[str, Any]:
    resolved_repo_root = Path(repo_root or Path.cwd()).resolve()
    resolved_controls_path = _resolve_path(resolved_repo_root, controls_path)
    if resolved_controls_path is None or not resolved_controls_path.exists():
        raise FileNotFoundError(f"Product controls path not found: {controls_path}")
    resolved_checklist_path = _resolve_path(resolved_repo_root, checklist_path)
    if resolved_checklist_path is None:
        raise ValueError("checklist_path is required")
    resolved_report_path = _resolve_path(resolved_repo_root, report_path)
    if resolved_report_path is None:
        resolved_report_path = (resolved_repo_root / "results" / "automation_logs" / "low_freq_product_checklist_status.json").resolve()

    current_time_utc = (current_time_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    controls = _load_json(resolved_controls_path)
    checklist = (
        LiveTradingChecklist.read_json(str(resolved_checklist_path))
        if resolved_checklist_path.exists()
        else LiveTradingChecklist.default()
    )

    statuses: dict[str, dict[str, Any]] = {}

    risk_limits = dict(controls.get("risk_limits") or {})
    risk_required_fields = [
        "max_positions",
        "max_position_weight",
        "total_long_exposure",
        "total_short_exposure",
        "max_gross_exposure",
        "max_daily_turnover_ratio",
        "max_portfolio_beta",
    ]
    risk_missing = [field for field in risk_required_fields if risk_limits.get(field) in {None, ""}]
    risk_completed = (
        bool(risk_limits.get("approved"))
        and not risk_missing
        and str(risk_limits.get("reviewed_by", "")).strip() != ""
        and str(risk_limits.get("reviewed_at_utc", "")).strip() != ""
    )
    risk_notes = (
        f"approved={bool(risk_limits.get('approved'))} "
        f"reviewed_by={risk_limits.get('reviewed_by', 'n/a')} "
        f"reviewed_at_utc={risk_limits.get('reviewed_at_utc', 'n/a')} "
        f"max_positions={risk_limits.get('max_positions', 'n/a')} "
        f"max_position_weight={risk_limits.get('max_position_weight', 'n/a')} "
        f"total_long_exposure={risk_limits.get('total_long_exposure', 'n/a')} "
        f"max_gross_exposure={risk_limits.get('max_gross_exposure', 'n/a')}"
    )
    if risk_missing:
        risk_notes += f" missing={','.join(risk_missing)}"
    checklist.mark("risk_limits", completed=risk_completed, notes=risk_notes)
    statuses["risk_limits"] = {
        "completed": risk_completed,
        "missing_fields": risk_missing,
        "notes": risk_notes,
    }

    kill_switch = dict(controls.get("kill_switch") or {})
    kill_switch_artifact_path = _resolve_path(resolved_repo_root, kill_switch.get("test_artifact_path"))
    kill_switch_artifact = {}
    kill_switch_fresh = False
    if kill_switch_artifact_path is not None and kill_switch_artifact_path.exists():
        kill_switch_artifact = _load_json(kill_switch_artifact_path)
        tested_at = _parse_utc_timestamp(kill_switch_artifact.get("tested_at_utc"))
        max_test_age_days = int(kill_switch.get("max_test_age_days", 30) or 30)
        if tested_at is not None:
            kill_switch_fresh = (current_time_utc - tested_at).total_seconds() <= max_test_age_days * 86400
    kill_switch_completed = (
        kill_switch.get("required", True)
        and bool(kill_switch_artifact.get("status") == "ok")
        and bool(kill_switch_artifact.get("verified_active"))
        and kill_switch_fresh
    )
    kill_switch_notes = (
        f"artifact_path={kill_switch_artifact_path} "
        f"artifact_status={kill_switch_artifact.get('status', 'missing')} "
        f"verified_active={kill_switch_artifact.get('verified_active')} "
        f"tested_at_utc={kill_switch_artifact.get('tested_at_utc', 'n/a')} "
        f"fresh={kill_switch_fresh}"
    )
    checklist.mark("kill_switch", completed=kill_switch_completed, notes=kill_switch_notes)
    statuses["kill_switch"] = {
        "completed": kill_switch_completed,
        "artifact_path": None if kill_switch_artifact_path is None else str(kill_switch_artifact_path),
        "artifact": kill_switch_artifact,
        "fresh": kill_switch_fresh,
        "notes": kill_switch_notes,
    }

    capital_limit = dict(controls.get("capital_limit") or {})
    max_live_capital = capital_limit.get("max_live_capital_usd")
    try:
        max_live_capital_value = float(max_live_capital)
    except (TypeError, ValueError):
        max_live_capital_value = 0.0
    capital_completed = (
        bool(capital_limit.get("approved"))
        and max_live_capital_value > 0.0
        and str(capital_limit.get("approved_by", "")).strip() != ""
        and str(capital_limit.get("approved_at_utc", "")).strip() != ""
    )
    capital_notes = (
        f"approved={bool(capital_limit.get('approved'))} "
        f"approved_by={capital_limit.get('approved_by', 'n/a')} "
        f"approved_at_utc={capital_limit.get('approved_at_utc', 'n/a')} "
        f"max_live_capital_usd={max_live_capital_value:g}"
    )
    checklist.mark("capital_limit", completed=capital_completed, notes=capital_notes)
    statuses["capital_limit"] = {
        "completed": capital_completed,
        "max_live_capital_usd": max_live_capital_value,
        "notes": capital_notes,
    }

    manual_approval = dict(controls.get("manual_approval") or {})
    approval_queue_path = _resolve_path(resolved_repo_root, manual_approval.get("approval_queue_path"))
    approval_scripts = [
        _resolve_path(resolved_repo_root, item)
        for item in list(manual_approval.get("approval_scripts", []) or [])
    ]
    approval_scripts = [item for item in approval_scripts if item is not None]
    if approval_queue_path is not None:
        ManualApprovalQueue(str(approval_queue_path))
        if not approval_queue_path.exists():
            approval_queue_path.write_text("[]\n", encoding="utf-8")
    missing_approval_scripts = [str(item) for item in approval_scripts if not item.exists()]
    manual_completed = (
        bool(manual_approval.get("enabled"))
        and approval_queue_path is not None
        and approval_queue_path.exists()
        and not missing_approval_scripts
    )
    manual_notes = (
        f"enabled={bool(manual_approval.get('enabled'))} "
        f"queue_path={approval_queue_path} "
        f"scripts_checked={len(approval_scripts)} "
        f"missing_scripts={missing_approval_scripts}"
    )
    checklist.mark("manual_approval", completed=manual_completed, notes=manual_notes)
    statuses["manual_approval"] = {
        "completed": manual_completed,
        "approval_queue_path": None if approval_queue_path is None else str(approval_queue_path),
        "missing_scripts": missing_approval_scripts,
        "notes": manual_notes,
    }

    resolved_checklist_path.parent.mkdir(parents=True, exist_ok=True)
    checklist.write_json(str(resolved_checklist_path))
    resolved_report_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at_utc": current_time_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "product_name": controls.get("product_name"),
        "operator_directive": controls.get("operator_directive"),
        "controls_path": str(resolved_controls_path),
        "checklist_path": str(resolved_checklist_path),
        "checklist_ready": checklist.is_ready(),
        "statuses": statuses,
    }
    resolved_report_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    payload["report_path"] = str(resolved_report_path)
    return payload
