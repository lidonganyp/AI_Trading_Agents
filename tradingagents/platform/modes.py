from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RuntimeModeSpec:
    name: str
    description: str
    data_plane: str
    order_submission_mode: str
    allow_signal_fallback: bool
    allow_learning_overlay: bool
    allow_learning_writeback: bool
    allow_real_orders: bool
    requires_account_sync: bool
    requires_manual_approval: bool
    requires_readiness_gate: bool
    requires_operator_checklist: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_RUNTIME_MODE_SPECS: dict[str, RuntimeModeSpec] = {
    "research": RuntimeModeSpec(
        name="research",
        description="Research-only graph execution without allocation or order submission.",
        data_plane="historical",
        order_submission_mode="none",
        allow_signal_fallback=False,
        allow_learning_overlay=False,
        allow_learning_writeback=False,
        allow_real_orders=False,
        requires_account_sync=False,
        requires_manual_approval=False,
        requires_readiness_gate=False,
        requires_operator_checklist=False,
    ),
    "paper": RuntimeModeSpec(
        name="paper",
        description="Simulated execution with internal account state and paper broker semantics.",
        data_plane="historical_or_live",
        order_submission_mode="simulated",
        allow_signal_fallback=True,
        allow_learning_overlay=True,
        allow_learning_writeback=True,
        allow_real_orders=False,
        requires_account_sync=False,
        requires_manual_approval=False,
        requires_readiness_gate=False,
        requires_operator_checklist=False,
    ),
    "shadow": RuntimeModeSpec(
        name="shadow",
        description="Live-market observation with simulated intent generation and drift capture.",
        data_plane="live_with_historical_fallback",
        order_submission_mode="shadow_monitor",
        allow_signal_fallback=True,
        allow_learning_overlay=True,
        allow_learning_writeback=True,
        allow_real_orders=False,
        requires_account_sync=False,
        requires_manual_approval=False,
        requires_readiness_gate=False,
        requires_operator_checklist=False,
    ),
    "live_smoke": RuntimeModeSpec(
        name="live_smoke",
        description="Live readiness run with approval workflow but no required real order submission.",
        data_plane="live",
        order_submission_mode="approval_gated_noop",
        allow_signal_fallback=True,
        allow_learning_overlay=True,
        allow_learning_writeback=True,
        allow_real_orders=False,
        requires_account_sync=True,
        requires_manual_approval=True,
        requires_readiness_gate=True,
        requires_operator_checklist=True,
    ),
    "live_submit": RuntimeModeSpec(
        name="live_submit",
        description="Live readiness run with real broker submission enabled behind approval and gates.",
        data_plane="live",
        order_submission_mode="approval_gated_live",
        allow_signal_fallback=True,
        allow_learning_overlay=True,
        allow_learning_writeback=True,
        allow_real_orders=True,
        requires_account_sync=True,
        requires_manual_approval=True,
        requires_readiness_gate=True,
        requires_operator_checklist=True,
    ),
}


def get_runtime_mode_spec(name: str) -> RuntimeModeSpec:
    normalized = str(name).strip().lower()
    try:
        return _RUNTIME_MODE_SPECS[normalized]
    except KeyError as exc:
        available = ", ".join(sorted(_RUNTIME_MODE_SPECS))
        raise ValueError(f"Unsupported runtime mode: {name!r}. Available: {available}") from exc


def list_runtime_modes() -> list[RuntimeModeSpec]:
    return list(_RUNTIME_MODE_SPECS.values())
