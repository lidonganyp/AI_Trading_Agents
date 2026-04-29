from __future__ import annotations

from dataclasses import asdict, dataclass
import json

from tradingagents.live.review import DriftSummary


@dataclass(frozen=True)
class LiveReadinessThresholds:
    min_completed_days: int = 20
    min_total_return: float = 0.0
    min_after_cost_excess_return: float = 0.0
    min_stressed_after_cost_excess_return: float = 0.0
    min_sharpe: float = 1.0
    min_days_with_trade_evidence: int = 5
    min_days_with_executions: int = 2
    min_trade_evidence_day_ratio: float = 0.25
    min_avg_gross_exposure_ratio: float = 0.05
    max_drawdown: float = 0.15
    max_fallback_ratio: float = 0.25
    max_avg_daily_turnover_ratio: float = 0.25
    max_mean_adverse_drift_bps: float = 25.0


@dataclass(frozen=True)
class LiveReadinessCheck:
    name: str
    passed: bool
    observed: float | int | None
    threshold: float | int | None
    comparator: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class LiveReadinessReport:
    passed: bool
    checks: list[LiveReadinessCheck]

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "checks": [check.to_dict() for check in self.checks],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "LiveReadinessReport":
        return cls(
            passed=bool(payload.get("passed", False)),
            checks=[
                LiveReadinessCheck(
                    name=item["name"],
                    passed=bool(item["passed"]),
                    observed=item.get("observed"),
                    threshold=item.get("threshold"),
                    comparator=str(item.get("comparator", "")),
                    message=str(item.get("message", "")),
                )
                for item in payload.get("checks", [])
            ],
        )

    def write_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)

    @classmethod
    def read_json(cls, path: str) -> "LiveReadinessReport":
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls.from_dict(payload)


def evaluate_live_readiness(
    *,
    batch_summary: dict,
    drift_summary: DriftSummary | None = None,
    thresholds: LiveReadinessThresholds | None = None,
) -> LiveReadinessReport:
    thresholds = thresholds or LiveReadinessThresholds()
    checks: list[LiveReadinessCheck] = []

    completed_days = int(batch_summary.get("completed_count", 0) or 0)
    checks.append(
        LiveReadinessCheck(
            name="completed_days",
            passed=completed_days >= thresholds.min_completed_days,
            observed=completed_days,
            threshold=thresholds.min_completed_days,
            comparator=">=",
            message="Paper/shadow validation should cover enough completed days.",
        )
    )

    trade_activity = dict(batch_summary.get("trade_activity", {}) or {})
    days_with_trade_evidence = trade_activity.get("days_with_trade_evidence")
    checks.append(
        LiveReadinessCheck(
            name="days_with_trade_evidence",
            passed=(
                days_with_trade_evidence is not None
                and int(days_with_trade_evidence) >= thresholds.min_days_with_trade_evidence
            ),
            observed=(
                None
                if days_with_trade_evidence is None
                else int(days_with_trade_evidence)
            ),
            threshold=thresholds.min_days_with_trade_evidence,
            comparator=">=",
            message="Validation should contain enough days with actual exposure or executed trading behavior.",
        )
    )

    days_with_executions = trade_activity.get("days_with_executions")
    checks.append(
        LiveReadinessCheck(
            name="days_with_executions",
            passed=(
                days_with_executions is not None
                and int(days_with_executions) >= thresholds.min_days_with_executions
            ),
            observed=(
                None
                if days_with_executions is None
                else int(days_with_executions)
            ),
            threshold=thresholds.min_days_with_executions,
            comparator=">=",
            message="Validation should include repeated executed trades, not just hypothetical allocations.",
        )
    )

    trade_evidence_day_ratio = trade_activity.get("trade_evidence_day_ratio")
    checks.append(
        LiveReadinessCheck(
            name="trade_evidence_day_ratio",
            passed=(
                trade_evidence_day_ratio is not None
                and float(trade_evidence_day_ratio) >= thresholds.min_trade_evidence_day_ratio
            ),
            observed=(
                None
                if trade_evidence_day_ratio is None
                else round(float(trade_evidence_day_ratio), 6)
            ),
            threshold=thresholds.min_trade_evidence_day_ratio,
            comparator=">=",
            message="A meaningful share of the validation window should contain real trade evidence.",
        )
    )

    avg_gross_exposure_ratio = trade_activity.get("avg_gross_exposure_ratio")
    checks.append(
        LiveReadinessCheck(
            name="avg_gross_exposure_ratio",
            passed=(
                avg_gross_exposure_ratio is not None
                and float(avg_gross_exposure_ratio) >= thresholds.min_avg_gross_exposure_ratio
            ),
            observed=(
                None
                if avg_gross_exposure_ratio is None
                else round(float(avg_gross_exposure_ratio), 6)
            ),
            threshold=thresholds.min_avg_gross_exposure_ratio,
            comparator=">=",
            message="Average deployed capital should be high enough to rule out near-cash sample windows.",
        )
    )

    performance = batch_summary.get("after_cost_performance") or batch_summary.get("performance") or {}
    total_return = float(performance.get("total_return", 0.0) or 0.0)
    checks.append(
        LiveReadinessCheck(
            name="total_return",
            passed=total_return >= thresholds.min_total_return,
            observed=round(total_return, 6),
            threshold=thresholds.min_total_return,
            comparator=">=",
            message="Paper strategy should be non-negative after current assumptions.",
        )
    )

    after_cost_excess_return = performance.get("excess_total_return")
    checks.append(
        LiveReadinessCheck(
            name="after_cost_excess_return",
            passed=(
                after_cost_excess_return is not None
                and float(after_cost_excess_return) >= thresholds.min_after_cost_excess_return
            ),
            observed=(
                None
                if after_cost_excess_return is None
                else round(float(after_cost_excess_return), 6)
            ),
            threshold=thresholds.min_after_cost_excess_return,
            comparator=">=",
            message="After-cost excess return versus benchmark should be non-negative before live trading.",
        )
    )

    sharpe = float(performance.get("sharpe", 0.0) or 0.0)
    checks.append(
        LiveReadinessCheck(
            name="sharpe",
            passed=sharpe >= thresholds.min_sharpe,
            observed=round(sharpe, 6),
            threshold=thresholds.min_sharpe,
            comparator=">=",
            message="Risk-adjusted performance should clear the minimum Sharpe threshold.",
        )
    )

    max_drawdown = abs(float(performance.get("max_drawdown", 0.0) or 0.0))
    checks.append(
        LiveReadinessCheck(
            name="max_drawdown",
            passed=max_drawdown <= thresholds.max_drawdown,
            observed=round(max_drawdown, 6),
            threshold=thresholds.max_drawdown,
            comparator="<=",
            message="Observed drawdown should stay within the configured live limit.",
        )
    )

    primary_count = int(batch_summary.get("total_primary_signal_count", 0) or 0)
    fallback_count = int(batch_summary.get("total_fallback_signal_count", 0) or 0)
    total_signals = primary_count + fallback_count
    fallback_ratio = 0.0 if total_signals == 0 else fallback_count / total_signals
    checks.append(
        LiveReadinessCheck(
            name="fallback_ratio",
            passed=fallback_ratio <= thresholds.max_fallback_ratio,
            observed=round(fallback_ratio, 6),
            threshold=thresholds.max_fallback_ratio,
            comparator="<=",
            message="Fallback dependency should remain low before live trading.",
        )
    )

    turnover_summary = batch_summary.get("turnover_summary") or {}
    avg_daily_turnover_ratio = turnover_summary.get("avg_daily_turnover_ratio")
    checks.append(
        LiveReadinessCheck(
            name="avg_daily_turnover_ratio",
            passed=(
                avg_daily_turnover_ratio is not None
                and float(avg_daily_turnover_ratio) <= thresholds.max_avg_daily_turnover_ratio
            ),
            observed=(
                None
                if avg_daily_turnover_ratio is None
                else round(float(avg_daily_turnover_ratio), 6)
            ),
            threshold=thresholds.max_avg_daily_turnover_ratio,
            comparator="<=",
            message="Average daily turnover should remain within the configured live limit.",
        )
    )

    cost_stress_summary = batch_summary.get("cost_stress_summary") or {}
    stressed_performance = cost_stress_summary.get("performance") or {}
    stressed_after_cost_excess_return = stressed_performance.get("excess_total_return")
    checks.append(
        LiveReadinessCheck(
            name="stressed_after_cost_excess_return",
            passed=(
                stressed_after_cost_excess_return is not None
                and float(stressed_after_cost_excess_return) >= thresholds.min_stressed_after_cost_excess_return
            ),
            observed=(
                None
                if stressed_after_cost_excess_return is None
                else round(float(stressed_after_cost_excess_return), 6)
            ),
            threshold=thresholds.min_stressed_after_cost_excess_return,
            comparator=">=",
            message="Strategy should remain non-negative versus benchmark under additional execution-cost stress.",
        )
    )

    if drift_summary is None:
        checks.append(
            LiveReadinessCheck(
                name="shadow_drift",
                passed=False,
                observed=None,
                threshold=thresholds.max_mean_adverse_drift_bps,
                comparator="<=",
                message="Shadow drift summary is missing.",
            )
        )
    elif drift_summary.count == 0:
        checks.append(
            LiveReadinessCheck(
                name="shadow_drift",
                passed=True,
                observed=0.0,
                threshold=thresholds.max_mean_adverse_drift_bps,
                comparator="<=",
                message="No shadow proposals were produced in the measured window, so no adverse drift was observed.",
            )
        )
    else:
        checks.append(
            LiveReadinessCheck(
                name="shadow_drift",
                passed=drift_summary.mean_adverse_drift_bps <= thresholds.max_mean_adverse_drift_bps,
                observed=round(drift_summary.mean_adverse_drift_bps, 6),
                threshold=thresholds.max_mean_adverse_drift_bps,
                comparator="<=",
                message="Average adverse drift should stay within tolerance.",
            )
        )

    return LiveReadinessReport(
        passed=all(check.passed for check in checks),
        checks=checks,
    )
