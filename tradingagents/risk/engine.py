from __future__ import annotations

from dataclasses import dataclass, field

from tradingagents.portfolio import AccountState
from tradingagents.signals import EntryTiming, OrderIntent, OrderSide, PortfolioTarget, Signal, SignalRating


@dataclass(frozen=True)
class RiskConfig:
    max_position_weight: float = 0.15
    max_sector_weight: float = 0.30
    stop_loss_pct: float = 0.08
    max_holding_days: int = 20
    signal_time_decay_days: int = 5
    signal_expiry_confidence: float = 0.48
    volatility_target: float = 0.03
    drawdown_limit: float = 0.15
    max_portfolio_beta: float = 0.55


@dataclass(frozen=True)
class RiskEvaluation:
    adjusted_targets: list[PortfolioTarget]
    forced_exit_intents: list[OrderIntent]
    circuit_breaker_triggered: bool
    projected_portfolio_beta: float | None = None
    beta_cap_triggered: bool = False
    beta_scaling_factor: float | None = None
    net_beta_before_cap: float | None = None
    hedge_summary: dict[str, object] = field(default_factory=dict)


class DeterministicRiskEngine:
    """Apply hard risk constraints to targets and existing positions."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()

    def evaluate(
        self,
        account: AccountState,
        targets: list[PortfolioTarget],
        *,
        prices: dict[str, float],
        sector_map: dict[str, str] | None = None,
        realized_volatility: dict[str, float] | None = None,
        beta_by_ticker: dict[str, float] | None = None,
        nav_history: list[float] | None = None,
    ) -> RiskEvaluation:
        adjusted_targets, beta_runtime = self.apply_target_controls(
            targets,
            sector_map=sector_map or {},
            realized_volatility=realized_volatility or {},
            beta_by_ticker=beta_by_ticker or {},
        )
        forced_exits, circuit_breaker_triggered = self.evaluate_portfolio_exits(
            account,
            prices=prices,
            nav_history=nav_history or [],
            target_signals={target.ticker: target.signal for target in targets},
        )
        return RiskEvaluation(
            adjusted_targets=adjusted_targets,
            forced_exit_intents=forced_exits,
            circuit_breaker_triggered=circuit_breaker_triggered,
            projected_portfolio_beta=beta_runtime["net_beta_after_cap"],
            beta_cap_triggered=beta_runtime["beta_cap_triggered"],
            beta_scaling_factor=beta_runtime["beta_scaling_factor"],
            net_beta_before_cap=beta_runtime["net_beta_before_cap"],
            hedge_summary=self._summarize_hedge_targets(adjusted_targets),
        )

    def apply_target_controls(
        self,
        targets: list[PortfolioTarget],
        *,
        sector_map: dict[str, str],
        realized_volatility: dict[str, float],
        beta_by_ticker: dict[str, float],
    ) -> tuple[list[PortfolioTarget], dict[str, float | bool | None]]:
        capped_targets = [
            PortfolioTarget(
                ticker=target.ticker,
                target_weight=max(
                    min(target.target_weight, self.config.max_position_weight),
                    -self.config.max_position_weight,
                ),
                signal=target.signal,
                max_position_weight=self.config.max_position_weight,
            )
            for target in targets
        ]

        volatility_adjusted = []
        for target in capped_targets:
            volatility = realized_volatility.get(target.ticker)
            scaled_weight = target.target_weight
            if volatility is not None and volatility > self.config.volatility_target and volatility > 0:
                scaled_weight *= self.config.volatility_target / volatility
            volatility_adjusted.append(
                PortfolioTarget(
                    ticker=target.ticker,
                    target_weight=scaled_weight,
                    signal=target.signal,
                    max_position_weight=self.config.max_position_weight,
                )
            )

        sector_adjusted = self._apply_sector_caps(volatility_adjusted, sector_map)
        beta_adjusted, beta_runtime = self._apply_beta_caps(
            sector_adjusted,
            beta_by_ticker=beta_by_ticker,
        )
        return beta_adjusted, beta_runtime

    def evaluate_portfolio_exits(
        self,
        account: AccountState,
        *,
        prices: dict[str, float],
        nav_history: list[float],
        target_signals: dict[str, Signal] | None = None,
    ) -> tuple[list[OrderIntent], bool]:
        exit_map: dict[str, OrderIntent] = {}
        circuit_breaker_triggered = self._drawdown_triggered(nav_history)

        for ticker, position in account.positions.items():
            price = prices.get(ticker) or position.last_price
            if price is None or abs(position.quantity) <= 0:
                continue

            reasons: list[str] = []
            if position.average_cost > 0:
                if (
                    position.quantity > 0
                    and price <= position.average_cost * (1.0 - self.config.stop_loss_pct)
                ):
                    reasons.append("stop_loss")
                elif (
                    position.quantity < 0
                    and price >= position.average_cost * (1.0 + self.config.stop_loss_pct)
                ):
                    reasons.append("stop_loss")
            signal = (target_signals or {}).get(ticker)
            if signal is not None:
                reasons.extend(
                    self._signal_exit_reasons(
                        ticker=ticker,
                        position=position,
                        price=float(price),
                        signal=signal,
                    )
                )
            reasons.extend(
                self._cross_sectional_exit_reasons(
                    position=position,
                    price=float(price),
                    signal=signal,
                )
            )
            reasons.extend(
                self._probe_exit_reasons(
                    position=position,
                    price=float(price),
                    signal=signal,
                )
            )
            if position.holding_days >= self.config.max_holding_days:
                reasons.append("time_stop")
            if circuit_breaker_triggered:
                reasons.append("drawdown_circuit_breaker")

            if reasons:
                exit_map[ticker] = self._build_exit_intent(
                    ticker=ticker,
                    quantity=abs(position.quantity),
                    side=OrderSide.SELL if position.quantity > 0 else OrderSide.BUY,
                    reason=",".join(reasons),
                )

        return list(exit_map.values()), circuit_breaker_triggered

    def _signal_exit_reasons(
        self,
        *,
        ticker: str,
        position,
        price: float,
        signal: Signal,
    ) -> list[str]:
        reasons: list[str] = []
        if position.average_cost <= 0:
            return reasons

        metadata = dict(signal.metadata or {})
        position_metadata = dict(getattr(position, "metadata", {}) or {})
        adaptive_position = bool(position_metadata.get("adaptive_external_entry"))
        if bool(position_metadata.get("is_hedge_position")):
            return reasons
        if not adaptive_position:
            return reasons

        holding_days_limit = min(
            max(1, int(signal.holding_horizon_days or self.config.signal_time_decay_days)),
            int(self.config.signal_time_decay_days),
        )
        weak_signal = (
            signal.rating == SignalRating.HOLD
            and float(signal.confidence) <= float(self.config.signal_expiry_confidence)
        )

        if (
            signal.take_profit_pct is not None
            and price >= position.average_cost * (1.0 + float(signal.take_profit_pct))
            and signal.rating not in {SignalRating.BUY, SignalRating.OVERWEIGHT}
        ):
            reasons.append("take_profit_on_signal_fade")

        if weak_signal and position.holding_days >= holding_days_limit:
            reasons.append("signal_time_decay")
        elif weak_signal and position.holding_days >= 1:
            reasons.append("adaptive_thesis_expired")

        return reasons

    def _cross_sectional_exit_reasons(
        self,
        *,
        position,
        price: float,
        signal: Signal | None,
    ) -> list[str]:
        reasons: list[str] = []
        if position.average_cost <= 0:
            return reasons

        position_metadata = dict(getattr(position, "metadata", {}) or {})
        if not bool(position_metadata.get("cross_sectional_entry")):
            return reasons
        if bool(position_metadata.get("is_hedge_position")):
            return reasons

        hint = str(
            position_metadata.get("cross_sectional_position_action_hint")
            or position_metadata.get("position_action_hint")
            or ""
        ).strip().lower()
        holding_days_limit = int(
            position_metadata.get("cross_sectional_holding_horizon_days")
            or (3 if hint == "probe" else 5)
        )
        stop_loss_pct = float(
            position_metadata.get("cross_sectional_stop_loss_pct")
            or (0.025 if hint == "probe" else 0.03)
        )
        take_profit_pct = float(
            position_metadata.get("cross_sectional_take_profit_pct")
            or (0.06 if hint == "probe" else 0.08)
        )

        if position.quantity > 0 and price <= position.average_cost * (1.0 - stop_loss_pct):
            reasons.append("cross_sectional_stop_loss")
        elif position.quantity < 0 and price >= position.average_cost * (1.0 + stop_loss_pct):
            reasons.append("cross_sectional_stop_loss")

        if position.quantity > 0 and price >= position.average_cost * (1.0 + take_profit_pct):
            reasons.append("cross_sectional_take_profit")
        elif position.quantity < 0 and price <= position.average_cost * (1.0 - take_profit_pct):
            reasons.append("cross_sectional_take_profit")

        if position.holding_days >= max(1, holding_days_limit):
            reasons.append("cross_sectional_time_stop")

        if signal is not None:
            weak_signal = (
                signal.rating == SignalRating.HOLD
                and float(signal.confidence) <= float(self.config.signal_expiry_confidence)
            )
            if weak_signal and position.holding_days >= 1:
                reasons.append("cross_sectional_signal_fade")

        return reasons

    def _probe_exit_reasons(
        self,
        *,
        position,
        price: float,
        signal: Signal | None,
    ) -> list[str]:
        reasons: list[str] = []
        if position.average_cost <= 0:
            return reasons

        position_metadata = dict(getattr(position, "metadata", {}) or {})
        if not bool(position_metadata.get("probe_entry")):
            return reasons
        if bool(position_metadata.get("cross_sectional_entry")):
            return reasons
        if bool(position_metadata.get("is_hedge_position")):
            return reasons

        stop_loss_pct = float(
            position_metadata.get("signal_stop_loss_pct")
            or 0.025
        )
        take_profit_pct = float(
            position_metadata.get("signal_take_profit_pct")
            or 0.06
        )
        holding_days_limit = int(
            position_metadata.get("signal_holding_horizon_days")
            or 5
        )

        if position.quantity > 0 and price <= position.average_cost * (1.0 - stop_loss_pct):
            reasons.append("probe_stop_loss")
        elif position.quantity < 0 and price >= position.average_cost * (1.0 + stop_loss_pct):
            reasons.append("probe_stop_loss")

        if position.quantity > 0 and price >= position.average_cost * (1.0 + take_profit_pct):
            reasons.append("probe_take_profit")
        elif position.quantity < 0 and price <= position.average_cost * (1.0 - take_profit_pct):
            reasons.append("probe_take_profit")

        if position.holding_days >= max(1, holding_days_limit):
            reasons.append("probe_time_stop")

        if signal is not None:
            weak_signal = (
                signal.rating == SignalRating.HOLD
                and float(signal.confidence) <= float(self.config.signal_expiry_confidence)
            )
            if weak_signal and position.holding_days >= 1:
                reasons.append("probe_signal_fade")

        return reasons

    def _apply_sector_caps(
        self,
        targets: list[PortfolioTarget],
        sector_map: dict[str, str],
    ) -> list[PortfolioTarget]:
        grouped: dict[str, list[PortfolioTarget]] = {}
        passthrough: list[PortfolioTarget] = []
        for target in targets:
            sector = sector_map.get(target.ticker)
            if sector is None or not str(sector).strip():
                passthrough.append(target)
                continue
            grouped.setdefault(sector, []).append(target)

        adjusted: list[PortfolioTarget] = list(passthrough)
        for sector, sector_targets in grouped.items():
            sector_total = sum(abs(target.target_weight) for target in sector_targets)
            scale = 1.0
            if sector_total > self.config.max_sector_weight and sector_total > 0:
                scale = self.config.max_sector_weight / sector_total

            for target in sector_targets:
                adjusted.append(
                    PortfolioTarget(
                        ticker=target.ticker,
                        target_weight=target.target_weight * scale,
                        signal=target.signal,
                        max_position_weight=self.config.max_position_weight,
                    )
                )

        return adjusted

    def _apply_beta_caps(
        self,
        targets: list[PortfolioTarget],
        *,
        beta_by_ticker: dict[str, float],
    ) -> tuple[list[PortfolioTarget], dict[str, float | bool | None]]:
        net_beta_before_cap = self._portfolio_beta(targets, beta_by_ticker=beta_by_ticker)
        limit = float(self.config.max_portfolio_beta)
        if limit <= 0:
            return targets, {
                "net_beta_before_cap": net_beta_before_cap,
                "net_beta_after_cap": net_beta_before_cap,
                "beta_cap_triggered": False,
                "beta_scaling_factor": None,
            }

        if abs(net_beta_before_cap) <= limit + 1e-12:
            return targets, {
                "net_beta_before_cap": net_beta_before_cap,
                "net_beta_after_cap": net_beta_before_cap,
                "beta_cap_triggered": False,
                "beta_scaling_factor": 1.0,
            }

        contributions = {
            target.ticker: (
                target.target_weight * self._ticker_beta(target.ticker, target.signal, beta_by_ticker)
            )
            for target in targets
        }

        if net_beta_before_cap > limit:
            positive_beta_total = sum(value for value in contributions.values() if value > 0)
            non_positive_beta_total = sum(value for value in contributions.values() if value <= 0)
            allowed_positive_beta = max(limit - non_positive_beta_total, 0.0)
            scaling_factor = (
                0.0 if positive_beta_total <= 0 else min(allowed_positive_beta / positive_beta_total, 1.0)
            )
            adjusted = [
                self._rescaled_target(
                    target,
                    scaling_factor if contributions.get(target.ticker, 0.0) > 0 else 1.0,
                )
                for target in targets
            ]
        else:
            negative_beta_total = sum(abs(value) for value in contributions.values() if value < 0)
            non_negative_beta_total = sum(value for value in contributions.values() if value >= 0)
            allowed_negative_beta = max(limit + non_negative_beta_total, 0.0)
            scaling_factor = (
                0.0 if negative_beta_total <= 0 else min(allowed_negative_beta / negative_beta_total, 1.0)
            )
            adjusted = [
                self._rescaled_target(
                    target,
                    scaling_factor if contributions.get(target.ticker, 0.0) < 0 else 1.0,
                )
                for target in targets
            ]

        net_beta_after_cap = self._portfolio_beta(adjusted, beta_by_ticker=beta_by_ticker)
        return adjusted, {
            "net_beta_before_cap": net_beta_before_cap,
            "net_beta_after_cap": net_beta_after_cap,
            "beta_cap_triggered": True,
            "beta_scaling_factor": scaling_factor,
        }

    def _portfolio_beta(
        self,
        targets: list[PortfolioTarget],
        *,
        beta_by_ticker: dict[str, float],
    ) -> float:
        return sum(
            target.target_weight * self._ticker_beta(target.ticker, target.signal, beta_by_ticker)
            for target in targets
        )

    def _ticker_beta(
        self,
        ticker: str,
        signal: Signal,
        beta_by_ticker: dict[str, float],
    ) -> float:
        if ticker in beta_by_ticker:
            return float(beta_by_ticker[ticker])
        source = str((signal.metadata or {}).get("source", "") or "").strip().lower()
        if source == "inverse_etf_hedge":
            return -1.0
        return 1.0

    @staticmethod
    def _rescaled_target(target: PortfolioTarget, scale: float) -> PortfolioTarget:
        return PortfolioTarget(
            ticker=target.ticker,
            target_weight=target.target_weight * max(scale, 0.0),
            signal=target.signal,
            max_position_weight=target.max_position_weight,
        )

    @staticmethod
    def _summarize_hedge_targets(targets: list[PortfolioTarget]) -> dict[str, object]:
        hedge_targets = [
            target
            for target in targets
            if str((target.signal.metadata or {}).get("source", "") or "").strip().lower()
            == "inverse_etf_hedge"
        ]
        return {
            "target_count": len(hedge_targets),
            "tickers": [target.ticker for target in hedge_targets],
            "target_weight": round(sum(target.target_weight for target in hedge_targets), 6),
        }

    def _drawdown_triggered(self, nav_history: list[float]) -> bool:
        if not nav_history:
            return False
        peak = nav_history[0]
        worst_drawdown = 0.0
        for nav in nav_history:
            peak = max(peak, nav)
            drawdown = (nav / peak) - 1.0 if peak > 0 else 0.0
            worst_drawdown = min(worst_drawdown, drawdown)
        return worst_drawdown <= (-self.config.drawdown_limit + 1e-12)

    @staticmethod
    def _build_exit_intent(ticker: str, quantity: float, side: OrderSide, reason: str) -> OrderIntent:
        signal = Signal(
            ticker=ticker,
            rating=SignalRating.SELL if side == OrderSide.SELL else SignalRating.BUY,
            confidence=1.0,
            entry_timing=EntryTiming.NEXT_OPEN,
            thesis=reason,
            metadata={"risk_reason": reason},
        )
        return OrderIntent(
            ticker=ticker,
            side=side,
            target_weight=0.0,
            entry_timing=EntryTiming.NEXT_OPEN,
            signal=signal,
            quantity_hint=quantity,
        )
