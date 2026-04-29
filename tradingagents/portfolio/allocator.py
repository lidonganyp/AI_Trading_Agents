from __future__ import annotations

from dataclasses import dataclass, field

from tradingagents.portfolio.models import AccountState
from tradingagents.signals import EntryTiming, OrderIntent, OrderSide, PortfolioTarget, Signal, SignalRating


@dataclass(frozen=True)
class AllocationMarketSnapshot:
    avg_dollar_volume_by_ticker: dict[str, float] = field(default_factory=dict)
    volatility_by_ticker: dict[str, float] = field(default_factory=dict)
    correlation_matrix: dict[str, dict[str, float]] = field(default_factory=dict)
    beta_by_ticker: dict[str, float] = field(default_factory=dict)
    sector_map_by_ticker: dict[str, str] = field(default_factory=dict)
    benchmark_ticker: str = "SPY"


@dataclass(frozen=True)
class _CandidateEntry:
    signal: Signal
    bounded_weight: float
    base_score: float
    current_weight: float
    target_sign: int = 1


@dataclass(frozen=True)
class AllocationConfig:
    max_positions: int = 10
    max_position_weight: float = 0.15
    total_long_exposure: float = 1.0
    min_confidence: float = 0.55
    min_rebalance_weight_delta: float = 0.01
    probe_min_rebalance_weight_delta: float = 0.01
    flat_context_probe_target_weight_floor: float = 0.02
    strong_flat_context_probe_target_weight_floor: float = 0.02
    enable_selective_hold_upgrade: bool = False
    selective_hold_upgrade_target_weight: float = 0.03
    enable_selective_source_long_promotion: bool = False
    selective_source_long_promotion_target_weight: float = 0.03
    enable_native_long_quality_veto: bool = False
    native_long_quality_veto_prediction_expected_return_max: float = 0.02
    native_long_quality_veto_long_expected_return_max: float = 0.01
    native_long_quality_veto_long_h10_expected_return_max: float = 0.01
    native_long_quality_veto_short_h10_expected_return_max: float = 0.01
    native_long_quality_veto_prediction_probability_max: float = 0.2
    native_long_quality_veto_flat_long_probability_max: float = 0.3
    native_long_quality_veto_flat_probability_edge_max: float = 0.03
    native_long_quality_veto_flat_expected_return_edge_max: float = 0.03
    native_long_quality_veto_flat_short_h10_edge_max: float = 0.045
    enable_native_long_quality_tier_veto: bool = False
    enable_bear_buyish_density_quota: bool = False
    bear_buyish_daily_quota: int = 5
    bear_buyish_selected_external_quota: int = 1
    bear_buyish_flat_probe_quota: int = 1
    bear_buyish_native_quota: int = 3
    min_expected_edge: float = 0.0005
    base_transaction_cost_bps: float = 12.0
    fallback_additional_cost_bps: float = 5.0
    min_avg_dollar_volume: float = 5_000_000.0
    volatility_target: float = 0.03
    correlation_threshold: float = 0.60
    correlation_penalty_strength: float = 0.55
    min_correlation_multiplier: float = 0.35
    enable_inverse_etf_hedge: bool = False
    inverse_hedge_ticker: str = "SH"
    max_inverse_hedge_weight: float = 0.12
    inverse_hedge_trigger_score: float = 0.35
    inverse_hedge_trigger_ratio: float = 0.20
    enable_hold_pilot_positions: bool = False
    hold_pilot_target_weight: float = 0.04
    hold_pilot_probability_threshold: float = 0.15
    hold_pilot_expected_return_threshold: float = 0.005
    hold_pilot_confidence_relaxation: float = 0.12
    enable_buyish_confidence_relief: bool = True
    buyish_confidence_relief_weight_cap: float = 0.04
    buyish_confidence_relief_threshold: float = 0.12
    buyish_confidence_relief_probability_threshold: float = 0.25
    buyish_confidence_relief_expected_return_threshold: float = 0.005
    buyish_confidence_relief_min_net_edge: float = 0.002
    enable_single_name_short_probe: bool = False
    total_short_exposure: float = 0.06
    max_short_positions: int = 2
    max_short_probe_weight: float = 0.03
    short_probe_probability_threshold: float = 0.65
    short_probe_expected_return_threshold: float = 0.015
    short_probe_confidence_floor: float = 0.55
    short_probe_min_net_edge: float = 0.003
    rating_base_weights: dict[SignalRating, float] = field(
        default_factory=lambda: {
            SignalRating.BUY: 1.0,
            SignalRating.OVERWEIGHT: 0.7,
            SignalRating.HOLD: 0.0,
            SignalRating.UNDERWEIGHT: 0.0,
            SignalRating.SELL: 0.0,
        }
    )


class DeterministicAllocator:
    """Map structured signals to portfolio targets and rebalance intents."""

    def __init__(self, config: AllocationConfig | None = None) -> None:
        self.config = config or AllocationConfig()

    def generate_targets(
        self,
        signals: list[Signal],
        *,
        current_weights: dict[str, float] | None = None,
        market_snapshot: AllocationMarketSnapshot | None = None,
    ) -> list[PortfolioTarget]:
        current_weights = {
            ticker.strip().upper(): weight
            for ticker, weight in (current_weights or {}).items()
        }

        market_snapshot = market_snapshot or AllocationMarketSnapshot()
        scored_entries: list[_CandidateEntry] = []
        exit_targets: list[PortfolioTarget] = []

        for signal in signals:
            current_weight = current_weights.get(signal.ticker, 0.0)

            if signal.rating in {SignalRating.SELL, SignalRating.UNDERWEIGHT}:
                short_probe_entry = self._short_probe_candidate(
                    signal,
                    current_weight=current_weight,
                    market_snapshot=market_snapshot,
                )
                if short_probe_entry is not None:
                    scored_entries.append(short_probe_entry)
                    continue

            if signal.rating == SignalRating.SELL:
                exit_targets.append(
                    PortfolioTarget(
                        ticker=signal.ticker,
                        target_weight=0.0,
                        signal=signal,
                        max_position_weight=self.config.max_position_weight,
                    )
                )
                continue

            if signal.rating == SignalRating.UNDERWEIGHT:
                reduced_weight = min(
                    current_weight,
                    signal.target_weight_hint
                    if signal.target_weight_hint is not None
                    else self.config.max_position_weight * 0.5,
                )
                exit_targets.append(
                    PortfolioTarget(
                        ticker=signal.ticker,
                        target_weight=reduced_weight,
                        signal=signal,
                        max_position_weight=self.config.max_position_weight,
                    )
                )
                continue

            if signal.rating == SignalRating.HOLD:
                hold_upgrade_entry = self._selective_hold_upgrade_candidate(
                    signal,
                    current_weight=current_weight,
                    market_snapshot=market_snapshot,
                )
                if hold_upgrade_entry is not None:
                    scored_entries.append(hold_upgrade_entry)
                    continue
                hold_entry = self._hold_entry_candidate(
                    signal,
                    current_weight=current_weight,
                    market_snapshot=market_snapshot,
                )
                if hold_entry is not None:
                    scored_entries.append(hold_entry)
                    continue
                hold_target_weight = self._hold_target_weight(
                    signal,
                    current_weight=current_weight,
                )
                exit_targets.append(
                    PortfolioTarget(
                        ticker=signal.ticker,
                        target_weight=hold_target_weight,
                        signal=signal,
                        max_position_weight=self.config.max_position_weight,
                    )
                )
                continue

            base_weight = (
                signal.target_weight_hint
                if signal.target_weight_hint is not None
                else self.config.max_position_weight
            )
            signal = self._signal_with_flat_context_probe_weight_floor(signal)
            base_weight = (
                signal.target_weight_hint
                if signal.target_weight_hint is not None
                else base_weight
            )
            bounded_weight = min(base_weight, self.config.max_position_weight)
            if signal.confidence < self.config.min_confidence:
                relief_entry = self._buyish_confidence_relief_candidate(
                    signal,
                    bounded_weight=bounded_weight,
                    current_weight=current_weight,
                    market_snapshot=market_snapshot,
                )
                if relief_entry is not None:
                    scored_entries.append(relief_entry)
                continue
            signal_with_hint = self._signal_with_action_hint(signal, "full")
            score = self._signal_score(
                signal_with_hint,
                bounded_weight=bounded_weight,
                current_weight=current_weight,
                market_snapshot=market_snapshot,
            )
            if score <= 0:
                continue
            scored_entries.append(
                _CandidateEntry(
                    signal=signal_with_hint,
                    bounded_weight=bounded_weight,
                    base_score=score,
                    current_weight=current_weight,
                )
            )

        hedge_entry, hedge_exit_target = self._maybe_build_inverse_hedge_candidate(
            signals=signals,
            current_weights=current_weights,
            market_snapshot=market_snapshot,
        )
        if hedge_exit_target is not None:
            exit_targets.append(hedge_exit_target)
        if hedge_entry is not None:
            scored_entries.append(hedge_entry)

        entry_targets: list[PortfolioTarget] = []
        if scored_entries:
            long_entries = [item for item in scored_entries if item.target_sign > 0]
            short_entries = [item for item in scored_entries if item.target_sign < 0]

            selected_long_entries = self._select_diversified_entries(
                long_entries,
                market_snapshot=market_snapshot,
                max_positions=self.config.max_positions,
            )
            selected_short_entries = self._select_diversified_entries(
                short_entries,
                market_snapshot=market_snapshot,
                max_positions=self.config.max_short_positions,
            )

            for selected_entries, exposure_budget, target_sign in (
                (selected_long_entries, self.config.total_long_exposure, 1),
                (selected_short_entries, self.config.total_short_exposure, -1),
            ):
                raw_scores = [max(item.base_score, 0.0) for item in selected_entries]
                total_score = sum(raw_scores)
                if total_score <= 0:
                    continue
                for raw_score, item in zip(raw_scores, selected_entries):
                    signal = item.signal
                    bounded_weight = item.bounded_weight
                    scaled_weight = min(
                        float(exposure_budget) * (raw_score / total_score),
                        bounded_weight,
                        self.config.max_position_weight,
                    )
                    entry_targets.append(
                        PortfolioTarget(
                            ticker=signal.ticker,
                            target_weight=scaled_weight * target_sign,
                            signal=signal,
                            max_position_weight=self.config.max_position_weight,
                        )
                    )

        if entry_targets:
            total_short_weight = sum(
                abs(float(target.target_weight))
                for target in entry_targets
                if float(target.target_weight) < 0.0
            )
            adjusted_entry_targets: list[PortfolioTarget] = []
            for target in entry_targets:
                source = str((target.signal.metadata or {}).get("source", "") or "").strip().lower()
                if source != "inverse_etf_hedge" or total_short_weight <= 0:
                    adjusted_entry_targets.append(target)
                    continue
                reduced_weight = max(float(target.target_weight) - total_short_weight, 0.0)
                if reduced_weight <= 1e-12:
                    continue
                metadata = dict(target.signal.metadata or {})
                metadata["hedge_offset_by_single_name_shorts"] = {
                    "applied": True,
                    "single_name_short_weight": round(float(total_short_weight), 6),
                    "original_target_weight": round(float(target.target_weight), 6),
                    "reduced_target_weight": round(float(reduced_weight), 6),
                }
                adjusted_entry_targets.append(
                    PortfolioTarget(
                        ticker=target.ticker,
                        target_weight=reduced_weight,
                        signal=Signal(
                            ticker=target.signal.ticker,
                            rating=target.signal.rating,
                            confidence=target.signal.confidence,
                            entry_timing=target.signal.entry_timing,
                            target_weight_hint=target.signal.target_weight_hint,
                            holding_horizon_days=target.signal.holding_horizon_days,
                            stop_loss_pct=target.signal.stop_loss_pct,
                            take_profit_pct=target.signal.take_profit_pct,
                            thesis=target.signal.thesis,
                            metadata=metadata,
                        ),
                        max_position_weight=target.max_position_weight,
                    )
                )
            entry_targets = adjusted_entry_targets

        target_map = {target.ticker: target for target in exit_targets}
        for target in entry_targets:
            target_map[target.ticker] = target

        if self.config.enable_inverse_etf_hedge:
            hedge_ticker = self.config.inverse_hedge_ticker.strip().upper()
            if hedge_ticker in current_weights and hedge_ticker not in target_map:
                target_map[hedge_ticker] = PortfolioTarget(
                    ticker=hedge_ticker,
                    target_weight=current_weights.get(hedge_ticker, 0.0),
                    signal=Signal(
                        ticker=hedge_ticker,
                        rating=SignalRating.HOLD,
                        confidence=0.5,
                        entry_timing=EntryTiming.NO_ACTION,
                        thesis="Hold existing inverse ETF hedge until target refresh.",
                        metadata={"source": "inverse_etf_hedge"},
                    ),
                    max_position_weight=self.config.max_position_weight,
                )

        return list(target_map.values())

    def generate_rebalance_intents(
        self,
        account: AccountState,
        targets: list[PortfolioTarget],
        prices: dict[str, float],
    ) -> list[OrderIntent]:
        nav = account.nav
        if nav <= 0:
            return []

        current_weights = {}
        for ticker, position in account.positions.items():
            if position.last_price is not None and position.last_price > 0:
                current_weights[ticker] = position.market_value / nav
            elif ticker in prices and prices[ticker] > 0:
                current_weights[ticker] = (position.quantity * prices[ticker]) / nav
            else:
                current_weights[ticker] = 0.0

        intents: list[OrderIntent] = []
        for target in targets:
            price = prices.get(target.ticker)
            if price is None or price <= 0:
                continue

            current_weight = current_weights.get(target.ticker, 0.0)
            delta_weight = target.target_weight - current_weight
            rebalance_threshold = float(self.config.min_rebalance_weight_delta)
            position_action_hint = str(
                ((target.signal.metadata or {}).get("position_action_hint") or "")
            ).strip().lower()
            if position_action_hint == "probe":
                rebalance_threshold = min(
                    rebalance_threshold,
                    float(self.config.probe_min_rebalance_weight_delta),
                )
            if abs(delta_weight) < rebalance_threshold:
                continue

            quantity_hint = abs(delta_weight) * nav / price
            side = OrderSide.BUY if delta_weight > 0 else OrderSide.SELL
            intents.append(
                OrderIntent(
                    ticker=target.ticker,
                    side=side,
                    target_weight=target.target_weight,
                    entry_timing=target.signal.entry_timing,
                    signal=target.signal,
                    quantity_hint=quantity_hint,
                )
            )

        return intents

    @staticmethod
    def _signal_with_action_hint(signal: Signal, hint: str) -> Signal:
        metadata = dict(signal.metadata or {})
        metadata["position_action_hint"] = str(hint)
        return Signal(
            ticker=signal.ticker,
            rating=signal.rating,
            confidence=signal.confidence,
            entry_timing=signal.entry_timing,
            target_weight_hint=signal.target_weight_hint,
            holding_horizon_days=signal.holding_horizon_days,
            stop_loss_pct=signal.stop_loss_pct,
            take_profit_pct=signal.take_profit_pct,
            thesis=signal.thesis,
            metadata=metadata,
        )

    def _signal_with_flat_context_probe_weight_floor(self, signal: Signal) -> Signal:
        metadata = dict(signal.metadata or {})
        probe_meta = dict(metadata.get("flat_context_probe", {}) or {})
        if signal.rating not in {SignalRating.BUY, SignalRating.OVERWEIGHT}:
            return signal
        if not bool(probe_meta.get("used")):
            return signal

        quality_tier = str(probe_meta.get("quality_tier", "") or "").strip().lower()
        floor = float(self.config.flat_context_probe_target_weight_floor)
        if quality_tier == "strong":
            floor = max(floor, float(self.config.strong_flat_context_probe_target_weight_floor))

        adjusted_weight_hint = min(
            max(
                float(signal.target_weight_hint or 0.0),
                floor,
            ),
            self.config.max_position_weight,
        )
        if signal.target_weight_hint is not None and adjusted_weight_hint <= float(signal.target_weight_hint) + 1e-12:
            return signal

        metadata["allocator_flat_context_probe_weight_floor"] = {
            "applied": True,
            "floor": round(floor, 6),
            "quality_tier": quality_tier or "standard",
            "original_target_weight_hint": signal.target_weight_hint,
            "adjusted_target_weight_hint": round(adjusted_weight_hint, 6),
        }
        return Signal(
            ticker=signal.ticker,
            rating=signal.rating,
            confidence=signal.confidence,
            entry_timing=signal.entry_timing,
            target_weight_hint=adjusted_weight_hint,
            holding_horizon_days=signal.holding_horizon_days,
            stop_loss_pct=signal.stop_loss_pct,
            take_profit_pct=signal.take_profit_pct,
            thesis=signal.thesis,
            metadata=metadata,
        )

    def _short_probe_candidate(
        self,
        signal: Signal,
        *,
        current_weight: float,
        market_snapshot: AllocationMarketSnapshot,
    ) -> _CandidateEntry | None:
        if not self.config.enable_single_name_short_probe:
            return None
        if current_weight > 0:
            return None
        if signal.rating not in {SignalRating.SELL, SignalRating.UNDERWEIGHT}:
            return None
        if self._is_inverse_hedge_ticker(signal.ticker):
            return None

        learning_context = dict((signal.metadata or {}).get("learning_context", {}) or {})
        preferred_direction = str(learning_context.get("preferred_direction", "") or "").strip().lower()
        if preferred_direction != "short":
            return None

        short_case = dict(learning_context.get("short_case", {}) or {})
        directional_probability = short_case.get("directional_success_probability")
        expected_return = short_case.get("expected_return")
        if directional_probability is None or expected_return is None:
            edge_inputs = self._extract_edge_inputs(signal)
            directional_probability = (
                edge_inputs["directional_probability"]
                if directional_probability is None
                else directional_probability
            )
            expected_return = (
                edge_inputs["expected_return"]
                if expected_return is None
                else expected_return
            )
        directional_probability = float(directional_probability or 0.0)
        if expected_return is None:
            return None
        expected_return = float(expected_return)
        if directional_probability < self.config.short_probe_probability_threshold:
            return None
        if expected_return < self.config.short_probe_expected_return_threshold:
            return None
        if float(signal.confidence) < self.config.short_probe_confidence_floor:
            return None

        bounded_weight = min(
            self.config.max_short_probe_weight,
            self.config.max_position_weight,
        )
        turnover_ratio = abs(float(-bounded_weight) - float(current_weight)) / max(
            float(max(abs(current_weight), bounded_weight, 0.01)),
            0.01,
        )
        cost_bps = self._estimated_cost_bps(signal, market_snapshot)
        incremental_cost = (cost_bps / 10000.0) * (0.35 + turnover_ratio)
        net_edge = expected_return - incremental_cost
        if net_edge < self.config.short_probe_min_net_edge:
            return None

        metadata = dict(signal.metadata or {})
        metadata["short_probe"] = {
            "applied": True,
            "directional_probability": round(directional_probability, 6),
            "expected_return": round(expected_return, 6),
            "net_edge": round(net_edge, 6),
            "target_weight_cap": round(float(bounded_weight), 6),
        }
        metadata["position_action_hint"] = "probe"
        short_signal = Signal(
            ticker=signal.ticker,
            rating=signal.rating,
            confidence=float(signal.confidence),
            entry_timing=EntryTiming.NEXT_OPEN,
            target_weight_hint=None,
            holding_horizon_days=signal.holding_horizon_days or 5,
            stop_loss_pct=signal.stop_loss_pct,
            take_profit_pct=signal.take_profit_pct,
            thesis=signal.thesis,
            metadata=metadata,
        )
        score = max(
            net_edge
            * (0.55 + float(signal.confidence))
            * (0.55 + directional_probability),
            0.0,
        )
        if score <= 0:
            return None
        return _CandidateEntry(
            signal=short_signal,
            bounded_weight=bounded_weight,
            base_score=score,
            current_weight=current_weight,
            target_sign=-1,
        )

    def _buyish_confidence_relief_candidate(
        self,
        signal: Signal,
        *,
        bounded_weight: float,
        current_weight: float,
        market_snapshot: AllocationMarketSnapshot,
    ) -> _CandidateEntry | None:
        if not self.config.enable_buyish_confidence_relief:
            return None
        if signal.rating not in {SignalRating.BUY, SignalRating.OVERWEIGHT}:
            return None
        if self._is_inverse_hedge_ticker(signal.ticker):
            return None

        confidence_gap = float(self.config.min_confidence) - float(signal.confidence)
        if confidence_gap <= 0 or confidence_gap > self.config.buyish_confidence_relief_threshold:
            return None

        learning_context = dict((signal.metadata or {}).get("learning_context", {}) or {})
        preferred_direction = str(learning_context.get("preferred_direction", "") or "").strip().lower()
        if preferred_direction == "short":
            return None

        edge_inputs = self._extract_edge_inputs(signal)
        directional_probability = float(edge_inputs["directional_probability"] or 0.0)
        expected_return = edge_inputs["expected_return"]
        if expected_return is None:
            return None
        expected_return = float(expected_return)
        if directional_probability < self.config.buyish_confidence_relief_probability_threshold:
            return None
        if expected_return < self.config.buyish_confidence_relief_expected_return_threshold:
            return None

        capped_weight = min(
            bounded_weight,
            self.config.buyish_confidence_relief_weight_cap,
            self.config.max_position_weight,
        )
        turnover_ratio = abs(float(capped_weight) - float(current_weight)) / max(
            float(max(capped_weight, current_weight, 0.01)),
            0.01,
        )
        cost_bps = self._estimated_cost_bps(signal, market_snapshot)
        incremental_cost = (cost_bps / 10000.0) * (0.35 + turnover_ratio)
        net_edge = expected_return - incremental_cost
        if net_edge < self.config.buyish_confidence_relief_min_net_edge:
            return None

        score = self._signal_score(
            signal,
            bounded_weight=capped_weight,
            current_weight=current_weight,
            market_snapshot=market_snapshot,
        )
        if score <= 0:
            return None

        metadata = dict(signal.metadata or {})
        metadata["allocator_confidence_relief"] = {
            "applied": True,
            "confidence_gap": round(confidence_gap, 6),
            "directional_probability": round(directional_probability, 6),
            "expected_return": round(expected_return, 6),
            "net_edge": round(net_edge, 6),
            "relief_weight_cap": round(float(capped_weight), 6),
        }
        metadata["position_action_hint"] = "probe"
        relief_signal = Signal(
            ticker=signal.ticker,
            rating=signal.rating,
            confidence=float(signal.confidence),
            entry_timing=signal.entry_timing,
            target_weight_hint=min(
                capped_weight,
                float(signal.target_weight_hint or capped_weight),
            ),
            holding_horizon_days=signal.holding_horizon_days,
            stop_loss_pct=signal.stop_loss_pct,
            take_profit_pct=signal.take_profit_pct,
            thesis=signal.thesis,
            metadata=metadata,
        )
        return _CandidateEntry(
            signal=relief_signal,
            bounded_weight=capped_weight,
            base_score=score,
            current_weight=current_weight,
        )

    def _hold_entry_candidate(
        self,
        signal: Signal,
        *,
        current_weight: float,
        market_snapshot: AllocationMarketSnapshot,
    ) -> _CandidateEntry | None:
        if not self.config.enable_hold_pilot_positions or current_weight > 0:
            return None
        if self._is_inverse_hedge_ticker(signal.ticker):
            return None

        learning_context = dict((signal.metadata or {}).get("learning_context", {}) or {})
        preferred_direction = str(learning_context.get("preferred_direction", "") or "").strip().lower()
        if preferred_direction == "short":
            return None

        long_case = dict(learning_context.get("long_case", {}) or {})
        directional_probability = long_case.get("directional_success_probability")
        expected_return = long_case.get("expected_return")
        if directional_probability is None or expected_return is None:
            edge_inputs = self._extract_edge_inputs(signal)
            directional_probability = (
                edge_inputs["directional_probability"]
                if directional_probability is None
                else directional_probability
            )
            expected_return = (
                edge_inputs["expected_return"]
                if expected_return is None
                else expected_return
            )
        directional_probability = float(directional_probability or 0.0)
        if expected_return is None:
            return None
        expected_return = float(expected_return)
        if directional_probability < self.config.hold_pilot_probability_threshold:
            return None
        if expected_return < self.config.hold_pilot_expected_return_threshold:
            return None

        relaxed_min_confidence = max(
            self.config.min_confidence - self.config.hold_pilot_confidence_relaxation,
            0.42,
        )
        if float(signal.confidence) < relaxed_min_confidence:
            return None

        bounded_weight = min(
            max(
                float(signal.target_weight_hint or 0.0),
                self.config.hold_pilot_target_weight,
            ),
            self.config.max_position_weight * 0.5,
            self.config.max_position_weight,
        )
        turnover_ratio = 1.0
        cost_bps = self._estimated_cost_bps(signal, market_snapshot)
        incremental_cost = (cost_bps / 10000.0) * (0.35 + turnover_ratio)
        net_edge = expected_return - incremental_cost
        if net_edge < self.config.min_expected_edge:
            return None

        liquidity_multiplier = self._liquidity_multiplier(signal.ticker, market_snapshot)
        volatility_multiplier = self._volatility_multiplier(signal.ticker, market_snapshot)
        confidence_multiplier = 0.45 + float(signal.confidence)
        directional_multiplier = 0.35 + directional_probability
        score = max(
            net_edge
            * confidence_multiplier
            * directional_multiplier
            * liquidity_multiplier
            * volatility_multiplier
            * 0.65,
            0.0,
        )
        if score <= 0:
            return None

        metadata = dict(signal.metadata or {})
        metadata["allocator_hold_pilot"] = {
            "applied": True,
            "directional_probability": round(directional_probability, 6),
            "expected_return": round(expected_return, 6),
            "net_edge": round(net_edge, 6),
            "relaxed_min_confidence": round(relaxed_min_confidence, 6),
        }
        metadata["position_action_hint"] = "probe"
        thesis = str(signal.thesis or "").strip()
        if "pilot" not in thesis.lower():
            thesis = (
                f"{thesis} Allocator opened a pilot long from a positive-edge hold setup."
                if thesis
                else "Allocator opened a pilot long from a positive-edge hold setup."
            )[:240]
        pilot_signal = Signal(
            ticker=signal.ticker,
            rating=SignalRating.OVERWEIGHT,
            confidence=float(signal.confidence),
            entry_timing=EntryTiming.NEXT_OPEN,
            target_weight_hint=bounded_weight,
            holding_horizon_days=signal.holding_horizon_days or 5,
            stop_loss_pct=signal.stop_loss_pct,
            take_profit_pct=signal.take_profit_pct,
            thesis=thesis,
            metadata=metadata,
        )
        return _CandidateEntry(
            signal=pilot_signal,
            bounded_weight=bounded_weight,
            base_score=score,
            current_weight=current_weight,
        )

    def _selective_hold_upgrade_candidate(
        self,
        signal: Signal,
        *,
        current_weight: float,
        market_snapshot: AllocationMarketSnapshot,
    ) -> _CandidateEntry | None:
        if not self.config.enable_selective_hold_upgrade or current_weight > 0:
            return None
        if self._is_inverse_hedge_ticker(signal.ticker):
            return None

        metadata = dict(signal.metadata or {})
        source = str(metadata.get("source", "") or "").strip().lower()
        if source != "portfolio_manager":
            return None

        learning_context = dict(metadata.get("learning_context", {}) or {})
        if str(learning_context.get("preferred_direction", "") or "").strip().lower() != "flat":
            return None

        canonicalization = dict(metadata.get("canonicalization", {}) or {})
        raw_confidence = float(canonicalization.get("raw_confidence", signal.confidence) or signal.confidence)
        if raw_confidence < 0.68:
            return None

        learning_prediction = dict(metadata.get("learning_prediction", {}) or {})
        if float(learning_prediction.get("expected_return", 0.0) or 0.0) < 0.0:
            return None

        long_case = dict(learning_context.get("long_case", {}) or {})
        short_case = dict(learning_context.get("short_case", {}) or {})
        long_expected_return = float(long_case.get("expected_return", 0.0) or 0.0)
        short_probability = float(short_case.get("directional_success_probability", 0.0) or 0.0)
        if long_expected_return < 0.0 or short_probability > 0.45:
            return None

        long_horizon_predictions = dict(long_case.get("horizon_predictions", {}) or {})
        max_long_horizon_return = max(
            [long_expected_return, *[float((payload or {}).get("expected_return", 0.0) or 0.0) for payload in long_horizon_predictions.values()]],
            default=long_expected_return,
        )
        if max_long_horizon_return < 0.03:
            return None

        base_weight = min(
            max(
                float(signal.target_weight_hint or 0.0),
                float(self.config.selective_hold_upgrade_target_weight),
            ),
            self.config.max_position_weight,
        )
        signal_for_score = Signal(
            ticker=signal.ticker,
            rating=SignalRating.OVERWEIGHT,
            confidence=max(float(signal.confidence), 0.6),
            entry_timing=EntryTiming.NEXT_OPEN,
            target_weight_hint=base_weight,
            holding_horizon_days=signal.holding_horizon_days or 5,
            stop_loss_pct=signal.stop_loss_pct,
            take_profit_pct=signal.take_profit_pct,
            thesis=signal.thesis,
            metadata={
                **metadata,
                "allocator_selective_hold_upgrade": {
                    "applied": True,
                    "raw_confidence": round(raw_confidence, 6),
                    "prediction_expected_return": round(float(learning_prediction.get("expected_return", 0.0) or 0.0), 6),
                    "long_expected_return": round(long_expected_return, 6),
                    "max_long_horizon_return": round(max_long_horizon_return, 6),
                    "short_directional_probability": round(short_probability, 6),
                    "target_weight": round(base_weight, 6),
                },
                "position_action_hint": "full",
            },
        )
        score = self._signal_score(
            signal_for_score,
            bounded_weight=base_weight,
            current_weight=current_weight,
            market_snapshot=market_snapshot,
        )
        if score <= 0:
            return None
        return _CandidateEntry(
            signal=signal_for_score,
            bounded_weight=base_weight,
            base_score=score,
            current_weight=current_weight,
        )

    def _hold_target_weight(
        self,
        signal: Signal,
        *,
        current_weight: float,
    ) -> float:
        if current_weight <= 0:
            return 0.0
        if self._is_inverse_hedge_ticker(signal.ticker):
            return current_weight

        edge_inputs = self._extract_edge_inputs(signal)
        expected_return = edge_inputs["expected_return"]
        directional_probability = float(edge_inputs["directional_probability"] or 0.0)
        adaptive_universe = dict((signal.metadata or {}).get("adaptive_universe", {}) or {})
        still_selected_external = bool(adaptive_universe.get("selected_external"))

        hard_exit_hold = (
            expected_return is not None
            and float(expected_return) <= -0.015
            and directional_probability < 0.28
        )
        if hard_exit_hold:
            return 0.0

        weak_hold = (
            float(signal.confidence) < max(float(self.config.min_confidence) - 0.08, 0.45)
            or directional_probability < 0.35
            or (expected_return is not None and float(expected_return) <= 0.0)
        )
        if weak_hold and not still_selected_external:
            return current_weight * 0.75
        return current_weight

    def _signal_score(
        self,
        signal: Signal,
        *,
        bounded_weight: float,
        current_weight: float,
        market_snapshot: AllocationMarketSnapshot,
    ) -> float:
        rating_weight = float(self.config.rating_base_weights.get(signal.rating, 0.0) or 0.0)
        if rating_weight <= 0:
            return 0.0

        edge_inputs = self._extract_edge_inputs(signal)
        directional_probability = edge_inputs["directional_probability"]
        expected_return = edge_inputs["expected_return"]
        if expected_return is None:
            expected_return = self._proxy_expected_return(signal, rating_weight=rating_weight)
        expected_return = max(float(expected_return), -0.05)

        turnover_ratio = abs(float(bounded_weight) - float(current_weight)) / max(
            float(max(bounded_weight, current_weight, 0.01)),
            0.01,
        )
        cost_bps = self._estimated_cost_bps(signal, market_snapshot)
        incremental_cost = (cost_bps / 10000.0) * (0.35 + turnover_ratio)
        net_edge = expected_return - incremental_cost
        if net_edge < self.config.min_expected_edge:
            return 0.0

        liquidity_multiplier = self._liquidity_multiplier(signal.ticker, market_snapshot)
        volatility_multiplier = self._volatility_multiplier(signal.ticker, market_snapshot)
        confidence_multiplier = 0.65 + float(signal.confidence)
        directional_multiplier = 0.55 + directional_probability

        return max(
            net_edge
            * rating_weight
            * confidence_multiplier
            * directional_multiplier
            * liquidity_multiplier
            * volatility_multiplier,
            0.0,
        )

    def _select_diversified_entries(
        self,
        entries: list[_CandidateEntry],
        *,
        market_snapshot: AllocationMarketSnapshot,
        max_positions: int | None = None,
    ) -> list[_CandidateEntry]:
        remaining = list(entries)
        selected: list[_CandidateEntry] = []
        position_limit = self.config.max_positions if max_positions is None else int(max_positions)
        while remaining and len(selected) < position_limit:
            best_entry: _CandidateEntry | None = None
            best_score = -1.0
            for entry in remaining:
                correlation_multiplier = self._correlation_multiplier(
                    ticker=entry.signal.ticker,
                    selected_tickers=[item.signal.ticker for item in selected],
                    market_snapshot=market_snapshot,
                )
                diversified_score = entry.base_score * correlation_multiplier
                if diversified_score > best_score:
                    best_score = diversified_score
                    best_entry = _CandidateEntry(
                        signal=entry.signal,
                        bounded_weight=entry.bounded_weight,
                        base_score=diversified_score,
                        current_weight=entry.current_weight,
                    )
            if best_entry is None or best_score <= 0:
                break
            selected.append(best_entry)
            remaining = [
                entry
                for entry in remaining
                if entry.signal.ticker != best_entry.signal.ticker
            ]
        return selected

    def _correlation_multiplier(
        self,
        *,
        ticker: str,
        selected_tickers: list[str],
        market_snapshot: AllocationMarketSnapshot,
    ) -> float:
        if not selected_tickers:
            return 1.0

        correlation_row = dict(
            (market_snapshot.correlation_matrix or {}).get(ticker.upper(), {}) or {}
        )
        correlations = [
            abs(float(correlation_row.get(other.upper(), 0.0) or 0.0))
            for other in selected_tickers
            if other.upper() in correlation_row
        ]
        if not correlations:
            return 1.0

        average_correlation = sum(correlations) / len(correlations)
        if average_correlation <= self.config.correlation_threshold:
            return 1.0

        excess = average_correlation - self.config.correlation_threshold
        multiplier = 1.0 - (excess * self.config.correlation_penalty_strength)
        return max(self.config.min_correlation_multiplier, multiplier)

    def _extract_edge_inputs(self, signal: Signal) -> dict[str, float | None]:
        metadata = dict(signal.metadata or {})
        learning_prediction = dict(metadata.get("learning_prediction", {}) or {})
        learning_context = dict(metadata.get("learning_context", {}) or {})
        adaptive_candidate_context = dict(metadata.get("adaptive_candidate_context", {}) or {})
        adaptive_override = dict(metadata.get("adaptive_external_override", {}) or {})

        directional_probability = learning_prediction.get("directional_success_probability")
        expected_return = learning_prediction.get("expected_return")

        if signal.rating in {SignalRating.BUY, SignalRating.OVERWEIGHT}:
            long_case = dict(learning_context.get("long_case", {}) or {})
            if directional_probability is None:
                directional_probability = long_case.get("directional_success_probability")
            if expected_return is None:
                expected_return = long_case.get("expected_return")
            if (
                adaptive_candidate_context.get("used")
                and adaptive_candidate_context.get("selected_external")
            ):
                adaptive_probability = adaptive_candidate_context.get(
                    "long_directional_probability"
                )
                adaptive_expected_return = adaptive_candidate_context.get(
                    "long_expected_return"
                )
                if adaptive_probability is not None:
                    base_probability = (
                        float(directional_probability)
                        if directional_probability is not None
                        else 0.0
                    )
                    directional_probability = max(
                        base_probability, float(adaptive_probability)
                    )
                if adaptive_expected_return is not None:
                    base_expected_return = (
                        float(expected_return)
                        if expected_return is not None
                        else float("-inf")
                    )
                    expected_return = max(
                        base_expected_return, float(adaptive_expected_return)
                    )
            if adaptive_override.get("applied"):
                override_probability = adaptive_override.get("directional_success_probability")
                override_expected_return = adaptive_override.get("expected_return")
                if override_probability is not None:
                    base_probability = (
                        float(directional_probability)
                        if directional_probability is not None
                        else 0.0
                    )
                    directional_probability = max(base_probability, float(override_probability))
                if override_expected_return is not None:
                    base_expected_return = (
                        float(expected_return)
                        if expected_return is not None
                        else float("-inf")
                    )
                    expected_return = max(base_expected_return, float(override_expected_return))

        if signal.rating in {SignalRating.SELL, SignalRating.UNDERWEIGHT}:
            short_case = dict(learning_context.get("short_case", {}) or {})
            if directional_probability is None:
                directional_probability = short_case.get("directional_success_probability")
            if expected_return is None:
                expected_return = short_case.get("expected_return")

        if directional_probability is None:
            directional_probability = float(signal.confidence)

        return {
            "directional_probability": max(0.0, min(float(directional_probability), 1.0)),
            "expected_return": (
                None
                if expected_return is None
                else float(expected_return)
            ),
        }

    def _proxy_expected_return(self, signal: Signal, *, rating_weight: float) -> float:
        base = 0.003 + (float(signal.confidence) * 0.01 * max(rating_weight, 0.5))
        if signal.target_weight_hint is not None:
            base += min(float(signal.target_weight_hint), self.config.max_position_weight) * 0.02
        return min(base, 0.03)

    def _estimated_cost_bps(
        self,
        signal: Signal,
        market_snapshot: AllocationMarketSnapshot,
    ) -> float:
        metadata = dict(signal.metadata or {})
        learning_prediction = dict(metadata.get("learning_prediction", {}) or {})
        source = str(metadata.get("source", "") or "").strip().lower()
        cost_bps = float(
            learning_prediction.get(
                "estimated_round_trip_cost_bps",
                self.config.base_transaction_cost_bps,
            )
            or self.config.base_transaction_cost_bps
        )
        if source == "fallback_rule":
            cost_bps += self.config.fallback_additional_cost_bps
        if source == "inverse_etf_hedge":
            cost_bps = min(cost_bps, 8.0)

        avg_dollar_volume = float(
            (market_snapshot.avg_dollar_volume_by_ticker or {}).get(signal.ticker, 0.0) or 0.0
        )
        if 0 < avg_dollar_volume < self.config.min_avg_dollar_volume:
            liquidity_ratio = self.config.min_avg_dollar_volume / max(avg_dollar_volume, 1.0)
            cost_bps += min(18.0, (liquidity_ratio - 1.0) * 4.0)
        elif avg_dollar_volume <= 0:
            cost_bps += 4.0

        volatility = float(
            (market_snapshot.volatility_by_ticker or {}).get(signal.ticker, 0.0) or 0.0
        )
        if volatility > self.config.volatility_target and self.config.volatility_target > 0:
            vol_ratio = volatility / self.config.volatility_target
            cost_bps += min(12.0, max(vol_ratio - 1.0, 0.0) * 5.0)

        return max(cost_bps, 0.0)

    def _is_inverse_hedge_ticker(self, ticker: str) -> bool:
        hedge_ticker = str(self.config.inverse_hedge_ticker or "").strip().upper()
        ticker_upper = str(ticker or "").strip().upper()
        if hedge_ticker and ticker_upper == hedge_ticker:
            return True
        return ticker_upper in {
            "SH",
            "SDS",
            "SPXU",
            "PSQ",
            "QID",
            "SQQQ",
            "DOG",
            "RWM",
            "TWM",
            "SOXS",
            "FAZ",
        }

    def _liquidity_multiplier(
        self,
        ticker: str,
        market_snapshot: AllocationMarketSnapshot,
    ) -> float:
        avg_dollar_volume = float(
            (market_snapshot.avg_dollar_volume_by_ticker or {}).get(ticker.upper(), 0.0) or 0.0
        )
        if avg_dollar_volume <= 0:
            return 0.8
        if avg_dollar_volume >= self.config.min_avg_dollar_volume:
            return 1.0
        return max(0.45, min(avg_dollar_volume / self.config.min_avg_dollar_volume, 1.0))

    def _volatility_multiplier(
        self,
        ticker: str,
        market_snapshot: AllocationMarketSnapshot,
    ) -> float:
        volatility = float(
            (market_snapshot.volatility_by_ticker or {}).get(ticker.upper(), 0.0) or 0.0
        )
        if volatility <= 0 or self.config.volatility_target <= 0:
            return 1.0
        if volatility <= self.config.volatility_target:
            return min(1.1, 0.95 + (self.config.volatility_target - volatility))
        ratio = self.config.volatility_target / volatility
        return max(0.65, min(ratio, 1.0))

    def _maybe_build_inverse_hedge_candidate(
        self,
        *,
        signals: list[Signal],
        current_weights: dict[str, float],
        market_snapshot: AllocationMarketSnapshot,
    ) -> tuple[_CandidateEntry | None, PortfolioTarget | None]:
        if not self.config.enable_inverse_etf_hedge:
            return None, None

        hedge_ticker = self.config.inverse_hedge_ticker.strip().upper()
        current_hedge_weight = float(current_weights.get(hedge_ticker, 0.0) or 0.0)
        if any(signal.ticker == hedge_ticker for signal in signals):
            return None, None

        bearish_score = 0.0
        bullish_score = 0.0
        bearish_count = 0
        market_regime = ""
        for signal in signals:
            metadata = dict(signal.metadata or {})
            overlay = dict(metadata.get("learning_overlay", {}) or {})
            runtime_context = dict(metadata.get("learning_runtime_context", {}) or {})
            if not market_regime:
                market_regime = str(runtime_context.get("market_regime", "") or "").strip().lower()
            bearish_contribution, bullish_contribution, counted_bearish = self._hedge_breadth_contribution(
                signal,
                overlay=overlay,
            )
            bearish_score += bearish_contribution
            bullish_score += bullish_contribution
            if counted_bearish:
                bearish_count += 1

        regime_bonus = 0.15 if market_regime in {"bear", "high_volatility"} else 0.0
        net_bearish_score = bearish_score - bullish_score + regime_bonus
        total_directional_score = bearish_score + bullish_score
        net_bearish_ratio = (
            0.0 if total_directional_score <= 0 else net_bearish_score / total_directional_score
        )

        if (
            bearish_count >= 2
            and net_bearish_score >= self.config.inverse_hedge_trigger_score
            and net_bearish_ratio >= self.config.inverse_hedge_trigger_ratio
        ):
            hedge_weight = min(
                self.config.max_inverse_hedge_weight,
                max(
                    0.03,
                    self.config.max_inverse_hedge_weight * max(net_bearish_ratio, 0.25),
                ),
            )
            hedge_confidence = min(
                0.92,
                0.56 + max(net_bearish_ratio, 0.0) * 0.28 + min(net_bearish_score, 1.5) * 0.08,
            )
            hedge_signal = Signal(
                ticker=hedge_ticker,
                rating=SignalRating.BUY,
                confidence=round(hedge_confidence, 6),
                entry_timing=EntryTiming.NEXT_OPEN,
                target_weight_hint=round(hedge_weight, 6),
                holding_horizon_days=5,
                thesis="Inverse ETF hedge activated by bearish signal breadth.",
                metadata={
                    "source": "inverse_etf_hedge",
                    "hedge_context": {
                        "bearish_score": round(bearish_score, 6),
                        "bullish_score": round(bullish_score, 6),
                        "net_bearish_score": round(net_bearish_score, 6),
                        "net_bearish_ratio": round(net_bearish_ratio, 6),
                        "market_regime": market_regime or None,
                    },
                },
            )
            score = self._signal_score(
                hedge_signal,
                bounded_weight=hedge_weight,
                current_weight=current_hedge_weight,
                market_snapshot=market_snapshot,
            )
            if score > 0:
                return (
                    _CandidateEntry(
                        signal=hedge_signal,
                        bounded_weight=hedge_weight,
                        base_score=score,
                        current_weight=current_hedge_weight,
                    ),
                    None,
                )

        if current_hedge_weight > 0:
            return (
                None,
                PortfolioTarget(
                    ticker=hedge_ticker,
                    target_weight=0.0,
                    signal=Signal(
                        ticker=hedge_ticker,
                        rating=SignalRating.SELL,
                        confidence=0.8,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        thesis="Inverse ETF hedge deactivated after bearish breadth normalized.",
                        metadata={"source": "inverse_etf_hedge"},
                    ),
                    max_position_weight=self.config.max_position_weight,
                ),
            )

        return None, None

    @staticmethod
    def _hedge_breadth_contribution(
        signal: Signal,
        *,
        overlay: dict[str, object],
    ) -> tuple[float, float, bool]:
        current_rating = signal.rating
        original_rating_value = str(overlay.get("original_rating", "") or "").strip().upper()
        original_confidence = float(overlay.get("original_confidence", signal.confidence) or signal.confidence)
        suppressed = bool(overlay.get("failure_mode_suppressed"))

        if signal.entry_timing != EntryTiming.NO_ACTION:
            if current_rating == SignalRating.SELL:
                return float(signal.confidence), 0.0, True
            if current_rating == SignalRating.UNDERWEIGHT:
                return float(signal.confidence) * 0.7, 0.0, True
            if current_rating == SignalRating.BUY:
                return 0.0, float(signal.confidence), False
            if current_rating == SignalRating.OVERWEIGHT:
                return 0.0, float(signal.confidence) * 0.7, False
            return 0.0, 0.0, False

        if suppressed and original_rating_value == SignalRating.SELL.value:
            return max(float(signal.confidence), original_confidence * 0.55), 0.0, True
        if suppressed and original_rating_value == SignalRating.UNDERWEIGHT.value:
            return max(float(signal.confidence) * 0.7, original_confidence * 0.4), 0.0, True
        return 0.0, 0.0, False
