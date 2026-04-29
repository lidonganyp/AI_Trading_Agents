from __future__ import annotations

from .gateways import GatewayCapabilityRegistry, GatewaySpec


def gateway_name(component: object | None, default: str) -> str:
    if component is None:
        return default
    return type(component).__name__


def build_runtime_contract_payload(
    *,
    mode_spec,
    gateway_registry: GatewayCapabilityRegistry,
    lifecycle,
) -> dict[str, object]:
    return {
        "mode": mode_spec.to_dict(),
        "gateway_registry": gateway_registry.to_dict(),
        "lifecycle": lifecycle.to_dict(),
    }


def build_paper_gateway_registry(
    *,
    use_historical_prices: bool,
    market_data_component: object | None,
    signal_provider: object | None,
    learning_provider: object | None,
) -> GatewayCapabilityRegistry:
    registry = GatewayCapabilityRegistry()
    registry.extend(
        [
            GatewaySpec(
                kind="signal_provider",
                name=gateway_name(signal_provider, "HybridWatchlistSignalProvider"),
                transport="hybrid",
                capabilities=("watchlist_signals", "graph_primary", "fallback_rule"),
            ),
            GatewaySpec(
                kind="market_data",
                name=gateway_name(
                    market_data_component,
                    "HistoricalDataProvider" if use_historical_prices else "LiveMarketDataFeed",
                ),
                transport="historical" if use_historical_prices else "live",
                capabilities=("quotes", "price_snapshots", "benchmark_prices"),
            ),
            GatewaySpec(
                kind="broker",
                name="SimulatedBroker",
                transport="simulated",
                capabilities=("paper_execution", "fills", "fees", "slippage"),
            ),
        ]
    )
    if learning_provider is not None:
        registry.register(
            GatewaySpec(
                kind="research_data",
                name=gateway_name(learning_provider, "HistoricalDataProvider"),
                transport="historical",
                capabilities=("point_in_time_prices", "future_labels", "benchmark_series"),
            )
        )
    return registry


def build_shadow_gateway_registry(
    *,
    market_data_component: object | None,
    signal_provider: object | None,
    learning_provider: object | None,
) -> GatewayCapabilityRegistry:
    registry = GatewayCapabilityRegistry()
    registry.extend(
        [
            GatewaySpec(
                kind="signal_provider",
                name=gateway_name(signal_provider, "HybridWatchlistSignalProvider"),
                transport="hybrid",
                capabilities=("watchlist_signals", "graph_primary", "fallback_rule"),
            ),
            GatewaySpec(
                kind="market_data",
                name=gateway_name(market_data_component, "LiveMarketDataFeed"),
                transport="live",
                capabilities=("quotes", "shadow_pricing"),
            ),
            GatewaySpec(
                kind="execution_monitor",
                name="ShadowLiveService",
                transport="shadow",
                capabilities=("proposal_tracking", "drift_capture", "intent_measurement"),
            ),
        ]
    )
    if learning_provider is not None:
        registry.register(
            GatewaySpec(
                kind="research_data",
                name=gateway_name(learning_provider, "HistoricalDataProvider"),
                transport="historical",
                capabilities=("point_in_time_prices", "future_labels"),
            )
        )
    return registry


def build_live_gateway_registry(
    *,
    broker: object | None,
    market_data_component: object | None,
    signal_provider: object | None,
    learning_provider: object | None,
    approval_queue: object | None,
    execution_adapter: object | None,
) -> GatewayCapabilityRegistry:
    registry = GatewayCapabilityRegistry()
    registry.extend(
        [
            GatewaySpec(
                kind="broker",
                name=gateway_name(broker, "AlpacaReadOnlyBroker"),
                transport="read_only_live",
                capabilities=("account_snapshot", "position_sync"),
            ),
            GatewaySpec(
                kind="market_data",
                name=gateway_name(market_data_component, "AlpacaLiveMarketDataFeed"),
                transport="live",
                capabilities=("quotes", "previous_close"),
            ),
            GatewaySpec(
                kind="signal_provider",
                name=gateway_name(signal_provider, "HybridWatchlistSignalProvider"),
                transport="hybrid",
                capabilities=("watchlist_signals", "graph_primary", "fallback_rule"),
            ),
            GatewaySpec(
                kind="approval",
                name=gateway_name(approval_queue, "ManualApprovalQueue"),
                transport="manual_queue",
                capabilities=("approval_requests", "approval_state"),
            ),
            GatewaySpec(
                kind="order_execution",
                name=gateway_name(execution_adapter, "NoOpLiveOrderExecutionAdapter"),
                transport="approval_gated",
                capabilities=("order_submission", "submission_audit"),
            ),
        ]
    )
    if learning_provider is not None:
        registry.register(
            GatewaySpec(
                kind="research_data",
                name=gateway_name(learning_provider, "HistoricalDataProvider"),
                transport="historical",
                capabilities=("point_in_time_prices", "future_labels"),
            )
        )
    return registry
