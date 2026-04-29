import unittest
from unittest.mock import patch

from tradingagents.platform import (
    GatewayCapabilityRegistry,
    GatewaySpec,
    StrategyLifecycleRecorder,
    build_live_gateway_registry,
    build_runtime_contract_payload,
    get_runtime_mode_spec,
    summarize_gateway_registries,
    summarize_lifecycle_traces,
)
from tradingagents.platform.runtime_env import (
    build_runtime_env_template,
    build_runtime_graph_config_impl,
    build_runtime_toml_template,
    inspect_runtime_readiness_impl,
)


class PlatformRuntimeTests(unittest.TestCase):
    def test_get_runtime_mode_spec_exposes_live_submit_policy(self):
        spec = get_runtime_mode_spec("live_submit")

        self.assertEqual(spec.name, "live_submit")
        self.assertTrue(spec.allow_real_orders)
        self.assertTrue(spec.requires_manual_approval)
        self.assertEqual(spec.order_submission_mode, "approval_gated_live")

    def test_gateway_registry_summary_aggregates_capabilities(self):
        registry_one = GatewayCapabilityRegistry(
            [
                GatewaySpec(
                    kind="market_data",
                    name="AlpacaLiveMarketDataFeed",
                    transport="live",
                    capabilities=("quotes", "previous_close"),
                ),
                GatewaySpec(
                    kind="broker",
                    name="AlpacaReadOnlyBroker",
                    transport="read_only_live",
                    capabilities=("account_snapshot", "position_sync"),
                ),
            ]
        ).to_dict()
        registry_two = GatewayCapabilityRegistry(
            [
                GatewaySpec(
                    kind="market_data",
                    name="HistoricalDataProvider",
                    transport="historical",
                    capabilities=("quotes", "benchmark_prices"),
                ),
            ]
        ).to_dict()

        summary = summarize_gateway_registries([registry_one, registry_two])

        self.assertEqual(summary["registry_count"], 2)
        self.assertEqual(summary["capability_counts"]["quotes"], 2)
        self.assertEqual(summary["kind_summary"]["market_data"]["transport_modes"], ["historical", "live"])

    def test_lifecycle_trace_summary_aggregates_stage_counts(self):
        recorder_one = StrategyLifecycleRecorder(mode="paper", trade_date="2026-04-07")
        with recorder_one.stage("initialize") as metadata:
            metadata["tickers"] = 3
        with recorder_one.stage("execute"):
            pass
        recorder_one.mark_skipped("after_market", reason="not_applicable")

        recorder_two = StrategyLifecycleRecorder(mode="paper", trade_date="2026-04-08")
        with recorder_two.stage("initialize"):
            pass
        try:
            with recorder_two.stage("execute"):
                raise RuntimeError("boom")
        except RuntimeError:
            pass

        summary = summarize_lifecycle_traces(
            [recorder_one.to_dict(), recorder_two.to_dict()]
        )

        self.assertEqual(summary["run_count"], 2)
        self.assertEqual(summary["failed_run_count"], 1)
        self.assertEqual(summary["stage_summary"]["initialize"]["ok_count"], 2)
        self.assertEqual(summary["stage_summary"]["execute"]["error_count"], 1)

    def test_runtime_contract_payload_includes_mode_gateway_and_lifecycle(self):
        spec = get_runtime_mode_spec("paper")
        registry = GatewayCapabilityRegistry(
            [
                GatewaySpec(
                    kind="signal_provider",
                    name="HybridWatchlistSignalProvider",
                    transport="hybrid",
                    capabilities=("watchlist_signals",),
                )
            ]
        )
        recorder = StrategyLifecycleRecorder(mode="paper", trade_date="2026-04-08")
        with recorder.stage("initialize"):
            pass

        payload = build_runtime_contract_payload(
            mode_spec=spec,
            gateway_registry=registry,
            lifecycle=recorder,
        )

        self.assertEqual(payload["mode"]["name"], "paper")
        self.assertEqual(payload["gateway_registry"]["gateway_count"], 1)
        self.assertEqual(payload["lifecycle"]["summary"]["ok_stage_count"], 1)

    def test_build_live_gateway_registry_uses_runtime_component_names(self):
        class _FakeBroker:
            pass

        class _FakeFeed:
            pass

        class _FakeSignalProvider:
            pass

        class _FakeApprovalQueue:
            pass

        class _FakeExecutionAdapter:
            pass

        registry = build_live_gateway_registry(
            broker=_FakeBroker(),
            market_data_component=_FakeFeed(),
            signal_provider=_FakeSignalProvider(),
            learning_provider=None,
            approval_queue=_FakeApprovalQueue(),
            execution_adapter=_FakeExecutionAdapter(),
        ).to_dict()

        self.assertEqual(registry["kind_summary"]["broker"]["names"], ["_FakeBroker"])
        self.assertEqual(registry["kind_summary"]["order_execution"]["names"], ["_FakeExecutionAdapter"])

    def test_runtime_env_templates_expose_expected_keys(self):
        self.assertIn("OPENAI_API_KEY=", build_runtime_env_template())
        self.assertIn("[role_model_overrides.fundamentals]", build_runtime_toml_template())

    def test_build_runtime_graph_config_impl_applies_settings_and_overrides(self):
        with patch.dict("os.environ", {"ALPHA_VANTAGE_API_KEY": "demo"}, clear=True):
            config = build_runtime_graph_config_impl(
                historical_mode=True,
                fast_mode=True,
                require_api_key=False,
                allow_config_token=False,
                config_overrides={"custom_flag": True},
                normalize_proxy_environment_fn=lambda: None,
                load_runtime_settings_fn=lambda allow_config_token=False: {
                    "api_key": None,
                    "base_url": "https://gateway.example.com/v1",
                    "model": "gpt-5.4-mini",
                    "reasoning_effort": "medium",
                    "temperature": 0.1,
                    "top_p": 0.9,
                    "seed": 11,
                    "alpha_vantage_min_interval_seconds": 1.5,
                },
                missing_api_key_message_fn=lambda settings: "missing",
            )

        self.assertEqual(config["backend_url"], "https://gateway.example.com/v1")
        self.assertEqual(config["deep_think_llm"], "gpt-5.4-mini")
        self.assertEqual(config["graph_execution_mode"], "compressed")
        self.assertEqual(config["openai_seed"], 11)
        self.assertTrue(config["custom_flag"])
        self.assertEqual(config["data_vendors"]["core_stock_apis"], "alpha_vantage")

    def test_inspect_runtime_readiness_impl_reports_fundamentals_failure(self):
        calls = []

        def _validate(**kwargs):
            calls.append(kwargs["api_key"])
            if kwargs["api_key"] == "fund-token":
                raise RuntimeError("fund fail")

        with patch.dict("os.environ", {"ALPHA_VANTAGE_API_KEY": "", "SEC_API_USER_AGENT": ""}, clear=True):
            report = inspect_runtime_readiness_impl(
                timeout_seconds=1.0,
                allow_config_token=False,
                repo_env_file_present=True,
                normalize_proxy_environment_fn=lambda: None,
                load_runtime_settings_fn=lambda allow_config_token=False: {
                    "api_key": "main-token",
                    "base_url": "https://main.example.com/v1",
                    "model": "gpt-5.4",
                    "configured_provider_name": "main",
                },
                load_role_runtime_settings_fn=lambda role, allow_config_token=False: {
                    "override_active": True,
                    "api_key": "fund-token",
                    "base_url": "https://fund.example.com/v1",
                    "model": "gpt-5.4-mini",
                    "configured_provider_name": "fund",
                },
                effective_provider_label_fn=lambda base_url, configured_provider_name: configured_provider_name,
                redact_setting_fn=lambda value: "<set>" if value else None,
                missing_api_key_message_fn=lambda settings: "missing",
                validate_openai_compatible_auth_fn=_validate,
            )

        self.assertEqual(report["main_llm"]["status"], "ok")
        self.assertEqual(report["fundamentals_llm"]["status"], "error")
        self.assertIn("Fundamentals analyst override", " ".join(report["recommendations"]))
        self.assertIn("Repo-local .env", " ".join(report["recommendations"]))
        self.assertEqual(calls, ["main-token", "fund-token"])


if __name__ == "__main__":
    unittest.main()
