import unittest

import tradingagents.platform as platform


class PlatformExportsTests(unittest.TestCase):
    def test_platform_module_exports_expected_public_api(self):
        expected_names = {
            "AllocationPlanBundle",
            "CurrentDateRuntimeBundle",
            "CurrentDateSignalPlanBundle",
            "GatewayCapabilityRegistry",
            "GatewaySpec",
            "LearningBootstrapAggregationState",
            "LiveExecutionBundle",
            "PaperBatchAggregationState",
            "PaperRuntimeBundle",
            "RiskPlanBundle",
            "RuntimeModeSpec",
            "SignalEnrichmentBundle",
            "StrategyLifecycleRecorder",
            "build_allocation_plan",
            "build_learning_bootstrap_summary",
            "build_live_gateway_registry",
            "build_paper_batch_summary",
            "build_paper_gateway_registry",
            "build_risk_plan",
            "build_runtime_contract_payload",
            "build_shadow_gateway_registry",
            "build_signal_enrichment_bundle",
            "execute_live_smoke_flow",
            "gateway_name",
            "get_runtime_mode_spec",
            "list_runtime_modes",
            "record_learning_bootstrap_run",
            "record_paper_batch_result",
            "serialize_live_submission_result",
            "summarize_gateway_registries",
            "summarize_lifecycle_traces",
        }

        missing = sorted(name for name in expected_names if not hasattr(platform, name))
        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
