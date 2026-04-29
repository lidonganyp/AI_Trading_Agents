import unittest
import json
from pathlib import Path
from unittest.mock import patch
import tempfile
import pickle

from cli.paper_ops import (
    _live_shadow_current_date_graph_overrides,
    RuntimeGatewayAuthError,
    build_runtime_graph_config,
    build_runtime_env_template,
    build_runtime_toml_template,
    approve_live_approval_request,
    confirm_live_submission_failure,
    reject_live_approval_request,
    reopen_live_submission_failure,
    sync_live_smoke_approval_status,
    run_runtime_smoke_check,
    summarize_execution_profiles,
    validate_runtime_gateway_auth,
)


class _FakeResponse:
    def __init__(self, status_code: int, text: str):
        self.status_code = status_code
        self.text = text
        self.reason_phrase = "error"

    @property
    def is_success(self) -> bool:
        return 200 <= self.status_code < 300

    def raise_for_status(self):
        raise RuntimeError(f"http_status={self.status_code}")


class _FakeClient:
    def __init__(self, response):
        self._response = response

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def get(self, *_args, **_kwargs):
        return self._response


class PaperOpsAuthTests(unittest.TestCase):
    def test_live_shadow_current_date_graph_overrides_disable_hold_short_circuits(self):
        current_overrides = _live_shadow_current_date_graph_overrides("2026-03-30")
        historical_overrides = _live_shadow_current_date_graph_overrides("2026-03-27")
        expected = {
            "enable_current_date_investment_short_circuit": True,
            "enable_current_date_risk_short_circuit": False,
        }

        self.assertEqual(current_overrides, expected)
        self.assertEqual(historical_overrides, expected)

    def test_validate_runtime_gateway_auth_raises_clear_token_error(self):
        with patch(
            "cli.paper_ops.load_runtime_settings",
            return_value={
                "api_key": "token",
                "base_url": "https://gateway.example.com/codex",
            },
        ), patch(
            "cli.paper_ops.validate_openai_compatible_auth",
            side_effect=RuntimeError("Gateway authentication failed (token_invalidated)."),
        ):
            with self.assertRaises(RuntimeGatewayAuthError) as ctx:
                validate_runtime_gateway_auth()

        self.assertIn("token_invalidated", str(ctx.exception))

    def test_validate_runtime_gateway_auth_accepts_successful_probe(self):
        with patch(
            "cli.paper_ops.load_runtime_settings",
            return_value={
                "api_key": "token",
                "base_url": "https://gateway.example.com/v1",
            },
        ), patch(
            "cli.paper_ops.validate_openai_compatible_auth",
            return_value=None,
        ):
            validate_runtime_gateway_auth()

    def test_get_graph_mode_compare_job_status_uses_repo_root_not_cwd(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_root = Path(temp_dir) / "repo"
            job_dir = repo_root / "experiments" / "job-123"
            job_dir.mkdir(parents=True)
            (job_dir / "status.json").write_text(
                (
                    "{\n"
                    '  "job_id": "job-123",\n'
                    '  "state": "completed",\n'
                    f'  "output_dir": "{job_dir}",\n'
                    '  "created_at_utc": "2026-03-28T00:00:00Z",\n'
                    '  "updated_at_utc": "2026-03-28T00:00:01Z",\n'
                    '  "error": null,\n'
                    '  "result_path": null\n'
                    "}\n"
                ),
                encoding="utf-8",
            )
            fake_project_dir = repo_root / "tradingagents"
            fake_project_dir.mkdir(parents=True)

            cwd = Path.cwd()
            try:
                with patch.dict(
                    "cli.paper_ops.DEFAULT_CONFIG",
                    {
                        "project_dir": str(fake_project_dir),
                        "experiments_dir": "./experiments",
                    },
                    clear=False,
                ):
                    __import__("os").chdir("/tmp")
                    from cli.paper_ops import get_graph_mode_compare_job_status

                    status = get_graph_mode_compare_job_status(job_id="job-123")
            finally:
                __import__("os").chdir(cwd)

            self.assertEqual(status["state"], "completed")

    def test_approve_live_approval_request_updates_queue_and_live_smoke(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            queue_path = Path(temp_dir) / "approval" / "queue.json"
            result_path = Path(temp_dir) / "live_smoke_result.json"
            from tradingagents.live import ManualApprovalQueue
            from tradingagents.signals import EntryTiming, OrderIntent, OrderSide, Signal, SignalRating

            queue = ManualApprovalQueue(str(queue_path))
            request = queue.submit(
                "2026-03-27",
                [
                    OrderIntent(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
                        quantity_hint=1.0,
                    )
                ],
            )
            result_path.write_text(
                json.dumps(
                    {
                        "approval_queue_path": str(queue_path),
                        "approval_request_id": request.request_id,
                        "approval_status": "pending",
                    }
                ),
                encoding="utf-8",
            )

            result = approve_live_approval_request(
                live_smoke_result_path=result_path,
                notes="operator_approved",
            )

            self.assertEqual(result["previous_status"], "pending")
            self.assertEqual(result["status"], "approved")
            self.assertEqual(result["notes"], "operator_approved")
            self.assertEqual(result["live_smoke_sync"]["status"], "approved")
            updated_live_smoke = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(updated_live_smoke["approval_status"], "approved")
            audit_entries = Path(result["audit_log_path"]).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(json.loads(audit_entries[-1])["action"], "approve_pending_request")

    def test_reject_live_approval_request_updates_queue_and_live_smoke(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            queue_path = Path(temp_dir) / "approval" / "queue.json"
            result_path = Path(temp_dir) / "live_smoke_result.json"
            from tradingagents.live import ManualApprovalQueue
            from tradingagents.signals import EntryTiming, OrderIntent, OrderSide, Signal, SignalRating

            queue = ManualApprovalQueue(str(queue_path))
            request = queue.submit(
                "2026-03-27",
                [
                    OrderIntent(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
                        quantity_hint=1.0,
                    )
                ],
            )
            result_path.write_text(
                json.dumps(
                    {
                        "approval_queue_path": str(queue_path),
                        "approval_request_id": request.request_id,
                        "approval_status": "pending",
                    }
                ),
                encoding="utf-8",
            )

            result = reject_live_approval_request(
                live_smoke_result_path=result_path,
                notes="operator_rejected",
            )

            self.assertEqual(result["previous_status"], "pending")
            self.assertEqual(result["status"], "rejected")
            self.assertEqual(result["notes"], "operator_rejected")
            self.assertEqual(result["live_smoke_sync"]["status"], "rejected")
            updated_live_smoke = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(updated_live_smoke["approval_status"], "rejected")
            audit_entries = Path(result["audit_log_path"]).read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(json.loads(audit_entries[-1])["action"], "reject_pending_request")

    def test_approve_live_approval_request_requires_pending_status(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            queue_path = Path(temp_dir) / "approval" / "queue.json"
            from tradingagents.live import ManualApprovalQueue
            from tradingagents.signals import EntryTiming, OrderIntent, OrderSide, Signal, SignalRating

            queue = ManualApprovalQueue(str(queue_path))
            request = queue.submit(
                "2026-03-27",
                [
                    OrderIntent(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
                        quantity_hint=1.0,
                    )
                ],
            )
            queue.approve(request.request_id, notes="already_approved")

            with self.assertRaises(ValueError) as ctx:
                approve_live_approval_request(approval_queue_path=queue_path, request_id=request.request_id)

            self.assertIn("Current status: approved", str(ctx.exception))

    def test_confirm_live_submission_failure_uses_live_smoke_result_context(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            queue_path = Path(temp_dir) / "approval" / "queue.json"
            from tradingagents.live import ManualApprovalQueue
            from tradingagents.signals import EntryTiming, OrderIntent, OrderSide, Signal, SignalRating

            queue = ManualApprovalQueue(str(queue_path))
            request = queue.submit(
                "2026-03-27",
                [
                    OrderIntent(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
                        quantity_hint=1.0,
                    )
                ],
            )
            queue.mark_submission_failed(
                request.request_id,
                submission_records=[{"ticker": "NVDA", "status": "accepted", "order_id": "ord-1"}],
                error_message="timeout",
            )
            result_path = Path(temp_dir) / "live_smoke_result.json"
            result_path.write_text(
                json.dumps(
                    {
                        "approval_queue_path": str(queue_path),
                        "approval_request_id": request.request_id,
                    }
                ),
                encoding="utf-8",
            )

            audit_log_path = Path(temp_dir) / "live_approval_recovery.jsonl"
            result = confirm_live_submission_failure(
                live_smoke_result_path=result_path,
                notes="ops_confirmed",
                audit_log_path=audit_log_path,
            )

            self.assertEqual(result["status"], "submitted")
            self.assertEqual(result["notes"], "ops_confirmed")
            self.assertEqual(result["request_id"], request.request_id)
            self.assertEqual(result["audit_log_path"], str(audit_log_path.resolve()))
            self.assertEqual(result["live_smoke_sync"]["status"], "submitted")
            updated_live_smoke = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(updated_live_smoke["approval_status"], "submitted")
            audit_entries = audit_log_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(audit_entries), 1)
            payload = json.loads(audit_entries[0])
            self.assertEqual(payload["action"], "confirm_submission_failed")
            self.assertEqual(payload["request_id"], request.request_id)

    def test_sync_live_smoke_approval_status_updates_result_payload(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            queue_path = Path(temp_dir) / "approval" / "queue.json"
            result_path = Path(temp_dir) / "live_smoke_result.json"
            from tradingagents.live import ManualApprovalQueue
            from tradingagents.signals import EntryTiming, OrderIntent, OrderSide, Signal, SignalRating

            queue = ManualApprovalQueue(str(queue_path))
            request = queue.submit(
                "2026-03-27",
                [
                    OrderIntent(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
                        quantity_hint=1.0,
                    )
                ],
            )
            queue.approve(request.request_id, notes="approved_for_sync")
            result_path.write_text(
                json.dumps(
                    {
                        "approval_queue_path": str(queue_path),
                        "approval_request_id": request.request_id,
                        "approval_status": "pending",
                    }
                ),
                encoding="utf-8",
            )

            result = sync_live_smoke_approval_status(live_smoke_result_path=result_path)

            self.assertEqual(result["previous_status"], "pending")
            self.assertEqual(result["status"], "approved")
            self.assertTrue(result["changed"])
            updated_live_smoke = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(updated_live_smoke["approval_status"], "approved")
            self.assertIn("approval_status_synced_at_utc", updated_live_smoke)

    def test_reopen_live_submission_failure_can_filter_retry_tickers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            queue_path = Path(temp_dir) / "approval" / "queue.json"
            from tradingagents.live import ManualApprovalQueue
            from tradingagents.signals import EntryTiming, OrderIntent, OrderSide, Signal, SignalRating

            queue = ManualApprovalQueue(str(queue_path))
            request = queue.submit(
                "2026-03-27",
                [
                    OrderIntent(
                        ticker="NVDA",
                        side=OrderSide.BUY,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        signal=Signal(ticker="NVDA", rating=SignalRating.BUY, confidence=0.9),
                        quantity_hint=1.0,
                    ),
                    OrderIntent(
                        ticker="AAPL",
                        side=OrderSide.BUY,
                        target_weight=0.1,
                        entry_timing=EntryTiming.NEXT_OPEN,
                        signal=Signal(ticker="AAPL", rating=SignalRating.BUY, confidence=0.9),
                        quantity_hint=2.0,
                    ),
                ],
            )
            queue.mark_submission_failed(
                request.request_id,
                submission_records=[{"ticker": "NVDA", "status": "accepted", "order_id": "ord-1"}],
                error_message="partial_failure",
            )

            audit_log_path = Path(temp_dir) / "live_approval_recovery.jsonl"
            result = reopen_live_submission_failure(
                approval_queue_path=queue_path,
                request_id=request.request_id,
                retry_tickers=["AAPL"],
                notes="retry_only_aapl",
                audit_log_path=audit_log_path,
            )

            self.assertEqual(result["status"], "approved")
            self.assertEqual(result["retry_tickers"], ["AAPL"])
            self.assertEqual(result["notes"], "retry_only_aapl")
            self.assertEqual(result["audit_log_path"], str(audit_log_path.resolve()))
            audit_entries = audit_log_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(audit_entries), 1)
            payload = json.loads(audit_entries[0])
            self.assertEqual(payload["action"], "reopen_submission_failed")
            self.assertEqual(payload["retry_tickers"], ["AAPL"])

    def test_shadow_signal_fallback_uses_no_api_key_historical_config(self):
        captured_kwargs = []

        class _FakeHistoricalProvider:
            def __init__(self, config=None):
                self.config = config or {}

        class _FakeRuleBasedSignalProvider:
            def __init__(self, *, historical_provider_factory, config=None):
                self._historical_provider_factory = historical_provider_factory

            def signal_for_date(self, ticker, trade_date):
                self._historical_provider_factory()
                from tradingagents.signals import Signal, SignalRating

                return Signal(
                    ticker=ticker,
                    rating=SignalRating.HOLD,
                    confidence=0.6,
                    metadata={"source": "fallback_rule"},
                )

        class _FakeHybridWatchlistSignalProvider:
            def __init__(self, *, primary_provider, fallback_provider):
                self._fallback_provider = fallback_provider

            def signals_for_date(self, trade_date):
                signal = self._fallback_provider.signal_for_date("NVDA", trade_date)
                return type("_Batch", (), {"signals": [signal], "errors": {}})()

        class _FakePrimaryProvider:
            def __init__(self, *args, **kwargs):
                pass

        class _FakeFeed:
            def get_quotes(self, tickers):
                return {ticker: {"price": 100.0, "open": 100.0} for ticker in tickers}

        class _FakeShadowService:
            def __init__(self, *args, **kwargs):
                pass

            def run_cycle(self, *, intents, tickers, generated_at, measured_at):
                return object(), intents, []

        def _fake_build_runtime_graph_config(**kwargs):
            captured_kwargs.append(kwargs)
            return {}

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("cli.paper_ops.build_runtime_graph_config", side_effect=_fake_build_runtime_graph_config), patch(
                "tradingagents.dataflows.HistoricalDataProvider",
                _FakeHistoricalProvider,
            ), patch(
                "tradingagents.signals.HybridWatchlistSignalProvider",
                _FakeHybridWatchlistSignalProvider,
            ), patch(
                "tradingagents.signals.WatchlistGraphSignalProvider",
                _FakePrimaryProvider,
            ), patch(
                "tradingagents.signals.fallback.RuleBasedSignalProvider",
                _FakeRuleBasedSignalProvider,
            ), patch(
                "tradingagents.live.AlpacaLiveMarketDataFeed",
                return_value=_FakeFeed(),
            ), patch(
                "tradingagents.live.ShadowLiveService",
                _FakeShadowService,
            ), patch(
                "tradingagents.live.ShadowLiveMonitor",
                return_value=object(),
            ):
                from cli.paper_ops import run_shadow_once

                result = run_shadow_once(
                    tickers=["NVDA"],
                    trade_date="2026-03-27",
                    output_dir=Path(temp_dir) / "shadow",
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["runtime_contract"]["mode"]["name"], "shadow")
        self.assertIn(
            {
                "historical_mode": True,
                "fast_mode": True,
                "require_api_key": False,
            },
            captured_kwargs,
        )

    def test_build_runtime_graph_config_propagates_sampling_controls(self):
        with patch(
            "cli.paper_ops.load_runtime_settings",
            return_value={
                "api_key": "main",
                "base_url": "https://main",
                "model": "gpt-5.4",
                "reasoning_effort": "high",
                "temperature": 0.0,
                "top_p": 0.25,
                "seed": 7,
                "alpha_vantage_min_interval_seconds": None,
            },
        ):
            config = build_runtime_graph_config(require_api_key=False)

        self.assertEqual(config["openai_reasoning_effort"], "high")
        self.assertEqual(config["openai_temperature"], 0.0)
        self.assertEqual(config["openai_top_p"], 0.25)
        self.assertEqual(config["openai_seed"], 7)

    def test_run_shadow_once_fails_closed_when_alpaca_feed_is_unavailable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch(
                "cli.paper_ops._build_shadow_market_data_feed_strict",
                side_effect=RuntimeError("alpaca unavailable"),
            ):
                from cli.paper_ops import run_shadow_once

                result = run_shadow_once(
                    tickers=["NVDA"],
                    trade_date="2026-03-27",
                    output_dir=Path(temp_dir) / "shadow",
                    selected_analysts=["market"],
                    fast_mode=True,
                    per_ticker_timeout_seconds=10,
                )

        self.assertEqual(result["status"], "error")
        self.assertIn("alpaca unavailable", result["runtime_error"])

    def test_inspect_runtime_readiness_summarizes_dependencies(self):
        with patch(
            "cli.paper_ops.load_runtime_settings",
            return_value={
                "api_key": "main-token",
                "base_url": "https://main.example.com/v1",
                "model": "gpt-5.4",
                "reasoning_effort": "high",
                "configured_provider_name": "main",
                "config_token_available": False,
                "allow_config_token": False,
            },
        ), patch(
            "cli.paper_ops.load_role_runtime_settings",
            return_value={
                "override_active": True,
                "api_key": "fund-token",
                "base_url": "https://fund.example.com/v1",
                "model": "gpt-5.4-mini",
                "reasoning_effort": "low",
                "config_token_available": False,
                "allow_config_token": False,
            },
        ), patch(
            "cli.paper_ops.validate_openai_compatible_auth",
            side_effect=[None, RuntimeError("fundamentals auth failed")],
        ), patch(
            "os.getenv",
            side_effect=lambda key, default=None: {
                "ALPHA_VANTAGE_API_KEY": None,
                "SEC_API_USER_AGENT": None,
            }.get(key, default),
        ):
            from cli.paper_ops import inspect_runtime_readiness

            report = inspect_runtime_readiness(timeout_seconds=1.0)

        self.assertEqual(report["main_llm"]["status"], "ok")
        self.assertEqual(report["fundamentals_llm"]["status"], "error")
        self.assertFalse(report["market_data"]["alpha_vantage_api_key_present"])
        self.assertTrue(report["recommendations"])

    def test_build_runtime_env_template_contains_key_overrides(self):
        template = build_runtime_env_template()

        self.assertIn("OPENAI_API_KEY=", template)
        self.assertIn("TRADINGAGENTS_FUNDAMENTALS_OPENAI_API_KEY=", template)
        self.assertIn("ALPHA_VANTAGE_API_KEY=", template)
        self.assertIn("SEC_API_USER_AGENT=", template)

    def test_build_runtime_toml_template_contains_role_override(self):
        template = build_runtime_toml_template()

        self.assertIn("[role_model_overrides.fundamentals]", template)
        self.assertIn('experimental_bearer_token = "YOUR_FUNDAMENTALS_TOKEN"', template)

    def test_run_runtime_smoke_check_summarizes_probes(self):
        with patch(
            "cli.paper_ops.load_runtime_settings",
            return_value={"api_key": "main", "base_url": "https://main", "model": "gpt-5.4", "reasoning_effort": "high"},
        ), patch(
            "cli.paper_ops.load_role_runtime_settings",
            return_value={"override_active": False},
        ), patch(
            "cli.paper_ops.build_runtime_graph_config",
            return_value={},
        ), patch(
            "cli.paper_ops.set_config",
            return_value=None,
        ), patch(
            "cli.paper_ops._probe_llm_completion",
            return_value={"status": "ok", "duration_seconds": 0.1, "preview": "OK", "error": None},
        ), patch(
            "cli.paper_ops._probe_snapshot",
            side_effect=[
                {"status": "ok", "duration_seconds": 0.2, "keys": ["latest_bar"], "error": None},
                {"status": "ok", "duration_seconds": 0.3, "keys": ["company_news", "macro_news"], "error": None},
                {"status": "ok", "duration_seconds": 0.4, "keys": ["overview"], "error": None},
            ],
        ):
            report = run_runtime_smoke_check(
                ticker="NVDA",
                trade_date="2026-03-27",
                timeout_seconds=5.0,
            )

        self.assertEqual(report["main_llm_probe"]["status"], "ok")
        self.assertEqual(report["fundamentals_llm_probe"]["status"], "disabled")
        self.assertEqual(report["market_snapshot_probe"]["status"], "ok")

    def test_make_graph_factory_reuses_graph_within_same_thread(self):
        calls = {"count": 0}

        class _FakeGraph:
            def __init__(self, *args, **kwargs):
                calls["count"] += 1

        with patch(
            "tradingagents.graph.trading_graph.TradingAgentsGraph",
            _FakeGraph,
        ), patch(
            "cli.paper_ops.build_runtime_graph_config",
            return_value={},
        ):
            from cli.paper_ops import make_graph_factory

            factory = make_graph_factory(
                historical_mode=False,
                fast_mode=False,
                selected_analysts=["market"],
            )
            graph1 = factory()
            graph2 = factory()

        self.assertEqual(calls["count"], 1)
        self.assertIs(graph1, graph2)

    def test_make_graph_factory_is_picklable(self):
        with patch(
            "cli.paper_ops.build_runtime_graph_config",
            return_value={},
        ):
            from cli.paper_ops import make_graph_factory

            factory = make_graph_factory(
                historical_mode=False,
                fast_mode=False,
                selected_analysts=["market"],
            )
            restored = pickle.loads(pickle.dumps(factory))

        self.assertTrue(callable(restored))

    def test_summarize_execution_profiles_preserves_multiple_samples(self):
        summary = summarize_execution_profiles(
            {
                "2026-03-27:NVDA": {
                    "analyst_stage_duration_seconds": 4.0,
                    "risk_stage_duration_seconds": 10.0,
                    "total_duration_seconds": 20.0,
                },
                "2026-03-28:NVDA": {
                    "analyst_stage_duration_seconds": 6.0,
                    "risk_stage_duration_seconds": 8.0,
                    "total_duration_seconds": 18.0,
                },
            }
        )

        self.assertEqual(summary["tickers_with_profiles"], 2)
        self.assertEqual(
            summary["avg_stage_duration_seconds"]["analyst_stage_duration_seconds"],
            5.0,
        )
        self.assertEqual(
            summary["max_stage_duration_seconds"]["risk_stage_duration_seconds"],
            10.0,
        )


if __name__ == "__main__":
    unittest.main()
