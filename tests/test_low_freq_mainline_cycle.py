import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cli.paper_ops import build_ops_status, run_low_freq_product_mainline_cycle


class LowFreqMainlineCycleTests(unittest.TestCase):
    def _write_env(self, root: Path) -> Path:
        (root / "scripts").mkdir(parents=True, exist_ok=True)
        (root / "paper_runs" / "product").mkdir(parents=True, exist_ok=True)
        (root / "profiles").mkdir(parents=True, exist_ok=True)
        (root / "results" / "mainline" / "low_freq_product").mkdir(parents=True, exist_ok=True)
        (root / "results" / "automation_logs").mkdir(parents=True, exist_ok=True)
        (root / "shadow_runs" / "product").mkdir(parents=True, exist_ok=True)
        (root / "mode_compare" / "product").mkdir(parents=True, exist_ok=True)
        (root / "go_live_packages" / "product").mkdir(parents=True, exist_ok=True)
        (root / "live_runs" / "product").mkdir(parents=True, exist_ok=True)
        (root / "results" / "dashboard" / "product").mkdir(parents=True, exist_ok=True)

        (root / "paper_runs" / "product" / "batch_summary.json").write_text(
            json.dumps({"completed_count": 32}),
            encoding="utf-8",
        )
        (root / "profiles" / "mainline.json").write_text(json.dumps({"name": "mainline"}), encoding="utf-8")
        (root / "scripts" / "ops_product_controls.json").write_text(json.dumps({"manual_approval": {}}), encoding="utf-8")
        state_path = root / "results" / "mainline" / "low_freq_product" / "low_freq_product_mainline_state.json"
        state_path.write_text(
            json.dumps(
                {
                    "current_phase": "shadow_ready",
                    "eligible_for_promotion": True,
                    "selected_candidate_label": "v4_clean",
                }
            ),
            encoding="utf-8",
        )

        ops_env_path = root / "scripts" / "ops_low_freq_commercial_mainline.env"
        ops_env_path.write_text(
            "\n".join(
                [
                    'PRODUCT_NAME="low_freq_commercial_core5_v4"',
                    'TICKERS="AMD,AAPL,JPM"',
                    'REGRESSION_TICKERS="AMD,AAPL"',
                    'ANALYSTS="market,news,fundamentals"',
                    'BATCH_SUMMARY_PATH="./paper_runs/product/batch_summary.json"',
                    'TRADINGAGENTS_STRATEGY_PROFILE_PATH="./profiles/mainline.json"',
                    'SHADOW_OUTPUT_DIR="./shadow_runs/product"',
                    'SHADOW_SIGNAL_MODE="hybrid"',
                    'LIVE_PATH_REGRESSION_DIR="./mode_compare/product"',
                    'GO_LIVE_PACKAGE_DIR="./go_live_packages/product"',
                    'CHECKLIST_PATH="./live_runs/product/live_checklist.json"',
                    'LOW_FREQ_PRODUCT_CONTROLS_PATH="./scripts/ops_product_controls.json"',
                    'OPS_STATUS_OUTPUT_PATH="./results/automation_logs/ops_status_product.json"',
                    'LIVE_MODE_OVERRIDE_OUTPUT_PATH="./results/automation_logs/live_mode_override_product.json"',
                    'DASHBOARD_OUTPUT_DIR="./results/dashboard/product"',
                    'LOW_FREQ_MAINLINE_STATE_PATH="./results/mainline/low_freq_product/low_freq_product_mainline_state.json"',
                    'TRADINGAGENTS_LEARNING_MONITOR_DISABLE_BATCH_FILTER="1"',
                    'RECENT_DAYS="30"',
                    'TRADINGAGENTS_ADAPTIVE_UNIVERSE="0"',
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        return ops_env_path

    def test_mainline_cycle_capture_stage_updates_state(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ops_env_path = self._write_env(root)
            with patch("cli.paper_ops._repo_root", return_value=root), patch(
                "cli.paper_ops.run_shadow_cycle",
                return_value={
                    "status": "ok",
                    "trade_date": "2026-04-10",
                    "generated_at": "2026-04-10T09:00:00Z",
                    "proposal_count": 3,
                    "output_dir": str(root / "shadow_runs" / "product"),
                },
            ) as mock_shadow_cycle:
                result = run_low_freq_product_mainline_cycle(
                    ops_env_path=ops_env_path,
                    trade_date="2026-04-10",
                    stage="advance",
                )

            self.assertEqual(result["resolved_stage"], "capture")
            self.assertEqual(result["current_phase"], "shadow_capture_recorded")
            self.assertEqual(result["recommended_next_step"], "measure_shadow_and_run_operational_gates")
            self.assertEqual(mock_shadow_cycle.call_count, 1)

            state = json.loads(
                (root / "results" / "mainline" / "low_freq_product" / "low_freq_product_mainline_state.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(state["current_phase"], "shadow_capture_recorded")
            self.assertEqual(state["last_shadow_capture_generated_at"], "2026-04-10T09:00:00Z")
            self.assertTrue((root / "results" / "mainline" / "low_freq_product" / "low_freq_product_mainline_cycle_result.json").exists())
            self.assertTrue((root / "results" / "mainline" / "low_freq_product" / "low_freq_product_mainline_cycle_summary.md").exists())


    def test_mainline_cycle_capture_with_zero_proposals_waits_for_trade_evidence(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ops_env_path = self._write_env(root)
            with patch("cli.paper_ops._repo_root", return_value=root), patch(
                "cli.paper_ops.run_shadow_cycle",
                return_value={
                    "status": "ok",
                    "trade_date": "2026-04-10",
                    "generated_at": "2026-04-10T09:00:00Z",
                    "proposal_count": 0,
                    "output_dir": str(root / "shadow_runs" / "product"),
                },
            ):
                result = run_low_freq_product_mainline_cycle(
                    ops_env_path=ops_env_path,
                    trade_date="2026-04-10",
                    stage="advance",
                )

            self.assertEqual(result["resolved_stage"], "capture")
            self.assertEqual(result["current_phase"], "shadow_waiting_for_trade_evidence")
            self.assertEqual(
                result["recommended_next_step"],
                "wait_for_next_trading_capture_or_adjust_signal_policy",
            )

            state = json.loads(
                (root / "results" / "mainline" / "low_freq_product" / "low_freq_product_mainline_state.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(state["last_shadow_capture_proposal_count"], 0)
            self.assertEqual(state["current_phase"], "shadow_waiting_for_trade_evidence")

    def test_mainline_cycle_advance_from_capture_runs_measure_and_post_pipeline(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ops_env_path = self._write_env(root)
            (root / "shadow_runs" / "product" / "shadow_capture_result.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "trade_date": "2026-04-10",
                        "generated_at": "2026-04-10T09:00:00Z",
                        "proposal_count": 3,
                    }
                ),
                encoding="utf-8",
            )

            with patch("cli.paper_ops._repo_root", return_value=root), patch(
                "cli.paper_ops.run_shadow_cycle",
                return_value={
                    "status": "ok",
                    "generated_at": "2026-04-10T09:00:00Z",
                    "measured_at": "2026-04-10T09:31:00Z",
                    "drift_count": 3,
                },
            ) as mock_shadow_cycle, patch(
                "cli.paper_ops.run_shadow_summary",
                return_value={
                    "proposal_count": 3,
                    "drift_count": 3,
                    "latest_generated_at": "2026-04-10T09:00:00Z",
                    "latest_measured_at": "2026-04-10T09:31:00Z",
                },
            ), patch(
                "cli.paper_ops.run_live_path_regression",
                return_value={
                    "output_path": str(root / "mode_compare" / "product" / "live_path_regression.json"),
                    "output_dir": str(root / "mode_compare" / "product"),
                },
            ), patch(
                "cli.paper_ops.build_live_path_regression_gate",
                return_value={"passed": True, "failed_checks": []},
            ), patch(
                "tradingagents.live.product_controls.sync_checklist_with_product_controls",
                return_value={"status": "ok", "checklist_ready": True},
            ), patch(
                "cli.paper_ops.build_go_live_package",
                return_value={
                    "overall_status": "eligible_for_small_capital_go_live",
                    "checklist_ready": True,
                    "failed_readiness_checks": [],
                    "failed_checklist_items": [],
                },
            ), patch(
                "cli.paper_ops.build_ops_status",
                return_value={
                    "automation_health": "ok",
                    "go_live_status": "eligible_for_small_capital_go_live",
                    "blockers": [],
                    "warnings": [],
                },
            ), patch(
                "cli.paper_ops.write_live_mode_override_from_ops_status",
                return_value={
                    "output_path": str(root / "results" / "automation_logs" / "live_mode_override_product.json"),
                    "override": {"active": False, "mode": "normal"},
                },
            ), patch(
                "tradingagents.reporting.build_user_dashboard",
                return_value={
                    "html_path": str(root / "results" / "dashboard" / "product" / "index.html"),
                    "data_path": str(root / "results" / "dashboard" / "product" / "dashboard_data.json"),
                },
            ):
                result = run_low_freq_product_mainline_cycle(
                    ops_env_path=ops_env_path,
                    trade_date="2026-04-10",
                    stage="advance",
                )

            self.assertEqual(result["resolved_stage"], "measure")
            self.assertEqual(result["current_phase"], "small_capital_go_live_ready")
            self.assertEqual(result["recommended_next_step"], "run_live_smoke_and_manual_approval")
            self.assertIn("shadow_measure", result["executed_steps"])
            self.assertIn("dashboard", result["executed_steps"])
            self.assertEqual(mock_shadow_cycle.call_count, 1)

            state = json.loads(
                (root / "results" / "mainline" / "low_freq_product" / "low_freq_product_mainline_state.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(state["current_phase"], "small_capital_go_live_ready")
            self.assertTrue(state["live_path_regression_passed"])
            self.assertEqual(state["go_live_status"], "eligible_for_small_capital_go_live")
            self.assertTrue((root / "results" / "automation_logs" / "ops_status_product.json").exists())


    def test_mainline_cycle_advance_from_zero_proposal_capture_skips_measure_and_does_not_validate(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ops_env_path = self._write_env(root)
            (root / "shadow_runs" / "product" / "shadow_capture_result.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "trade_date": "2026-04-10",
                        "generated_at": "2026-04-10T09:00:00Z",
                        "proposal_count": 0,
                    }
                ),
                encoding="utf-8",
            )

            with patch("cli.paper_ops._repo_root", return_value=root), patch(
                "cli.paper_ops.run_shadow_cycle",
            ) as mock_shadow_cycle, patch(
                "cli.paper_ops.run_shadow_summary",
                return_value={
                    "proposal_count": 0,
                    "drift_count": 0,
                    "latest_generated_at": None,
                    "latest_measured_at": None,
                },
            ), patch(
                "cli.paper_ops.run_live_path_regression",
                return_value={
                    "output_path": str(root / "mode_compare" / "product" / "live_path_regression.json"),
                    "output_dir": str(root / "mode_compare" / "product"),
                },
            ), patch(
                "cli.paper_ops.build_live_path_regression_gate",
                return_value={"passed": True, "failed_checks": []},
            ), patch(
                "tradingagents.live.product_controls.sync_checklist_with_product_controls",
                return_value={"status": "ok", "checklist_ready": True},
            ), patch(
                "cli.paper_ops.build_go_live_package",
                return_value={
                    "overall_status": "not_ready",
                    "checklist_ready": True,
                    "failed_readiness_checks": [],
                    "failed_checklist_items": [],
                },
            ), patch(
                "cli.paper_ops.build_ops_status",
                return_value={
                    "automation_health": "degraded",
                    "go_live_status": "not_ready",
                    "blockers": [],
                    "warnings": ["no_shadow_drifts"],
                },
            ), patch(
                "cli.paper_ops.write_live_mode_override_from_ops_status",
                return_value={
                    "output_path": str(root / "results" / "automation_logs" / "live_mode_override_product.json"),
                    "override": {"active": False, "mode": "normal"},
                },
            ), patch(
                "tradingagents.reporting.build_user_dashboard",
                return_value={
                    "html_path": str(root / "results" / "dashboard" / "product" / "index.html"),
                    "data_path": str(root / "results" / "dashboard" / "product" / "dashboard_data.json"),
                },
            ):
                result = run_low_freq_product_mainline_cycle(
                    ops_env_path=ops_env_path,
                    trade_date="2026-04-10",
                    stage="advance",
                )

            self.assertEqual(result["resolved_stage"], "post")
            self.assertEqual(result["current_phase"], "shadow_waiting_for_trade_evidence")
            self.assertEqual(
                result["recommended_next_step"],
                "wait_for_next_trading_capture_or_adjust_signal_policy",
            )
            self.assertNotIn("shadow_measure", result["executed_steps"])
            mock_shadow_cycle.assert_not_called()

    def test_mainline_cycle_bootstrap_learning_updates_state(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ops_env_path = self._write_env(root)
            (root / "paper_runs" / "product" / "batch_summary.json").write_text(
                json.dumps(
                    {
                        "completed_count": 32,
                        "trade_dates": ["2026-02-17", "2026-02-18", "2026-04-01"],
                    }
                ),
                encoding="utf-8",
            )

            with patch("cli.paper_ops._repo_root", return_value=root), patch(
                "cli.paper_ops.run_learning_bootstrap_batches",
                return_value={
                    "summary": {"status": "ok"},
                    "report_path": str(root / "results" / "learning" / "report.json"),
                    "output_dir": str(root / "results" / "learning" / "bootstrap"),
                },
            ), patch(
                "cli.paper_ops.build_learning_status",
                return_value={
                    "alerts": [],
                    "experience_summary": {"labeled_experiences": 0, "pending_experiences": 0},
                    "full_experience_summary": {"labeled_experiences": 64, "pending_experiences": 2, "total_experiences": 66},
                    "model_available": True,
                    "challenger_available": True,
                },
            ):
                result = run_low_freq_product_mainline_cycle(
                    ops_env_path=ops_env_path,
                    trade_date="2026-04-10",
                    stage="bootstrap_learning",
                )

            self.assertEqual(result["resolved_stage"], "bootstrap_learning")
            self.assertIn("learning_bootstrap", result["executed_steps"])
            self.assertEqual(result["learning_bootstrap"]["start_date"], "2026-02-17")
            self.assertEqual(result["learning_bootstrap"]["end_date"], "2026-04-01")
            self.assertEqual(result["recommended_next_step"], "resume_mainline_shadow_cycle")

            state = json.loads(
                (root / "results" / "mainline" / "low_freq_product" / "low_freq_product_mainline_state.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(state["last_learning_bootstrap_start_date"], "2026-02-17")
            self.assertEqual(state["last_learning_bootstrap_end_date"], "2026-04-01")
            self.assertEqual(state["last_learning_experience_summary"]["labeled_experiences"], 64)


    def test_ops_status_accepts_unified_mainline_cycle_cron(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            ops_env_path = self._write_env(root)
            current_time = __import__("datetime").datetime(2026, 4, 10, 14, 0, 0, tzinfo=__import__("datetime").timezone.utc)
            shadow_dir = root / "shadow_runs" / "product"
            mode_dir = root / "mode_compare" / "product"
            package_dir = root / "go_live_packages" / "product"
            logs_dir = root / "results" / "automation_logs"

            (shadow_dir / "shadow.db").write_text("", encoding="utf-8")
            (shadow_dir / "shadow_summary_recent_30d.json").write_text(
                json.dumps(
                    {
                        "proposal_count": 1,
                        "drift_count": 1,
                        "latest_generated_at": "2026-04-10T13:25:00Z",
                        "latest_measured_at": "2026-04-10T13:35:00Z",
                        "drift_summary": {"mean_adverse_drift_bps": 5.0},
                    }
                ),
                encoding="utf-8",
            )
            (shadow_dir / "shadow_cycle_journal.jsonl").write_text(
                json.dumps(
                    {
                        "recorded_at_utc": "2026-04-10T13:35:01Z",
                        "mode": "measure",
                        "status": "ok",
                        "trade_date": "2026-04-10",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (mode_dir / "live_path_regression.json").write_text(
                json.dumps(
                    {
                        "summary": {
                            "comparable_cases": 2,
                            "exact_rating_agreement_rate": 1.0,
                            "direction_agreement_rate": 1.0,
                            "full_errors": 0,
                            "fast_errors": 0,
                            "full_timeouts": 0,
                            "fast_timeouts": 0,
                        }
                    }
                ),
                encoding="utf-8",
            )
            (package_dir / "go_live_package.json").write_text(
                json.dumps(
                    {
                        "overall_status": "eligible_for_small_capital_go_live",
                        "checklist_ready": True,
                        "failed_readiness_checks": [],
                        "failed_checklist_items": [],
                        "failed_reconciliation_flags": [],
                        "remediation_plan": [],
                    }
                ),
                encoding="utf-8",
            )
            (package_dir / "go_live_summary.md").write_text("# ok\n", encoding="utf-8")
            (root / "results" / "mainline" / "low_freq_product" / "low_freq_product_mainline_state.json").write_text(
                json.dumps(
                    {
                        "current_phase": "shadow_validated",
                        "eligible_for_promotion": True,
                        "selected_candidate_label": "v4_clean",
                    }
                ),
                encoding="utf-8",
            )
            (root / "scripts" / "low_freq_product_mainline_cycle.sh").write_text("#!/usr/bin/env bash\n", encoding="utf-8")

            for log_name in ["low_freq_product_mainline_cycle.log"]:
                log_path = logs_dir / log_name
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_path.write_text("completed\n", encoding="utf-8")

            ts = current_time.timestamp()
            for artifact in [
                shadow_dir / "shadow.db",
                shadow_dir / "shadow_summary_recent_30d.json",
                shadow_dir / "shadow_cycle_journal.jsonl",
                mode_dir / "live_path_regression.json",
                package_dir / "go_live_package.json",
                package_dir / "go_live_summary.md",
                logs_dir / "low_freq_product_mainline_cycle.log",
                root / "results" / "mainline" / "low_freq_product" / "low_freq_product_mainline_state.json",
            ]:
                __import__("os").utime(artifact, (ts, ts))

            cron_lines = [
                "CRON_TZ=America/New_York",
                f"25 9 * * 1-5 {(root / 'scripts' / 'low_freq_product_mainline_cycle.sh').resolve()} {ops_env_path}",
            ]

            with patch.dict(__import__("os").environ, {"OPS_ENV_PATH": str(ops_env_path)}, clear=False), patch(
                "cli.paper_ops.build_learning_monitor_payload",
                return_value={"online_metrics": {"alerts": []}},
            ):
                status = build_ops_status(
                    repo_root=root,
                    current_time_utc=current_time,
                    cron_lines=cron_lines,
                )

            self.assertEqual(status["cron"]["satisfied_by"], "unified_mainline_cycle")
            self.assertNotIn("missing_cron::low_freq_product_mainline_cycle.sh", status["blockers"])


if __name__ == "__main__":
    unittest.main()
