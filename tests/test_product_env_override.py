import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cli.paper_ops import _default_learning_history_path, build_ops_status
from tradingagents.reporting.user_dashboard import build_user_dashboard_payload


class ProductEnvOverrideTests(unittest.TestCase):
    def test_default_learning_history_path_respects_env_override(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_root = Path(temp_dir)
            with patch.dict(
                os.environ,
                {"TRADINGAGENTS_LEARNING_HISTORY_PATH": "./results/learning/product/history.jsonl"},
                clear=False,
            ):
                resolved = _default_learning_history_path(repo_root=repo_root)

            self.assertEqual(
                resolved,
                (repo_root / "results" / "learning" / "product" / "history.jsonl").resolve(),
            )

    def test_build_ops_status_respects_ops_env_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_root = Path(temp_dir)
            (repo_root / "scripts").mkdir(parents=True, exist_ok=True)
            (repo_root / "results" / "automation_logs").mkdir(parents=True, exist_ok=True)
            (repo_root / "go_live_packages" / "product").mkdir(parents=True, exist_ok=True)
            (repo_root / "mode_compare" / "product").mkdir(parents=True, exist_ok=True)
            (repo_root / "shadow_runs" / "product").mkdir(parents=True, exist_ok=True)
            (repo_root / "results" / "learning" / "product").mkdir(parents=True, exist_ok=True)

            (repo_root / "scripts" / "ops_product.env").write_text(
                "\n".join(
                    [
                        'GO_LIVE_PACKAGE_DIR="./go_live_packages/product"',
                        'LIVE_PATH_REGRESSION_DIR="./mode_compare/product"',
                        'SHADOW_OUTPUT_DIR="./shadow_runs/product"',
                        'TRADINGAGENTS_EXPERIENCE_DB_PATH="./results/learning/product/experience.db"',
                        'TRADINGAGENTS_META_MODEL_PATH="./results/learning/product/meta_model.json"',
                        'TRADINGAGENTS_CHALLENGER_META_MODEL_PATH="./results/learning/product/meta_model_challenger.json"',
                        'TRADINGAGENTS_LEARNING_HISTORY_PATH="./results/learning/product/learning_metrics_history.jsonl"',
                        'TRADINGAGENTS_LEARNING_MONITOR_DISABLE_BATCH_FILTER="1"',
                        'RECENT_DAYS="30"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (repo_root / "scripts" / "shadow_sample.env").write_text(
                'OUTPUT_DIR="./shadow_runs/product"\n',
                encoding="utf-8",
            )
            (repo_root / "go_live_packages" / "product" / "go_live_package.json").write_text(
                json.dumps({"overall_status": "not_ready", "checklist_ready": False}),
                encoding="utf-8",
            )
            (repo_root / "go_live_packages" / "product" / "go_live_summary.md").write_text(
                "summary",
                encoding="utf-8",
            )
            (repo_root / "mode_compare" / "product" / "live_path_regression.json").write_text(
                json.dumps(
                    {
                        "summary": {
                            "comparable_cases": 4,
                            "exact_rating_agreement_rate": 1.0,
                            "direction_agreement_rate": 1.0,
                            "fast_errors": 0,
                            "full_errors": 0,
                        }
                    }
                ),
                encoding="utf-8",
            )
            (repo_root / "shadow_runs" / "product" / "shadow.db").write_text("", encoding="utf-8")
            (repo_root / "shadow_runs" / "product" / "shadow_summary_recent_30d.json").write_text(
                json.dumps({"summary": {}}),
                encoding="utf-8",
            )
            (repo_root / "shadow_runs" / "product" / "shadow_cycle_journal.jsonl").write_text(
                "",
                encoding="utf-8",
            )
            (repo_root / "results" / "learning" / "product" / "experience.db").write_text("", encoding="utf-8")
            (repo_root / "results" / "learning" / "product" / "meta_model.json").write_text("{}", encoding="utf-8")
            (repo_root / "results" / "learning" / "product" / "meta_model_challenger.json").write_text("{}", encoding="utf-8")
            (repo_root / "results" / "learning" / "product" / "learning_metrics_history.jsonl").write_text(
                "",
                encoding="utf-8",
            )

            with patch.dict(
                os.environ,
                {
                    "OPS_ENV_PATH": str(repo_root / "scripts" / "ops_product.env"),
                    "TRADINGAGENTS_LEARNING_HISTORY_PATH": "./results/learning/product/learning_metrics_history.jsonl",
                    "TRADINGAGENTS_LEARNING_MONITOR_DISABLE_BATCH_FILTER": "1",
                },
                clear=False,
            ), patch("cli.paper_ops._repo_root", return_value=repo_root), patch(
                "cli.paper_ops.build_learning_monitor_payload", return_value={"online_metrics": {}, "alerts": []}
            ) as mock_monitor:
                payload = build_ops_status(repo_root=repo_root)

            self.assertEqual(payload["go_live_package"]["overall_status"], "not_ready")
            self.assertEqual(payload["go_live_status"], "not_ready")
            self.assertEqual(
                payload["learning"]["history_path"],
                str((repo_root / "results" / "learning" / "product" / "learning_metrics_history.jsonl").resolve()),
            )
            self.assertEqual(
                Path(mock_monitor.call_args.kwargs["experience_db_path"]),
                (repo_root / "results" / "learning" / "product" / "experience.db").resolve(),
            )
            self.assertEqual(
                Path(mock_monitor.call_args.kwargs["meta_model_path"]),
                (repo_root / "results" / "learning" / "product" / "meta_model.json").resolve(),
            )
            self.assertEqual(
                Path(mock_monitor.call_args.kwargs["challenger_model_path"]),
                (repo_root / "results" / "learning" / "product" / "meta_model_challenger.json").resolve(),
            )
            self.assertIsNone(mock_monitor.call_args.kwargs["batch_summary_path"])

    def test_build_user_dashboard_payload_respects_ops_env_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            repo_root = Path(temp_dir)
            (repo_root / "scripts").mkdir(parents=True, exist_ok=True)
            (repo_root / "live_runs" / "product").mkdir(parents=True, exist_ok=True)
            (repo_root / "paper_runs" / "product").mkdir(parents=True, exist_ok=True)
            (repo_root / "go_live_packages" / "product").mkdir(parents=True, exist_ok=True)
            (repo_root / "mode_compare" / "product").mkdir(parents=True, exist_ok=True)
            (repo_root / "results" / "automation_logs").mkdir(parents=True, exist_ok=True)
            (repo_root / "results" / "learning").mkdir(parents=True, exist_ok=True)

            (repo_root / "scripts" / "ops_product.env").write_text(
                "\n".join(
                    [
                        'LIVE_SMOKE_RESULT_PATH="./live_runs/product/live_smoke_result.json"',
                        'BATCH_SUMMARY_PATH="./paper_runs/product/batch_summary.json"',
                        'GO_LIVE_PACKAGE_DIR="./go_live_packages/product"',
                        'LIVE_PATH_REGRESSION_DIR="./mode_compare/product"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (repo_root / "live_runs" / "product" / "live_smoke_result.json").write_text(
                json.dumps({"trade_date": "2026-04-10", "watchlist_artifact_paths": {}}),
                encoding="utf-8",
            )
            (repo_root / "paper_runs" / "product" / "batch_summary.json").write_text(
                json.dumps({"completed_count": 1, "performance": {}}),
                encoding="utf-8",
            )
            (repo_root / "go_live_packages" / "product" / "go_live_package.json").write_text(
                json.dumps({"overall_status": "not_ready", "readiness_report": {"checks": []}}),
                encoding="utf-8",
            )
            (repo_root / "mode_compare" / "product" / "live_path_regression.json").write_text(
                json.dumps({"summary": {}}),
                encoding="utf-8",
            )
            (repo_root / "results" / "automation_logs" / "ops_status.json").write_text(
                json.dumps({"automation_health": "ok", "trade_date_et": "2026-04-10"}),
                encoding="utf-8",
            )
            (repo_root / "results" / "learning" / "learning_metrics_history.jsonl").write_text(
                "",
                encoding="utf-8",
            )

            with patch.dict(os.environ, {"OPS_ENV_PATH": str(repo_root / "scripts" / "ops_product.env")}, clear=False), patch(
                "tradingagents.reporting.user_dashboard._repo_root", return_value=repo_root
            ), patch(
                "tradingagents.learning.build_learning_monitor_payload", return_value={"online_metrics": {}}
            ):
                payload = build_user_dashboard_payload()

            self.assertTrue(payload["artifact_paths"]["live_smoke_result_path"].endswith("live_runs/product/live_smoke_result.json"))
            self.assertTrue(payload["artifact_paths"]["batch_summary_path"].endswith("paper_runs/product/batch_summary.json"))
            self.assertTrue(payload["artifact_paths"]["go_live_package_path"].endswith("go_live_packages/product/go_live_package.json"))
            self.assertTrue(payload["artifact_paths"]["live_path_regression_path"].endswith("mode_compare/product/live_path_regression.json"))


if __name__ == "__main__":
    unittest.main()
