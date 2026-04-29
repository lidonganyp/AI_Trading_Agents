import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cli.paper_ops import (
    LearningPromotionGateConfig,
    _evaluate_learning_promotion_gate,
    _refresh_learning_state,
    run_learning_effect_evaluation,
    run_learning_model_comparison,
    run_paper_batch_isolated_learning,
)


class LearningEffectEvaluationTests(unittest.TestCase):
    def test_paper_batch_isolated_learning_uses_output_local_learning_store(self):
        captured_kwargs = {}

        def fake_run_paper_batch(**kwargs):
            captured_kwargs.update(kwargs)
            return {
                "summary": {
                    "status": "ok",
                    "completed_count": 2,
                    "error_count": 0,
                    "signal_source_summary": {"portfolio_manager": 2},
                },
                "summary_path": str(Path(kwargs["output_dir"]) / "batch_summary.json"),
                "output_dir": str(kwargs["output_dir"]),
                "learning_artifact_paths": {
                    "learning_metrics_snapshot_json": str(Path(kwargs["output_dir"]) / "learning_metrics_snapshot.json"),
                },
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            seed_model = temp_path / "seed_model.json"
            seed_challenger = temp_path / "seed_challenger.json"
            seed_model.write_text("{}", encoding="utf-8")
            seed_challenger.write_text("{}", encoding="utf-8")
            ops_env_path = temp_path / "ops.env"
            ops_env_path.write_text(
                'TRADINGAGENTS_DISABLE_ROLE_RUNTIME_OVERRIDES="1"\n',
                encoding="utf-8",
            )

            with patch(
                "cli.paper_ops._learning_artifact_paths",
                return_value={
                    "experience_db_path": str(temp_path / "unused.db"),
                    "meta_model_path": str(seed_model),
                    "challenger_meta_model_path": str(seed_challenger),
                },
            ), patch("cli.paper_ops.run_paper_batch", side_effect=fake_run_paper_batch), patch.dict(
                os.environ,
                {"OPS_ENV_PATH": str(ops_env_path)},
                clear=False,
            ):
                result = run_paper_batch_isolated_learning(
                    tickers=["NVDA", "MSFT"],
                    selected_analysts=["market", "news"],
                    start_date="2026-03-01",
                    end_date="2026-03-10",
                    starting_cash=100000.0,
                    output_dir=temp_path / "isolated_batch",
                    fast_mode=True,
                    per_ticker_timeout_seconds=30,
                )

            isolated = result["isolated_learning_artifacts"]
            self.assertTrue(isolated["experience_db_path"].endswith("isolated_batch/learning_store/experience.db"))
            self.assertTrue(isolated["meta_model_path"].endswith("isolated_batch/learning_store/meta_model.json"))
            self.assertTrue(isolated["learning_history_path"].endswith("isolated_batch/learning_store/learning_metrics_history.jsonl"))
            self.assertTrue(isolated["ops_env_path"].endswith("isolated_batch/learning_store/isolated_ops.env"))
            self.assertIn(
                'TRADINGAGENTS_DISABLE_ROLE_RUNTIME_OVERRIDES="1"',
                Path(isolated["ops_env_path"]).read_text(encoding="utf-8"),
            )
            self.assertFalse(captured_kwargs["refresh_learning_after_run"])
            self.assertTrue(captured_kwargs["enable_learning"])
            self.assertEqual(
                os.environ.get("TRADINGAGENTS_EXPERIENCE_DB_PATH"),
                None,
            )

    def test_learning_effect_writes_isolated_comparison_report(self):
        captured_env = []

        def fake_run_paper_batch(**kwargs):
            captured_env.append(
                {
                    "enable_learning": kwargs["enable_learning"],
                    "experience_db_path": os.environ.get("TRADINGAGENTS_EXPERIENCE_DB_PATH"),
                    "meta_model_path": os.environ.get("TRADINGAGENTS_META_MODEL_PATH"),
                    "challenger_model_path": os.environ.get("TRADINGAGENTS_CHALLENGER_META_MODEL_PATH"),
                }
            )
            output_dir = Path(kwargs["output_dir"])
            summary = {
                "status": "ok",
                "completed_count": 5,
                "error_count": 0,
                "learning_runtime": {
                    "model_loaded_runs": 0 if not kwargs["enable_learning"] else 5,
                    "prediction_count": 0 if not kwargs["enable_learning"] else 12,
                    "adjusted_count": 0 if not kwargs["enable_learning"] else 4,
                },
                "performance": (
                    {
                        "total_return": 0.05,
                        "annualized_return": 0.18,
                        "sharpe": 1.1,
                        "max_drawdown": -0.06,
                        "excess_total_return": 0.03,
                        "information_ratio": 0.6,
                    }
                    if not kwargs["enable_learning"]
                    else {
                        "total_return": 0.03,
                        "annualized_return": 0.12,
                        "sharpe": 0.9,
                        "max_drawdown": -0.08,
                        "excess_total_return": 0.01,
                        "information_ratio": 0.4,
                    }
                ),
                "after_cost_performance": (
                    {
                        "total_return": 0.03,
                        "annualized_return": 0.12,
                        "sharpe": 0.9,
                        "max_drawdown": -0.08,
                        "excess_total_return": 0.01,
                        "information_ratio": 0.4,
                    }
                    if not kwargs["enable_learning"]
                    else {
                        "total_return": 0.05,
                        "annualized_return": 0.18,
                        "sharpe": 1.1,
                        "max_drawdown": -0.06,
                        "excess_total_return": 0.03,
                        "information_ratio": 0.6,
                    }
                ),
            }
            return {
                "summary": summary,
                "summary_path": str(output_dir / "batch_summary.json"),
                "output_dir": str(output_dir),
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            seed_model = temp_path / "seed_model.json"
            seed_challenger = temp_path / "seed_challenger.json"
            seed_model.write_text("{}", encoding="utf-8")
            seed_challenger.write_text("{}", encoding="utf-8")

            with patch(
                "cli.paper_ops._learning_artifact_paths",
                return_value={
                    "experience_db_path": str(temp_path / "unused.db"),
                    "meta_model_path": str(seed_model),
                    "challenger_meta_model_path": str(seed_challenger),
                },
            ), patch("cli.paper_ops.run_paper_batch", side_effect=fake_run_paper_batch):
                result = run_learning_effect_evaluation(
                    tickers=["NVDA", "MSFT"],
                    selected_analysts=["market", "news"],
                    start_date="2026-03-01",
                    end_date="2026-03-31",
                    starting_cash=100000.0,
                    output_dir=temp_path / "effect",
                    fast_mode=True,
                    per_ticker_timeout_seconds=30,
                    signal_max_concurrency=2,
                    pipeline_prefetch_workers=1,
                )

            report_path = Path(result["report_path"])
            self.assertTrue(report_path.exists())
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["comparison"]["verdict"], "learning_improves_sample_out")
            self.assertEqual(payload["comparison"]["delta"]["total_return"], 0.02)
            self.assertEqual(payload["comparison"]["delta"]["sharpe"], 0.2)
            self.assertEqual(payload["comparison"]["delta"]["max_drawdown_improvement"], 0.02)
            self.assertTrue(payload["isolated_learning_artifacts"]["seeded_model_available"])
            self.assertEqual(len(captured_env), 2)
            self.assertTrue(all(item["experience_db_path"] for item in captured_env))
            self.assertTrue(
                all(
                    item["experience_db_path"].endswith("effect/learning_store/experience.db")
                    for item in captured_env
                )
            )

    def test_learning_effect_marks_missing_seed_model_as_inconclusive(self):
        def fake_run_paper_batch(**kwargs):
            output_dir = Path(kwargs["output_dir"])
            return {
                "summary": {
                    "status": "ok",
                    "completed_count": 3,
                    "error_count": 0,
                    "learning_runtime": {
                        "model_loaded_runs": 0,
                        "prediction_count": 0,
                        "adjusted_count": 0,
                    },
                    "performance": {
                        "total_return": 0.01,
                        "annualized_return": 0.04,
                        "sharpe": 0.3,
                        "max_drawdown": -0.05,
                    },
                },
                "summary_path": str(output_dir / "batch_summary.json"),
                "output_dir": str(output_dir),
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            with patch(
                "cli.paper_ops._learning_artifact_paths",
                return_value={
                    "experience_db_path": str(temp_path / "unused.db"),
                    "meta_model_path": str(temp_path / "missing_model.json"),
                    "challenger_meta_model_path": str(temp_path / "missing_challenger.json"),
                },
            ), patch("cli.paper_ops.run_paper_batch", side_effect=fake_run_paper_batch):
                result = run_learning_effect_evaluation(
                    tickers=["NVDA"],
                    selected_analysts=["market"],
                    start_date="2026-03-01",
                    end_date="2026-03-10",
                    starting_cash=100000.0,
                    output_dir=temp_path / "effect",
                    fast_mode=True,
                    per_ticker_timeout_seconds=30,
                )

            payload = result["report"]
            self.assertEqual(payload["comparison"]["verdict"], "inconclusive_no_seed_model")
            self.assertFalse(payload["isolated_learning_artifacts"]["seeded_model_available"])

    def test_learning_effect_marks_cash_only_windows_as_inconclusive(self):
        def fake_run_paper_batch(**kwargs):
            output_dir = Path(kwargs["output_dir"])
            return {
                "summary": {
                    "status": "ok",
                    "completed_count": 5,
                    "error_count": 0,
                    "trade_activity": {
                        "had_intents": False,
                        "had_executions": False,
                        "had_exposure": False,
                        "has_trade_evidence": False,
                        "total_intent_count": 0,
                        "total_execution_count": 0,
                        "days_with_exposure": 0,
                    },
                    "learning_runtime": {
                        "model_loaded_runs": 0 if not kwargs["enable_learning"] else 5,
                        "prediction_count": 0 if not kwargs["enable_learning"] else 12,
                        "adjusted_count": 0 if not kwargs["enable_learning"] else 4,
                    },
                    "performance": {
                        "total_return": 0.0,
                        "annualized_return": 0.0,
                        "sharpe": 0.0,
                        "max_drawdown": 0.0,
                        "excess_total_return": 0.02,
                        "information_ratio": 1.5,
                    },
                },
                "summary_path": str(output_dir / "batch_summary.json"),
                "output_dir": str(output_dir),
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            seed_model = temp_path / "seed_model.json"
            seed_challenger = temp_path / "seed_challenger.json"
            seed_model.write_text("{}", encoding="utf-8")
            seed_challenger.write_text("{}", encoding="utf-8")

            with patch(
                "cli.paper_ops._learning_artifact_paths",
                return_value={
                    "experience_db_path": str(temp_path / "unused.db"),
                    "meta_model_path": str(seed_model),
                    "challenger_meta_model_path": str(seed_challenger),
                },
            ), patch("cli.paper_ops.run_paper_batch", side_effect=fake_run_paper_batch):
                result = run_learning_effect_evaluation(
                    tickers=["NVDA"],
                    selected_analysts=["market"],
                    start_date="2026-03-17",
                    end_date="2026-03-23",
                    starting_cash=100000.0,
                    output_dir=temp_path / "effect",
                    fast_mode=True,
                    per_ticker_timeout_seconds=30,
                )

            payload = result["report"]
            self.assertEqual(payload["comparison"]["verdict"], "inconclusive_no_trades")
            self.assertEqual(
                payload["comparison"]["baseline_trade_activity"]["total_execution_count"],
                0,
            )

    def test_learning_model_comparison_uses_explicit_model_paths(self):
        captured_env = []

        def fake_run_paper_batch(**kwargs):
            captured_env.append(
                {
                    "output_dir": str(kwargs["output_dir"]),
                    "meta_model_path": os.environ.get("TRADINGAGENTS_META_MODEL_PATH"),
                    "enable_learning": kwargs["enable_learning"],
                }
            )
            output_dir = Path(kwargs["output_dir"])
            is_candidate = output_dir.name == "candidate_run"
            summary = {
                "status": "ok",
                "completed_count": 4,
                "error_count": 0,
                "learning_runtime": {
                    "model_loaded_runs": 4,
                    "prediction_count": 16,
                    "adjusted_count": 6 if is_candidate else 4,
                },
                "performance": {
                    "total_return": 0.03 if not is_candidate else 0.01,
                    "annualized_return": 0.12 if not is_candidate else 0.04,
                    "sharpe": 0.9 if not is_candidate else 0.4,
                    "max_drawdown": -0.03 if not is_candidate else -0.05,
                    "excess_total_return": 0.02 if not is_candidate else 0.005,
                    "information_ratio": 0.5 if not is_candidate else 0.2,
                },
                "after_cost_performance": {
                    "total_return": 0.01 if not is_candidate else 0.03,
                    "annualized_return": 0.04 if not is_candidate else 0.12,
                    "sharpe": 0.4 if not is_candidate else 0.9,
                    "max_drawdown": -0.05 if not is_candidate else -0.03,
                    "excess_total_return": 0.005 if not is_candidate else 0.02,
                    "information_ratio": 0.2 if not is_candidate else 0.5,
                },
            }
            return {
                "summary": summary,
                "summary_path": str(output_dir / "batch_summary.json"),
                "output_dir": str(output_dir),
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            baseline_model = temp_path / "baseline.json"
            candidate_model = temp_path / "candidate.json"
            baseline_model.write_text("{\"model_role\":\"champion\"}", encoding="utf-8")
            candidate_model.write_text("{\"model_role\":\"challenger\"}", encoding="utf-8")

            with patch(
                "tradingagents.learning.safe_load_meta_model",
                return_value=(object(), None),
            ), patch("cli.paper_ops.run_paper_batch", side_effect=fake_run_paper_batch):
                result = run_learning_model_comparison(
                    tickers=["NVDA", "MSFT"],
                    selected_analysts=["market", "news"],
                    start_date="2026-03-01",
                    end_date="2026-03-31",
                    starting_cash=100000.0,
                    output_dir=temp_path / "compare",
                    fast_mode=True,
                    per_ticker_timeout_seconds=30,
                    baseline_model_path=baseline_model,
                    candidate_model_path=candidate_model,
                    baseline_label="baseline",
                    candidate_label="candidate",
                )

            payload = result["report"]
            self.assertEqual(payload["comparison"]["verdict"], "candidate_improves_sample_out")
            self.assertEqual(payload["comparison"]["delta"]["total_return"], 0.02)
            self.assertEqual(payload["comparison"]["delta"]["max_drawdown_improvement"], 0.02)
            self.assertEqual(len(captured_env), 2)
            self.assertTrue(all(item["enable_learning"] for item in captured_env))
            self.assertTrue(captured_env[0]["meta_model_path"].endswith("baseline_run/learning_store/meta_model.json"))
            self.assertTrue(captured_env[1]["meta_model_path"].endswith("candidate_run/learning_store/meta_model.json"))

    def test_learning_model_comparison_marks_cash_only_windows_as_inconclusive(self):
        def fake_run_paper_batch(**kwargs):
            output_dir = Path(kwargs["output_dir"])
            return {
                "summary": {
                    "status": "ok",
                    "completed_count": 4,
                    "error_count": 0,
                    "trade_activity": {
                        "had_intents": False,
                        "had_executions": False,
                        "had_exposure": False,
                        "has_trade_evidence": False,
                        "total_intent_count": 0,
                        "total_execution_count": 0,
                        "days_with_exposure": 0,
                    },
                    "learning_runtime": {
                        "model_loaded_runs": 4,
                        "prediction_count": 16,
                        "adjusted_count": 4,
                    },
                    "performance": {
                        "total_return": 0.0,
                        "annualized_return": 0.0,
                        "sharpe": 0.0,
                        "max_drawdown": 0.0,
                        "excess_total_return": 0.01,
                        "information_ratio": 0.8,
                    },
                },
                "summary_path": str(output_dir / "batch_summary.json"),
                "output_dir": str(output_dir),
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            baseline_model = temp_path / "baseline.json"
            candidate_model = temp_path / "candidate.json"
            baseline_model.write_text("{\"model_role\":\"champion\"}", encoding="utf-8")
            candidate_model.write_text("{\"model_role\":\"challenger\"}", encoding="utf-8")

            with patch(
                "tradingagents.learning.safe_load_meta_model",
                return_value=(object(), None),
            ), patch("cli.paper_ops.run_paper_batch", side_effect=fake_run_paper_batch):
                result = run_learning_model_comparison(
                    tickers=["NVDA"],
                    selected_analysts=["market"],
                    start_date="2026-03-17",
                    end_date="2026-03-23",
                    starting_cash=100000.0,
                    output_dir=temp_path / "compare",
                    fast_mode=True,
                    per_ticker_timeout_seconds=30,
                    baseline_model_path=baseline_model,
                    candidate_model_path=candidate_model,
                )

            payload = result["report"]
            self.assertEqual(payload["comparison"]["verdict"], "inconclusive_no_trades")
            self.assertEqual(
                payload["comparison"]["candidate_trade_activity"]["total_intent_count"],
                0,
            )

    def test_learning_model_comparison_rejects_invalid_candidate_model(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            baseline_model = temp_path / "baseline.json"
            candidate_model = temp_path / "candidate.json"
            baseline_model.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "trained_at_utc": "2026-04-01T00:00:00Z",
                        "sample_count": 10,
                        "primary_horizon_days": 5,
                        "horizons": [5],
                        "bundles_by_regime": {},
                        "validation_summary": {"score": 0.0},
                        "model_role": "champion",
                    }
                ),
                encoding="utf-8",
            )
            candidate_model.write_text('{"version":"challenger"}', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "Candidate model path is not a valid learning model"):
                run_learning_model_comparison(
                    tickers=["NVDA"],
                    selected_analysts=["market"],
                    start_date="2026-03-01",
                    end_date="2026-03-05",
                    starting_cash=100000.0,
                    output_dir=temp_path / "compare",
                    fast_mode=True,
                    per_ticker_timeout_seconds=30,
                    baseline_model_path=baseline_model,
                    candidate_model_path=candidate_model,
                )

    def test_refresh_learning_state_blocks_promotion_when_sample_out_gate_fails(self):
        captured_compare_inputs = {}

        def fake_build_meta_model_from_store(**kwargs):
            Path(kwargs["model_path"]).write_text('{"version":"new"}', encoding="utf-8")
            Path(kwargs["challenger_model_path"]).write_text('{"version":"challenger"}', encoding="utf-8")
            return {
                "status": "trained_and_promoted",
                "sample_count": 30,
                "minimum_sample_count": 20,
                "model_path": str(Path(kwargs["model_path"]).resolve()),
                "challenger_model_path": str(Path(kwargs["challenger_model_path"]).resolve()),
                "promoted": True,
                "promoted_regimes": ["bull_high_vol"],
                "retained_regimes": [],
                "champion_score_before": 0.1,
                "challenger_score": 0.2,
                "training_metrics": {"score": 0.2},
            }

        def fake_run_learning_model_comparison(**kwargs):
            captured_compare_inputs["baseline_model"] = Path(kwargs["baseline_model_path"]).read_text(encoding="utf-8")
            captured_compare_inputs["candidate_model"] = Path(kwargs["candidate_model_path"]).read_text(encoding="utf-8")
            return compare_result

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            model_path = temp_path / "meta_model.json"
            model_path.write_text('{"version":"old"}', encoding="utf-8")
            gate = LearningPromotionGateConfig(
                tickers=["NVDA", "MSFT"],
                selected_analysts=["market", "news"],
                start_date="2026-03-17",
                end_date="2026-03-23",
                output_dir=temp_path / "gate_eval",
            )
            compare_result = {
                "report": {
                    "comparison": {
                        "verdict": "candidate_mixed_sample_out",
                        "delta": {"total_return": -0.001},
                    }
                },
                "report_path": str((temp_path / "gate_eval" / "learning_model_compare_report.json").resolve()),
                "output_dir": str((temp_path / "gate_eval").resolve()),
            }

            with patch(
                "tradingagents.learning.backfill_experience_labels",
                return_value={"labeled_count": 0, "partial_count": 0, "skipped_count": 0},
            ), patch(
                "tradingagents.learning.build_meta_model_from_store",
                side_effect=fake_build_meta_model_from_store,
            ), patch(
                "cli.paper_ops.run_learning_model_comparison",
                side_effect=fake_run_learning_model_comparison,
            ), patch(
                "cli.paper_ops._promotion_gate_window_market_regime",
                return_value={"regime_key": "bull"},
            ):
                result = _refresh_learning_state(
                    provider=object(),
                    experience_db_path=temp_path / "experience.db",
                    meta_model_path=model_path,
                    minimum_sample_count=20,
                    horizon_days=5,
                    promotion_gate=gate,
                )

            training = result["training"]
            self.assertEqual(training["internal_status"], "trained_and_promoted")
            self.assertTrue(training["internal_promoted"])
            self.assertEqual(training["status"], "trained_candidate_only_sample_out_blocked")
            self.assertFalse(training["promoted"])
            self.assertTrue(training["sample_out_blocked"])
            self.assertIn("sample_out_gate::pass_streak_0_of_1", training["promotion_blockers"])
            self.assertIn("sample_out_gate::mixed_windows=1", training["promotion_blockers"])
            self.assertEqual(training["sample_out_gate"]["status"], "blocked")
            self.assertEqual(model_path.read_text(encoding="utf-8"), '{"version":"old"}')
            self.assertEqual(captured_compare_inputs["baseline_model"], '{"version":"old"}')
            self.assertEqual(captured_compare_inputs["candidate_model"], '{"version":"new"}')

    def test_refresh_learning_state_keeps_promotion_when_sample_out_gate_passes(self):
        def fake_build_meta_model_from_store(**kwargs):
            Path(kwargs["model_path"]).write_text('{"version":"new"}', encoding="utf-8")
            Path(kwargs["challenger_model_path"]).write_text('{"version":"challenger"}', encoding="utf-8")
            return {
                "status": "trained_and_promoted",
                "sample_count": 30,
                "minimum_sample_count": 20,
                "model_path": str(Path(kwargs["model_path"]).resolve()),
                "challenger_model_path": str(Path(kwargs["challenger_model_path"]).resolve()),
                "promoted": True,
                "promoted_regimes": ["bull_high_vol"],
                "retained_regimes": [],
                "champion_score_before": 0.1,
                "challenger_score": 0.2,
                "training_metrics": {"score": 0.2},
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            model_path = temp_path / "meta_model.json"
            model_path.write_text('{"version":"old"}', encoding="utf-8")
            gate = LearningPromotionGateConfig(
                tickers=["NVDA", "MSFT"],
                selected_analysts=["market", "news"],
                start_date="2026-03-17",
                end_date="2026-03-23",
                output_dir=temp_path / "gate_eval",
            )
            compare_result = {
                "report": {
                    "comparison": {
                        "verdict": "candidate_improves_sample_out",
                        "delta": {"total_return": 0.001},
                    }
                },
                "report_path": str((temp_path / "gate_eval" / "learning_model_compare_report.json").resolve()),
                "output_dir": str((temp_path / "gate_eval").resolve()),
            }

            with patch(
                "tradingagents.learning.backfill_experience_labels",
                return_value={"labeled_count": 0, "partial_count": 0, "skipped_count": 0},
            ), patch(
                "tradingagents.learning.build_meta_model_from_store",
                side_effect=fake_build_meta_model_from_store,
            ), patch(
                "cli.paper_ops.run_learning_model_comparison",
                return_value=compare_result,
            ), patch(
                "cli.paper_ops._promotion_gate_window_market_regime",
                return_value={"regime_key": "bull"},
            ):
                result = _refresh_learning_state(
                    provider=object(),
                    experience_db_path=temp_path / "experience.db",
                    meta_model_path=model_path,
                    minimum_sample_count=20,
                    horizon_days=5,
                    promotion_gate=gate,
                )

            training = result["training"]
            self.assertEqual(training["internal_status"], "trained_and_promoted")
            self.assertTrue(training["internal_promoted"])
            self.assertEqual(training["status"], "trained_and_promoted")
            self.assertTrue(training["promoted"])
            self.assertEqual(training["sample_out_gate"]["status"], "passed")
            self.assertEqual(model_path.read_text(encoding="utf-8"), '{"version":"new"}')

    def test_refresh_learning_state_promotes_candidate_when_sample_out_gate_passes_without_internal_promotion(self):
        captured_compare_inputs = {}

        def fake_build_meta_model_from_store(**kwargs):
            Path(kwargs["model_path"]).write_text('{"version":"old"}', encoding="utf-8")
            Path(kwargs["challenger_model_path"]).write_text('{"version":"challenger"}', encoding="utf-8")
            return {
                "status": "trained_candidate_only",
                "sample_count": 30,
                "minimum_sample_count": 20,
                "model_path": str(Path(kwargs["model_path"]).resolve()),
                "challenger_model_path": str(Path(kwargs["challenger_model_path"]).resolve()),
                "promoted": False,
                "promoted_regimes": [],
                "retained_regimes": ["all"],
                "champion_score_before": 0.3,
                "challenger_score": 0.2,
                "training_metrics": {"score": 0.2},
            }

        def fake_run_learning_model_comparison(**kwargs):
            captured_compare_inputs["baseline_model"] = Path(kwargs["baseline_model_path"]).read_text(encoding="utf-8")
            captured_compare_inputs["candidate_model"] = Path(kwargs["candidate_model_path"]).read_text(encoding="utf-8")
            return compare_result

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            model_path = temp_path / "meta_model.json"
            model_path.write_text('{"version":"old"}', encoding="utf-8")
            gate = LearningPromotionGateConfig(
                tickers=["NVDA", "MSFT"],
                selected_analysts=["market", "news"],
                start_date="2026-03-17",
                end_date="2026-03-23",
                output_dir=temp_path / "gate_eval",
            )
            compare_result = {
                "report": {
                    "comparison": {
                        "verdict": "candidate_improves_sample_out",
                        "delta": {"total_return": 0.002},
                    }
                },
                "report_path": str((temp_path / "gate_eval" / "learning_model_compare_report.json").resolve()),
                "output_dir": str((temp_path / "gate_eval").resolve()),
            }

            with patch(
                "tradingagents.learning.backfill_experience_labels",
                return_value={"labeled_count": 0, "partial_count": 0, "skipped_count": 0},
            ), patch(
                "tradingagents.learning.build_meta_model_from_store",
                side_effect=fake_build_meta_model_from_store,
            ), patch(
                "cli.paper_ops.run_learning_model_comparison",
                side_effect=fake_run_learning_model_comparison,
            ), patch(
                "cli.paper_ops._promotion_gate_window_market_regime",
                return_value={"regime_key": "bull"},
            ):
                result = _refresh_learning_state(
                    provider=object(),
                    experience_db_path=temp_path / "experience.db",
                    meta_model_path=model_path,
                    minimum_sample_count=20,
                    horizon_days=5,
                    promotion_gate=gate,
                )

            training = result["training"]
            self.assertEqual(training["internal_status"], "trained_candidate_only")
            self.assertFalse(training["internal_promoted"])
            self.assertEqual(training["status"], "trained_candidate_promoted_sample_out")
            self.assertTrue(training["promoted"])
            self.assertTrue(training["sample_out_promoted"])
            self.assertEqual(training["sample_out_gate"]["status"], "passed")
            self.assertEqual(model_path.read_text(encoding="utf-8"), '{"version":"challenger"}')
            self.assertEqual(captured_compare_inputs["baseline_model"], '{"version":"old"}')
            self.assertEqual(captured_compare_inputs["candidate_model"], '{"version":"challenger"}')

    def test_evaluate_learning_promotion_gate_requires_consecutive_pass_windows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            baseline_model = temp_path / "baseline.json"
            candidate_model = temp_path / "candidate.json"
            baseline_model.write_text('{"version":"old"}', encoding="utf-8")
            candidate_model.write_text('{"version":"new"}', encoding="utf-8")
            gate = LearningPromotionGateConfig(
                tickers=["NVDA", "MSFT"],
                selected_analysts=["market", "news"],
                start_date="2026-03-17",
                end_date="2026-03-22",
                output_dir=temp_path / "gate_eval",
                batch_days=2,
                minimum_pass_windows=2,
            )
            side_effects = [
                {
                    "report": {
                        "comparison": {
                            "verdict": "candidate_improves_sample_out",
                            "delta": {"total_return": 0.001},
                        }
                    },
                    "report_path": str((temp_path / "gate_eval" / "window_1.json").resolve()),
                    "output_dir": str((temp_path / "gate_eval" / "window_1").resolve()),
                },
                {
                    "report": {
                        "comparison": {
                            "verdict": "candidate_mixed_sample_out",
                            "delta": {"total_return": 0.0},
                        }
                    },
                    "report_path": str((temp_path / "gate_eval" / "window_2.json").resolve()),
                    "output_dir": str((temp_path / "gate_eval" / "window_2").resolve()),
                },
                {
                    "report": {
                        "comparison": {
                            "verdict": "candidate_improves_sample_out",
                            "delta": {"total_return": 0.002},
                        }
                    },
                    "report_path": str((temp_path / "gate_eval" / "window_3.json").resolve()),
                    "output_dir": str((temp_path / "gate_eval" / "window_3").resolve()),
                },
            ]

            with patch(
                "cli.paper_ops.run_learning_model_comparison",
                side_effect=side_effects,
            ), patch(
                "cli.paper_ops._promotion_gate_window_market_regime",
                side_effect=[
                    {"regime_key": "bull"},
                    {"regime_key": "bull"},
                    {"regime_key": "bull"},
                ],
            ) as compare_mock:
                result = _evaluate_learning_promotion_gate(
                    config=gate,
                    artifact_paths={
                        "experience_db_path": str(temp_path / "experience.db"),
                        "meta_model_path": str(temp_path / "meta_model.json"),
                        "challenger_meta_model_path": str(temp_path / "meta_model_challenger.json"),
                    },
                    baseline_model_path=baseline_model,
                    candidate_model_path=candidate_model,
                )

            self.assertEqual(compare_mock.call_count, 3)
            self.assertEqual(result["status"], "blocked")
            self.assertFalse(result["passed"])
            self.assertIsNone(result["comparison"])
            self.assertEqual(result["summary"]["window_count"], 3)
            self.assertEqual(result["summary"]["pass_count"], 2)
            self.assertEqual(result["summary"]["mixed_count"], 1)
            self.assertEqual(result["summary"]["longest_pass_streak"], 1)
            self.assertIn("sample_out_gate::pass_streak_1_of_2", result["blockers"])
            self.assertIn("sample_out_gate::mixed_windows=1", result["blockers"])
            report_payload = json.loads(Path(result["report_path"]).read_text(encoding="utf-8"))
            self.assertEqual(report_payload["summary"]["required_pass_windows"], 2)
            self.assertEqual(len(report_payload["windows"]), 3)

    def test_evaluate_learning_promotion_gate_blocks_on_aggregate_cost_and_turnover(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            baseline_model = temp_path / "baseline.json"
            candidate_model = temp_path / "candidate.json"
            baseline_model.write_text('{"version":"old"}', encoding="utf-8")
            candidate_model.write_text('{"version":"new"}', encoding="utf-8")
            gate = LearningPromotionGateConfig(
                tickers=["NVDA", "MSFT"],
                selected_analysts=["market", "news"],
                start_date="2026-03-17",
                end_date="2026-03-18",
                output_dir=temp_path / "gate_eval",
                min_aggregate_after_cost_excess_return=0.0,
                min_aggregate_stressed_after_cost_excess_return=0.0,
                max_aggregate_avg_daily_turnover_ratio=0.25,
            )
            compare_result = {
                "report": {
                    "comparison": {
                        "verdict": "candidate_improves_sample_out",
                        "delta": {"total_return": 0.002},
                    },
                    "candidate_model": {
                        "summary": {
                            "completed_count": 2,
                            "after_cost_performance": {
                                "excess_total_return": 0.01,
                            },
                            "turnover_summary": {
                                "avg_daily_turnover_ratio": 0.41,
                            },
                            "cost_stress_summary": {
                                "performance": {
                                    "excess_total_return": -0.02,
                                }
                            },
                        }
                    },
                },
                "report_path": str((temp_path / "gate_eval" / "window_1.json").resolve()),
                "output_dir": str((temp_path / "gate_eval" / "window_1").resolve()),
            }

            with patch(
                "cli.paper_ops.run_learning_model_comparison",
                return_value=compare_result,
            ), patch(
                "cli.paper_ops._promotion_gate_window_market_regime",
                return_value={"regime_key": "bull"},
            ):
                result = _evaluate_learning_promotion_gate(
                    config=gate,
                    artifact_paths={
                        "experience_db_path": str(temp_path / "experience.db"),
                        "meta_model_path": str(temp_path / "meta_model.json"),
                        "challenger_meta_model_path": str(temp_path / "meta_model_challenger.json"),
                    },
                    baseline_model_path=baseline_model,
                    candidate_model_path=candidate_model,
                )

            self.assertEqual(result["status"], "blocked")
            self.assertFalse(result["passed"])
            self.assertEqual(result["summary"]["pass_count"], 1)
            self.assertEqual(
                result["summary"]["aggregate_metrics"]["weighted_avg_after_cost_excess_return"],
                0.01,
            )
            self.assertEqual(
                result["summary"]["aggregate_metrics"]["weighted_avg_stressed_after_cost_excess_return"],
                -0.02,
            )
            self.assertEqual(
                result["summary"]["aggregate_metrics"]["weighted_avg_daily_turnover_ratio"],
                0.41,
            )
            self.assertIn(
                "sample_out_gate::aggregate_stressed_after_cost_excess_return<0.0",
                result["blockers"],
            )
            self.assertIn(
                "sample_out_gate::aggregate_avg_daily_turnover_ratio>0.25",
                result["blockers"],
            )

    def test_evaluate_learning_promotion_gate_blocks_on_aggregate_activity_and_false_breakout(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            baseline_model = temp_path / "baseline.json"
            candidate_model = temp_path / "candidate.json"
            baseline_model.write_text('{"version":"old"}', encoding="utf-8")
            candidate_model.write_text('{"version":"new"}', encoding="utf-8")
            gate = LearningPromotionGateConfig(
                tickers=["NVDA", "MSFT"],
                selected_analysts=["market", "news"],
                start_date="2026-03-17",
                end_date="2026-03-18",
                output_dir=temp_path / "gate_eval",
                min_aggregate_days_with_executions=6.0,
                min_aggregate_avg_gross_exposure_ratio=0.10,
                max_aggregate_false_breakout_rate=0.35,
            )
            compare_result = {
                "report": {
                    "comparison": {
                        "verdict": "candidate_improves_sample_out",
                        "delta": {"total_return": 0.002},
                    },
                    "candidate_model": {
                        "summary": {
                            "completed_count": 2,
                            "trade_activity": {
                                "days_with_executions": 4,
                                "avg_gross_exposure_ratio": 0.08,
                            },
                            "learning_runtime": {
                                "refresh": {
                                    "recent_online_metrics": {
                                        "false_breakout_rate": 0.41,
                                    }
                                }
                            },
                        }
                    },
                },
                "report_path": str((temp_path / "gate_eval" / "window_1.json").resolve()),
                "output_dir": str((temp_path / "gate_eval" / "window_1").resolve()),
            }

            with patch(
                "cli.paper_ops.run_learning_model_comparison",
                return_value=compare_result,
            ), patch(
                "cli.paper_ops._promotion_gate_window_market_regime",
                return_value={"regime_key": "bull"},
            ):
                result = _evaluate_learning_promotion_gate(
                    config=gate,
                    artifact_paths={
                        "experience_db_path": str(temp_path / "experience.db"),
                        "meta_model_path": str(temp_path / "meta_model.json"),
                        "challenger_meta_model_path": str(temp_path / "meta_model_challenger.json"),
                    },
                    baseline_model_path=baseline_model,
                    candidate_model_path=candidate_model,
                )

            self.assertEqual(result["status"], "blocked")
            self.assertFalse(result["passed"])
            self.assertEqual(
                result["summary"]["aggregate_metrics"]["weighted_avg_days_with_executions"],
                4.0,
            )
            self.assertEqual(
                result["summary"]["aggregate_metrics"]["weighted_avg_gross_exposure_ratio"],
                0.08,
            )
            self.assertEqual(
                result["summary"]["aggregate_metrics"]["weighted_avg_false_breakout_rate"],
                0.41,
            )
            self.assertIn(
                "sample_out_gate::aggregate_days_with_executions<6.0",
                result["blockers"],
            )
            self.assertIn(
                "sample_out_gate::aggregate_avg_gross_exposure_ratio<0.1",
                result["blockers"],
            )
            self.assertIn(
                "sample_out_gate::aggregate_false_breakout_rate>0.35",
                result["blockers"],
            )

    def test_evaluate_learning_promotion_gate_requires_regime_coverage(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            baseline_model = temp_path / "baseline.json"
            candidate_model = temp_path / "candidate.json"
            baseline_model.write_text('{"version":"old"}', encoding="utf-8")
            candidate_model.write_text('{"version":"new"}', encoding="utf-8")
            gate = LearningPromotionGateConfig(
                tickers=["NVDA", "MSFT"],
                selected_analysts=["market", "news"],
                start_date="2026-03-17",
                end_date="2026-03-22",
                output_dir=temp_path / "gate_eval",
                batch_days=2,
                minimum_pass_windows=2,
                required_regime_keys=("bull", "bear", "high_volatility"),
            )
            side_effects = [
                {
                    "report": {
                        "comparison": {
                            "verdict": "candidate_improves_sample_out",
                            "delta": {"total_return": 0.001},
                        },
                        "candidate_model": {"summary": {"completed_count": 2}},
                    },
                    "report_path": str((temp_path / "gate_eval" / "window_1.json").resolve()),
                    "output_dir": str((temp_path / "gate_eval" / "window_1").resolve()),
                },
                {
                    "report": {
                        "comparison": {
                            "verdict": "candidate_improves_sample_out",
                            "delta": {"total_return": 0.002},
                        },
                        "candidate_model": {"summary": {"completed_count": 2}},
                    },
                    "report_path": str((temp_path / "gate_eval" / "window_2.json").resolve()),
                    "output_dir": str((temp_path / "gate_eval" / "window_2").resolve()),
                },
                {
                    "report": {
                        "comparison": {
                            "verdict": "candidate_improves_sample_out",
                            "delta": {"total_return": 0.003},
                        },
                        "candidate_model": {"summary": {"completed_count": 2}},
                    },
                    "report_path": str((temp_path / "gate_eval" / "window_3.json").resolve()),
                    "output_dir": str((temp_path / "gate_eval" / "window_3").resolve()),
                },
            ]

            with patch(
                "cli.paper_ops.run_learning_model_comparison",
                side_effect=side_effects,
            ), patch(
                "cli.paper_ops._promotion_gate_window_market_regime",
                side_effect=[
                    {"regime_key": "bull"},
                    {"regime_key": "bear"},
                    {"regime_key": "bull"},
                ],
            ):
                result = _evaluate_learning_promotion_gate(
                    config=gate,
                    artifact_paths={
                        "experience_db_path": str(temp_path / "experience.db"),
                        "meta_model_path": str(temp_path / "meta_model.json"),
                        "challenger_meta_model_path": str(temp_path / "meta_model_challenger.json"),
                    },
                    baseline_model_path=baseline_model,
                    candidate_model_path=candidate_model,
                )

            self.assertEqual(result["status"], "blocked")
            self.assertFalse(result["passed"])
            self.assertEqual(result["summary"]["pass_count"], 3)
            self.assertEqual(result["summary"]["missing_regime_keys"], ["high_volatility"])
            self.assertEqual(
                result["summary"]["aggregate_metrics"]["observed_regime_keys"],
                ["bear", "bull"],
            )
            self.assertIn(
                "sample_out_gate::missing_regimes=high_volatility",
                result["blockers"],
            )


if __name__ == "__main__":
    unittest.main()
