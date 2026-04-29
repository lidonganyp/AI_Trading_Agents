import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cli.paper_ops import _resolve_strategy_runtime, run_auto_strategy_optimization
from tradingagents.optimizer import (
    StrategyCandidateEvaluation,
    StrategyProfile,
    evaluate_promotion_eligibility,
    select_champion_candidate,
    summarize_batch_metrics,
)


class StrategyProfileTests(unittest.TestCase):
    def test_strategy_profile_round_trip_json(self):
        profile = StrategyProfile(
            name="defensive_minimal",
            selected_analysts=["market", "news", "fundamentals"],
            graph_mode="minimal",
            max_positions=4,
            max_position_weight=0.12,
            total_long_exposure=0.7,
            min_confidence=0.64,
            flat_context_probe_target_weight_floor=0.03,
            strong_flat_context_probe_target_weight_floor=0.04,
            probe_min_rebalance_weight_delta=0.004,
            enable_selective_hold_upgrade=True,
            selective_hold_upgrade_target_weight=0.03,
            enable_hold_pilot_positions=True,
            hold_pilot_target_weight=0.03,
            hold_pilot_probability_threshold=0.18,
            hold_pilot_expected_return_threshold=0.008,
            hold_pilot_confidence_relaxation=0.1,
            adaptive_universe=True,
            adaptive_universe_target_size=6,
            adaptive_universe_file="./assets/bootstrap_universe_us_largecap.txt",
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "profile.json"
            profile.write_json(path)
            loaded = StrategyProfile.read_json(path)

        self.assertEqual(loaded.name, profile.name)
        self.assertEqual(loaded.graph_mode, "minimal")
        self.assertEqual(loaded.fast_mode, "minimal")
        self.assertEqual(loaded.selected_analysts, profile.selected_analysts)
        self.assertTrue(loaded.adaptive_universe)
        self.assertEqual(loaded.adaptive_universe_target_size, 6)
        self.assertAlmostEqual(loaded.flat_context_probe_target_weight_floor, 0.03)
        self.assertAlmostEqual(loaded.strong_flat_context_probe_target_weight_floor, 0.04)
        self.assertAlmostEqual(loaded.probe_min_rebalance_weight_delta, 0.004)
        self.assertTrue(loaded.enable_selective_hold_upgrade)
        self.assertAlmostEqual(loaded.selective_hold_upgrade_target_weight, 0.03)
        self.assertTrue(loaded.enable_hold_pilot_positions)
        self.assertAlmostEqual(loaded.hold_pilot_target_weight, 0.03)
        self.assertAlmostEqual(loaded.hold_pilot_probability_threshold, 0.18)
        self.assertAlmostEqual(loaded.hold_pilot_expected_return_threshold, 0.008)
        self.assertAlmostEqual(loaded.hold_pilot_confidence_relaxation, 0.1)

    def test_resolve_strategy_runtime_applies_profile_overrides(self):
        profile = StrategyProfile(
            name="compressed_focus",
            selected_analysts=["market", "news"],
            graph_mode="compressed",
            max_positions=9,
            max_position_weight=0.2,
            total_long_exposure=0.8,
            min_confidence=0.61,
            flat_context_probe_target_weight_floor=0.03,
            strong_flat_context_probe_target_weight_floor=0.04,
            probe_min_rebalance_weight_delta=0.004,
            enable_selective_hold_upgrade=True,
            selective_hold_upgrade_target_weight=0.03,
            enable_hold_pilot_positions=True,
            hold_pilot_target_weight=0.03,
            hold_pilot_probability_threshold=0.18,
            hold_pilot_expected_return_threshold=0.008,
            hold_pilot_confidence_relaxation=0.1,
            adaptive_universe=True,
            adaptive_universe_target_size=8,
            adaptive_universe_file="./assets/bootstrap_universe_us_largecap.txt",
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "profile.json"
            profile.write_json(path)
            runtime = _resolve_strategy_runtime(
                tickers=["NVDA", "MSFT", "AMD"],
                selected_analysts=["market", "social", "news"],
                fast_mode=False,
                strategy_profile_path=path,
            )

        self.assertEqual(runtime["selected_analysts"], ["market", "news"])
        self.assertEqual(runtime["graph_mode"], "compressed")
        self.assertEqual(runtime["fast_mode"], "compressed")
        self.assertEqual(runtime["allocator_config"].max_positions, 3)
        self.assertAlmostEqual(runtime["allocator_config"].max_position_weight, 0.2)
        self.assertAlmostEqual(runtime["allocator_config"].flat_context_probe_target_weight_floor, 0.03)
        self.assertAlmostEqual(runtime["allocator_config"].strong_flat_context_probe_target_weight_floor, 0.04)
        self.assertAlmostEqual(runtime["allocator_config"].probe_min_rebalance_weight_delta, 0.004)
        self.assertTrue(runtime["allocator_config"].enable_selective_hold_upgrade)
        self.assertAlmostEqual(runtime["allocator_config"].selective_hold_upgrade_target_weight, 0.03)
        self.assertTrue(runtime["allocator_config"].enable_hold_pilot_positions)
        self.assertAlmostEqual(runtime["allocator_config"].hold_pilot_target_weight, 0.03)
        self.assertAlmostEqual(runtime["allocator_config"].hold_pilot_probability_threshold, 0.18)
        self.assertAlmostEqual(runtime["allocator_config"].hold_pilot_expected_return_threshold, 0.008)
        self.assertAlmostEqual(runtime["allocator_config"].hold_pilot_confidence_relaxation, 0.1)
        self.assertTrue(runtime["adaptive_universe"])
        self.assertEqual(runtime["adaptive_universe_target_size"], 8)

    def test_select_champion_prefers_eligible_candidate(self):
        aggressive = StrategyCandidateEvaluation(
            profile=StrategyProfile(
                name="aggressive",
                selected_analysts=["market", "news"],
                graph_mode="full",
            ),
            train_metrics={"total_return": 0.2},
            validation_metrics={"total_return": -0.05},
            test_metrics={"total_return": -0.01},
            train_score=2.0,
            validation_score=1.5,
            test_score=0.2,
            eligible_for_promotion=False,
            promotion_blockers=["total_return<0.0"],
        )
        balanced = StrategyCandidateEvaluation(
            profile=StrategyProfile(
                name="balanced",
                selected_analysts=["market", "news"],
                graph_mode="compressed",
            ),
            train_metrics={"total_return": 0.08},
            validation_metrics={"total_return": 0.03},
            test_metrics={"total_return": 0.02},
            train_score=1.2,
            validation_score=1.1,
            test_score=0.9,
            eligible_for_promotion=True,
            promotion_blockers=[],
        )

        champion = select_champion_candidate([aggressive, balanced])

        self.assertIsNotNone(champion)
        self.assertEqual(champion.profile.name, "balanced")

    def test_select_champion_prefers_after_cost_excess_return_over_proxy_score(self):
        higher_proxy = StrategyCandidateEvaluation(
            profile=StrategyProfile(
                name="higher_proxy",
                selected_analysts=["market", "news"],
                graph_mode="full",
            ),
            train_metrics={"after_cost_total_return": 0.05},
            validation_metrics={
                "after_cost_total_return": 0.01,
                "after_cost_excess_total_return": -0.01,
                "sharpe": 0.9,
                "max_drawdown": 0.03,
            },
            test_metrics={
                "after_cost_total_return": 0.01,
                "after_cost_excess_total_return": -0.005,
                "sharpe": 0.4,
            },
            train_score=2.0,
            validation_score=3.0,
            test_score=2.5,
            eligible_for_promotion=True,
            promotion_blockers=[],
        )
        better_sample_out = StrategyCandidateEvaluation(
            profile=StrategyProfile(
                name="better_sample_out",
                selected_analysts=["market", "news"],
                graph_mode="compressed",
            ),
            train_metrics={"after_cost_total_return": 0.03},
            validation_metrics={
                "after_cost_total_return": 0.02,
                "after_cost_excess_total_return": 0.01,
                "sharpe": 0.5,
                "max_drawdown": 0.04,
            },
            test_metrics={
                "after_cost_total_return": 0.015,
                "after_cost_excess_total_return": 0.008,
                "sharpe": 0.3,
            },
            train_score=1.0,
            validation_score=1.5,
            test_score=1.2,
            eligible_for_promotion=True,
            promotion_blockers=[],
        )

        champion = select_champion_candidate([higher_proxy, better_sample_out])

        self.assertIsNotNone(champion)
        self.assertEqual(champion.profile.name, "better_sample_out")

    def test_evaluate_promotion_eligibility_requires_positive_after_cost_excess_return(self):
        eligible, blockers = evaluate_promotion_eligibility(
            {
                "completed_count": 5,
                "after_cost_total_return": 0.01,
                "after_cost_excess_total_return": -0.002,
                "sharpe": 0.2,
                "max_drawdown": 0.04,
                "fallback_ratio": 0.0,
                "days_with_trade_evidence": 3,
                "days_with_executions": 1,
                "trade_evidence_day_ratio": 0.6,
                "avg_gross_exposure_ratio": 0.25,
            }
        )

        self.assertFalse(eligible)
        self.assertIn("after_cost_excess_total_return<0.0", blockers)

    def test_evaluate_promotion_eligibility_blocks_excessive_turnover(self):
        eligible, blockers = evaluate_promotion_eligibility(
            {
                "completed_count": 5,
                "after_cost_total_return": 0.02,
                "after_cost_excess_total_return": 0.01,
                "sharpe": 0.4,
                "max_drawdown": 0.04,
                "fallback_ratio": 0.0,
                "days_with_trade_evidence": 3,
                "days_with_executions": 1,
                "trade_evidence_day_ratio": 0.6,
                "avg_gross_exposure_ratio": 0.25,
                "avg_daily_turnover_ratio": 0.4,
            }
        )

        self.assertFalse(eligible)
        self.assertIn("avg_daily_turnover_ratio>0.25", blockers)

    def test_evaluate_promotion_eligibility_blocks_negative_stressed_return_when_available(self):
        eligible, blockers = evaluate_promotion_eligibility(
            {
                "completed_count": 5,
                "after_cost_total_return": 0.02,
                "after_cost_excess_total_return": 0.01,
                "stressed_after_cost_excess_total_return": -0.001,
                "sharpe": 0.4,
                "max_drawdown": 0.04,
                "fallback_ratio": 0.0,
                "days_with_trade_evidence": 3,
                "days_with_executions": 1,
                "trade_evidence_day_ratio": 0.6,
                "avg_gross_exposure_ratio": 0.25,
            },
            min_stressed_excess_total_return=0.0,
        )

        self.assertFalse(eligible)
        self.assertIn("stressed_after_cost_excess_total_return<0.0", blockers)

    def test_evaluate_promotion_eligibility_blocks_high_false_breakout_rate_when_available(self):
        eligible, blockers = evaluate_promotion_eligibility(
            {
                "completed_count": 5,
                "after_cost_total_return": 0.02,
                "after_cost_excess_total_return": 0.01,
                "false_breakout_rate": 0.41,
                "sharpe": 0.4,
                "max_drawdown": 0.04,
                "fallback_ratio": 0.0,
                "days_with_trade_evidence": 3,
                "days_with_executions": 1,
                "trade_evidence_day_ratio": 0.6,
                "avg_gross_exposure_ratio": 0.25,
            },
            max_false_breakout_rate=0.35,
        )

        self.assertFalse(eligible)
        self.assertIn("false_breakout_rate>0.35", blockers)

    def test_evaluate_promotion_eligibility_blocks_cash_like_candidates(self):
        eligible, blockers = evaluate_promotion_eligibility(
            {
                "completed_count": 5,
                "after_cost_total_return": 0.01,
                "after_cost_excess_total_return": 0.01,
                "sharpe": 0.2,
                "max_drawdown": 0.01,
                "fallback_ratio": 0.0,
                "days_with_trade_evidence": 0,
                "days_with_executions": 0,
                "trade_evidence_day_ratio": 0.0,
                "avg_gross_exposure_ratio": 0.0,
            }
        )

        self.assertFalse(eligible)
        self.assertIn("days_with_trade_evidence<2", blockers)
        self.assertIn("avg_gross_exposure_ratio<0.1", blockers)

    def test_summarize_batch_metrics_includes_stressed_and_false_breakout_metrics(self):
        metrics = summarize_batch_metrics(
            {
                "completed_count": 5,
                "after_cost_performance": {
                    "total_return": 0.02,
                    "excess_total_return": 0.01,
                    "sharpe": 0.4,
                    "max_drawdown": -0.03,
                },
                "cost_stress_summary": {
                    "performance": {
                        "excess_total_return": -0.002,
                    }
                },
                "turnover_summary": {
                    "avg_daily_turnover_ratio": 0.05,
                    "max_daily_turnover_ratio": 0.08,
                },
                "trade_activity": {
                    "days_with_trade_evidence": 3,
                    "days_with_executions": 2,
                    "trade_evidence_day_ratio": 0.6,
                    "execution_day_ratio": 0.4,
                    "avg_gross_exposure_ratio": 0.25,
                    "max_gross_exposure_ratio": 0.3,
                },
                "learning_runtime": {
                    "refresh": {
                        "recent_online_metrics": {
                            "false_breakout_rate": 0.22,
                        }
                    }
                },
            }
        )

        self.assertAlmostEqual(metrics["stressed_after_cost_excess_total_return"], -0.002)
        self.assertAlmostEqual(metrics["false_breakout_rate"], 0.22)

    def test_summarize_batch_metrics_exposes_after_cost_excess_and_activity_metrics(self):
        metrics = summarize_batch_metrics(
            {
                "completed_count": 5,
                "error_count": 0,
                "total_primary_signal_count": 4,
                "total_fallback_signal_count": 1,
                "performance": {
                    "total_return": 0.012,
                    "excess_total_return": 0.007,
                    "sharpe": 0.6,
                    "max_drawdown": -0.03,
                },
                "trade_activity": {
                    "has_trade_evidence": True,
                    "days_with_trade_evidence": 3,
                    "days_with_executions": 2,
                    "trade_evidence_day_ratio": 0.6,
                    "avg_gross_exposure_ratio": 0.22,
                    "max_gross_exposure_ratio": 0.35,
                },
            }
        )

        self.assertEqual(metrics["after_cost_total_return"], 0.012)
        self.assertEqual(metrics["after_cost_excess_total_return"], 0.007)
        self.assertEqual(metrics["fallback_ratio"], 0.2)
        self.assertEqual(metrics["days_with_trade_evidence"], 3.0)
        self.assertEqual(metrics["days_with_executions"], 2.0)
        self.assertEqual(metrics["avg_gross_exposure_ratio"], 0.22)

    def test_select_champion_prefers_candidates_with_real_trade_activity_when_all_are_ineligible(self):
        cash_like = StrategyCandidateEvaluation(
            profile=StrategyProfile(
                name="cash_like",
                selected_analysts=["market", "news"],
                graph_mode="compressed",
            ),
            train_metrics={"after_cost_total_return": 0.02},
            validation_metrics={
                "after_cost_total_return": 0.01,
                "after_cost_excess_total_return": 0.02,
                "sharpe": 0.3,
                "max_drawdown": 0.0,
                "days_with_trade_evidence": 0,
                "days_with_executions": 0,
                "trade_evidence_day_ratio": 0.0,
                "avg_gross_exposure_ratio": 0.0,
                "has_trade_evidence": 0.0,
            },
            test_metrics={"after_cost_total_return": 0.0},
            train_score=1.0,
            validation_score=2.0,
            test_score=0.5,
            eligible_for_promotion=False,
            promotion_blockers=["days_with_trade_evidence<2"],
        )
        active_but_ineligible = StrategyCandidateEvaluation(
            profile=StrategyProfile(
                name="active_but_ineligible",
                selected_analysts=["market", "news"],
                graph_mode="compressed",
            ),
            train_metrics={"after_cost_total_return": 0.01},
            validation_metrics={
                "after_cost_total_return": -0.01,
                "after_cost_excess_total_return": -0.005,
                "sharpe": -0.2,
                "max_drawdown": 0.03,
                "days_with_trade_evidence": 3,
                "days_with_executions": 1,
                "trade_evidence_day_ratio": 0.6,
                "avg_gross_exposure_ratio": 0.25,
                "has_trade_evidence": 1.0,
            },
            test_metrics={"after_cost_total_return": -0.01},
            train_score=0.8,
            validation_score=0.4,
            test_score=0.1,
            eligible_for_promotion=False,
            promotion_blockers=["after_cost_total_return<0.0"],
        )

        champion = select_champion_candidate([cash_like, active_but_ineligible])

        self.assertIsNotNone(champion)
        self.assertEqual(champion.profile.name, "active_but_ineligible")


class AutoOptimizerTests(unittest.TestCase):
    def test_auto_optimizer_promotes_validation_winner(self):
        def fake_batch_summary(candidate_name: str, stage: str) -> dict:
            defaults = {
                "completed_count": 5,
                "error_count": 0,
                "total_primary_signal_count": 5,
                "total_fallback_signal_count": 0,
                "trade_activity": {
                    "has_trade_evidence": True,
                    "days_with_trade_evidence": 3,
                    "days_with_executions": 1,
                    "trade_evidence_day_ratio": 0.6,
                    "avg_gross_exposure_ratio": 0.25,
                    "max_gross_exposure_ratio": 0.35,
                },
            }
            profiles = {
                "balanced_full": {
                    "train": {"total_return": 0.09, "sharpe": 1.0, "max_drawdown": -0.08},
                    "validation": {"total_return": -0.02, "sharpe": -0.1, "max_drawdown": -0.11},
                    "test": {"total_return": 0.01, "sharpe": 0.2, "max_drawdown": -0.09},
                },
                "compressed_balanced": {
                    "train": {"total_return": 0.06, "sharpe": 0.9, "max_drawdown": -0.05},
                    "validation": {"total_return": 0.03, "sharpe": 0.8, "max_drawdown": -0.04},
                    "test": {"total_return": 0.02, "sharpe": 0.6, "max_drawdown": -0.05},
                },
                "minimal_defensive": {
                    "train": {"total_return": 0.04, "sharpe": 0.7, "max_drawdown": -0.03},
                    "validation": {"total_return": 0.01, "sharpe": 0.3, "max_drawdown": -0.02},
                    "test": {"total_return": 0.01, "sharpe": 0.2, "max_drawdown": -0.02},
                },
                "pm_context_adaptive": {
                    "train": {"total_return": 0.05, "sharpe": 0.75, "max_drawdown": -0.03},
                    "validation": {"total_return": 0.025, "sharpe": 0.55, "max_drawdown": -0.03},
                    "test": {"total_return": 0.015, "sharpe": 0.35, "max_drawdown": -0.03},
                },
            }
            performance = profiles[candidate_name][stage]
            return {
                **defaults,
                "performance": performance,
            }

        def fake_run_paper_batch(**kwargs):
            output_dir = Path(kwargs["output_dir"])
            candidate_name = kwargs["strategy_profile"].name
            stage = output_dir.name
            return {
                "summary": fake_batch_summary(candidate_name, stage),
                "summary_path": str(output_dir / "batch_summary.json"),
                "output_dir": str(output_dir),
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            promote_path = Path(temp_dir) / "promoted.json"
            with patch("tradingagents.dataflows.HistoricalDataProvider"), patch(
                "cli.paper_ops._collect_batch_trade_dates",
                return_value=[
                    "2026-03-01",
                    "2026-03-02",
                    "2026-03-03",
                    "2026-03-04",
                    "2026-03-05",
                    "2026-03-06",
                    "2026-03-07",
                ],
            ), patch("cli.paper_ops.run_paper_batch", side_effect=fake_run_paper_batch):
                result = run_auto_strategy_optimization(
                    tickers=["NVDA", "MSFT"],
                    selected_analysts=["market", "news", "fundamentals"],
                    start_date="2026-03-01",
                    end_date="2026-03-31",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "optimizer",
                    per_ticker_timeout_seconds=30,
                    signal_max_concurrency=2,
                    pipeline_prefetch_workers=1,
                    train_size=3,
                    validation_size=2,
                    test_size=1,
                    step_size=2,
                    promote_path=promote_path,
                )
                self.assertTrue(Path(result["report_path"]).exists())
                self.assertTrue(
                    str(result["champion_strategy_profile_path"]).endswith(
                        "champion_strategy_profile.json"
                    )
                )
                self.assertIsNone(result["promoted_strategy_profile_path"])
                self.assertEqual(
                    result["report"]["champion"]["profile"]["name"],
                    "compressed_balanced",
                )
                self.assertIn("champion_selection", result["report"])
                self.assertFalse(result["report"]["champion_selection"]["used_mainline_ready_pool"])
                self.assertIn("champion_mainline_readiness", result["report"])
                self.assertFalse(
                    result["report"]["champion_mainline_readiness"]["ready_for_mainline_promotion"]
                )
                self.assertIn(
                    "days_with_executions<12",
                    result["report"]["champion_mainline_readiness"]["gate"]["blockers"],
                )
                compressed_payload = next(
                    item
                    for item in result["report"]["candidates"]
                    if item["profile"]["name"] == "compressed_balanced"
                )
                self.assertIn("mainline_readiness", compressed_payload)
                self.assertFalse(
                    compressed_payload["mainline_readiness"]["ready_for_mainline_promotion"]
                )
                self.assertEqual(result["report"]["mainline_ready_candidate_count"], 0)
                self.assertEqual(result["report"]["mainline_ready_candidate_names"], [])
                self.assertTrue(result["report"]["champion_selection"]["promotion_blocked_by_mainline_gate"])
                self.assertFalse(result["report"]["promotion_performed"])

    def test_auto_optimizer_reports_mainline_ready_candidate_when_thresholds_are_met(self):
        def fake_batch_summary(candidate_name: str, stage: str) -> dict:
            defaults = {
                "completed_count": 5,
                "error_count": 0,
                "total_primary_signal_count": 5,
                "total_fallback_signal_count": 0,
                "turnover_summary": {
                    "avg_daily_turnover_ratio": 0.12,
                    "max_daily_turnover_ratio": 0.18,
                },
                "cost_stress_summary": {
                    "performance": {
                        "excess_total_return": 0.01,
                    }
                },
                "trade_activity": {
                    "has_trade_evidence": True,
                    "days_with_trade_evidence": 14,
                    "days_with_executions": 12,
                    "trade_evidence_day_ratio": 0.8,
                    "avg_gross_exposure_ratio": 0.12,
                    "max_gross_exposure_ratio": 0.2,
                },
                "learning_runtime": {
                    "refresh": {
                        "recent_online_metrics": {
                            "false_breakout_rate": 0.2,
                        }
                    }
                },
            }
            profiles = {
                "balanced_full": {
                    "train": {"total_return": 0.09, "excess_total_return": 0.08, "sharpe": 1.0, "max_drawdown": -0.08},
                    "validation": {"total_return": 0.01, "excess_total_return": 0.005, "sharpe": 0.2, "max_drawdown": -0.11},
                    "test": {"total_return": 0.01, "excess_total_return": 0.005, "sharpe": 0.2, "max_drawdown": -0.09},
                },
                "compressed_balanced": {
                    "train": {"total_return": 0.06, "excess_total_return": 0.04, "sharpe": 0.9, "max_drawdown": -0.05},
                    "validation": {"total_return": 0.03, "excess_total_return": 0.02, "sharpe": 0.8, "max_drawdown": -0.04},
                    "test": {"total_return": 0.02, "excess_total_return": 0.015, "sharpe": 0.6, "max_drawdown": -0.05},
                },
                "minimal_defensive": {
                    "train": {"total_return": 0.04, "excess_total_return": 0.03, "sharpe": 0.7, "max_drawdown": -0.03},
                    "validation": {"total_return": 0.01, "excess_total_return": 0.005, "sharpe": 0.3, "max_drawdown": -0.02},
                    "test": {"total_return": 0.01, "excess_total_return": 0.005, "sharpe": 0.2, "max_drawdown": -0.02},
                },
                "pm_context_adaptive": {
                    "train": {"total_return": 0.05, "excess_total_return": 0.03, "sharpe": 0.75, "max_drawdown": -0.03},
                    "validation": {"total_return": 0.025, "excess_total_return": 0.015, "sharpe": 0.55, "max_drawdown": -0.03},
                    "test": {"total_return": 0.015, "excess_total_return": 0.01, "sharpe": 0.35, "max_drawdown": -0.03},
                },
            }
            return {**defaults, "performance": profiles[candidate_name][stage]}

        def fake_run_paper_batch(**kwargs):
            output_dir = Path(kwargs["output_dir"])
            candidate_name = kwargs["strategy_profile"].name
            stage = output_dir.name
            return {
                "summary": fake_batch_summary(candidate_name, stage),
                "summary_path": str(output_dir / "batch_summary.json"),
                "output_dir": str(output_dir),
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("tradingagents.dataflows.HistoricalDataProvider"), patch(
                "cli.paper_ops._collect_batch_trade_dates",
                return_value=[
                    "2026-03-01",
                    "2026-03-02",
                    "2026-03-03",
                    "2026-03-04",
                    "2026-03-05",
                    "2026-03-06",
                    "2026-03-07",
                ],
            ), patch("cli.paper_ops.run_paper_batch", side_effect=fake_run_paper_batch):
                result = run_auto_strategy_optimization(
                    tickers=["NVDA", "MSFT"],
                    selected_analysts=["market", "news", "fundamentals"],
                    start_date="2026-03-01",
                    end_date="2026-03-31",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "optimizer",
                    per_ticker_timeout_seconds=30,
                    signal_max_concurrency=2,
                    pipeline_prefetch_workers=1,
                    train_size=3,
                    validation_size=2,
                    test_size=1,
                    step_size=2,
                )

                self.assertTrue(result["report"]["champion_selection"]["used_mainline_ready_pool"])
                self.assertTrue(result["report"]["champion_mainline_readiness"]["ready_for_mainline_promotion"])
                self.assertGreaterEqual(result["report"]["mainline_ready_candidate_count"], 1)
                self.assertIn("compressed_balanced", result["report"]["mainline_ready_candidate_names"])


    def test_auto_optimizer_prefers_mainline_ready_candidate_over_higher_scoring_non_ready_candidate(self):
        def fake_batch_summary(candidate_name: str, stage: str) -> dict:
            common = {
                "completed_count": 5,
                "error_count": 0,
                "total_primary_signal_count": 5,
                "total_fallback_signal_count": 0,
            }
            profiles = {
                "balanced_full": {
                    "turnover_summary": {"avg_daily_turnover_ratio": 0.10, "max_daily_turnover_ratio": 0.15},
                    "cost_stress_summary": {"performance": {"excess_total_return": 0.01}},
                    "trade_activity": {
                        "has_trade_evidence": True,
                        "days_with_trade_evidence": 14,
                        "days_with_executions": 12,
                        "trade_evidence_day_ratio": 0.8,
                        "avg_gross_exposure_ratio": 0.12,
                        "max_gross_exposure_ratio": 0.2,
                    },
                    "learning_runtime": {"refresh": {"recent_online_metrics": {"false_breakout_rate": 0.20}}},
                    "train": {"total_return": 0.04, "excess_total_return": 0.03, "sharpe": 0.5, "max_drawdown": -0.04},
                    "validation": {"total_return": 0.02, "excess_total_return": 0.01, "sharpe": 0.4, "max_drawdown": -0.04},
                    "test": {"total_return": 0.01, "excess_total_return": 0.008, "sharpe": 0.3, "max_drawdown": -0.03},
                },
                "compressed_balanced": {
                    "turnover_summary": {"avg_daily_turnover_ratio": 0.08, "max_daily_turnover_ratio": 0.12},
                    "cost_stress_summary": {"performance": {"excess_total_return": 0.02}},
                    "trade_activity": {
                        "has_trade_evidence": True,
                        "days_with_trade_evidence": 10,
                        "days_with_executions": 6,
                        "trade_evidence_day_ratio": 0.7,
                        "avg_gross_exposure_ratio": 0.16,
                        "max_gross_exposure_ratio": 0.24,
                    },
                    "learning_runtime": {"refresh": {"recent_online_metrics": {"false_breakout_rate": 0.18}}},
                    "train": {"total_return": 0.08, "excess_total_return": 0.06, "sharpe": 0.9, "max_drawdown": -0.05},
                    "validation": {"total_return": 0.05, "excess_total_return": 0.04, "sharpe": 0.9, "max_drawdown": -0.03},
                    "test": {"total_return": 0.03, "excess_total_return": 0.02, "sharpe": 0.6, "max_drawdown": -0.04},
                },
                "minimal_defensive": {
                    "turnover_summary": {"avg_daily_turnover_ratio": 0.10, "max_daily_turnover_ratio": 0.14},
                    "cost_stress_summary": {"performance": {"excess_total_return": 0.01}},
                    "trade_activity": {
                        "has_trade_evidence": True,
                        "days_with_trade_evidence": 12,
                        "days_with_executions": 12,
                        "trade_evidence_day_ratio": 0.8,
                        "avg_gross_exposure_ratio": 0.11,
                        "max_gross_exposure_ratio": 0.18,
                    },
                    "learning_runtime": {"refresh": {"recent_online_metrics": {"false_breakout_rate": 0.22}}},
                    "train": {"total_return": 0.03, "excess_total_return": 0.02, "sharpe": 0.4, "max_drawdown": -0.03},
                    "validation": {"total_return": 0.015, "excess_total_return": 0.01, "sharpe": 0.3, "max_drawdown": -0.02},
                    "test": {"total_return": 0.01, "excess_total_return": 0.008, "sharpe": 0.2, "max_drawdown": -0.02},
                },
                "pm_context_adaptive": {
                    "turnover_summary": {"avg_daily_turnover_ratio": 0.11, "max_daily_turnover_ratio": 0.16},
                    "cost_stress_summary": {"performance": {"excess_total_return": 0.01}},
                    "trade_activity": {
                        "has_trade_evidence": True,
                        "days_with_trade_evidence": 12,
                        "days_with_executions": 12,
                        "trade_evidence_day_ratio": 0.8,
                        "avg_gross_exposure_ratio": 0.10,
                        "max_gross_exposure_ratio": 0.17,
                    },
                    "learning_runtime": {"refresh": {"recent_online_metrics": {"false_breakout_rate": 0.25}}},
                    "train": {"total_return": 0.025, "excess_total_return": 0.02, "sharpe": 0.35, "max_drawdown": -0.03},
                    "validation": {"total_return": 0.014, "excess_total_return": 0.01, "sharpe": 0.3, "max_drawdown": -0.02},
                    "test": {"total_return": 0.009, "excess_total_return": 0.007, "sharpe": 0.2, "max_drawdown": -0.02},
                },
            }
            profile = profiles[candidate_name]
            payload = {**common, **{k: v for k, v in profile.items() if k in {"turnover_summary", "cost_stress_summary", "trade_activity", "learning_runtime"}}}
            payload["performance"] = profile[stage]
            return payload

        def fake_run_paper_batch(**kwargs):
            output_dir = Path(kwargs["output_dir"])
            candidate_name = kwargs["strategy_profile"].name
            stage = output_dir.name
            return {
                "summary": fake_batch_summary(candidate_name, stage),
                "summary_path": str(output_dir / "batch_summary.json"),
                "output_dir": str(output_dir),
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("tradingagents.dataflows.HistoricalDataProvider"), patch(
                "cli.paper_ops._collect_batch_trade_dates",
                return_value=[
                    "2026-03-01",
                    "2026-03-02",
                    "2026-03-03",
                    "2026-03-04",
                    "2026-03-05",
                    "2026-03-06",
                    "2026-03-07",
                ],
            ), patch("cli.paper_ops.run_paper_batch", side_effect=fake_run_paper_batch):
                result = run_auto_strategy_optimization(
                    tickers=["NVDA", "MSFT"],
                    selected_analysts=["market", "news", "fundamentals"],
                    start_date="2026-03-01",
                    end_date="2026-03-31",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "optimizer",
                    per_ticker_timeout_seconds=30,
                    signal_max_concurrency=2,
                    pipeline_prefetch_workers=1,
                    train_size=3,
                    validation_size=2,
                    test_size=1,
                    step_size=2,
                )

                self.assertTrue(result["report"]["champion_selection"]["used_mainline_ready_pool"])
                self.assertIn("balanced_full", result["report"]["mainline_ready_candidate_names"])
                self.assertEqual(
                    result["report"]["champion"]["profile"]["name"],
                    "balanced_full",
                )
                self.assertTrue(result["report"]["champion_mainline_readiness"]["ready_for_mainline_promotion"])


    def test_auto_optimizer_writes_promoted_profile_when_champion_is_mainline_ready(self):
        def fake_batch_summary(candidate_name: str, stage: str) -> dict:
            defaults = {
                "completed_count": 5,
                "error_count": 0,
                "total_primary_signal_count": 5,
                "total_fallback_signal_count": 0,
                "turnover_summary": {
                    "avg_daily_turnover_ratio": 0.12,
                    "max_daily_turnover_ratio": 0.18,
                },
                "cost_stress_summary": {
                    "performance": {
                        "excess_total_return": 0.01,
                    }
                },
                "trade_activity": {
                    "has_trade_evidence": True,
                    "days_with_trade_evidence": 14,
                    "days_with_executions": 12,
                    "trade_evidence_day_ratio": 0.8,
                    "avg_gross_exposure_ratio": 0.12,
                    "max_gross_exposure_ratio": 0.2,
                },
                "learning_runtime": {
                    "refresh": {
                        "recent_online_metrics": {
                            "false_breakout_rate": 0.2,
                        }
                    }
                },
            }
            profiles = {
                "balanced_full": {
                    "train": {"total_return": 0.09, "excess_total_return": 0.08, "sharpe": 1.0, "max_drawdown": -0.08},
                    "validation": {"total_return": 0.01, "excess_total_return": 0.005, "sharpe": 0.2, "max_drawdown": -0.11},
                    "test": {"total_return": 0.01, "excess_total_return": 0.005, "sharpe": 0.2, "max_drawdown": -0.09},
                },
                "compressed_balanced": {
                    "train": {"total_return": 0.06, "excess_total_return": 0.04, "sharpe": 0.9, "max_drawdown": -0.05},
                    "validation": {"total_return": 0.03, "excess_total_return": 0.02, "sharpe": 0.8, "max_drawdown": -0.04},
                    "test": {"total_return": 0.02, "excess_total_return": 0.015, "sharpe": 0.6, "max_drawdown": -0.05},
                },
                "minimal_defensive": {
                    "train": {"total_return": 0.04, "excess_total_return": 0.03, "sharpe": 0.7, "max_drawdown": -0.03},
                    "validation": {"total_return": 0.01, "excess_total_return": 0.005, "sharpe": 0.3, "max_drawdown": -0.02},
                    "test": {"total_return": 0.01, "excess_total_return": 0.005, "sharpe": 0.2, "max_drawdown": -0.02},
                },
                "pm_context_adaptive": {
                    "train": {"total_return": 0.05, "excess_total_return": 0.03, "sharpe": 0.75, "max_drawdown": -0.03},
                    "validation": {"total_return": 0.025, "excess_total_return": 0.015, "sharpe": 0.55, "max_drawdown": -0.03},
                    "test": {"total_return": 0.015, "excess_total_return": 0.01, "sharpe": 0.35, "max_drawdown": -0.03},
                },
            }
            return {**defaults, "performance": profiles[candidate_name][stage]}

        def fake_run_paper_batch(**kwargs):
            output_dir = Path(kwargs["output_dir"])
            candidate_name = kwargs["strategy_profile"].name
            stage = output_dir.name
            return {
                "summary": fake_batch_summary(candidate_name, stage),
                "summary_path": str(output_dir / "batch_summary.json"),
                "output_dir": str(output_dir),
            }

        with tempfile.TemporaryDirectory() as temp_dir:
            promote_path = Path(temp_dir) / "promoted.json"
            with patch("tradingagents.dataflows.HistoricalDataProvider"), patch(
                "cli.paper_ops._collect_batch_trade_dates",
                return_value=[
                    "2026-03-01",
                    "2026-03-02",
                    "2026-03-03",
                    "2026-03-04",
                    "2026-03-05",
                    "2026-03-06",
                    "2026-03-07",
                ],
            ), patch("cli.paper_ops.run_paper_batch", side_effect=fake_run_paper_batch):
                result = run_auto_strategy_optimization(
                    tickers=["NVDA", "MSFT"],
                    selected_analysts=["market", "news", "fundamentals"],
                    start_date="2026-03-01",
                    end_date="2026-03-31",
                    starting_cash=100000.0,
                    output_dir=Path(temp_dir) / "optimizer",
                    per_ticker_timeout_seconds=30,
                    signal_max_concurrency=2,
                    pipeline_prefetch_workers=1,
                    train_size=3,
                    validation_size=2,
                    test_size=1,
                    step_size=2,
                    promote_path=promote_path,
                )

                self.assertTrue(result["report"]["champion_mainline_readiness"]["ready_for_mainline_promotion"])
                self.assertTrue(result["report"]["promotion_performed"])
                self.assertTrue(Path(result["promoted_strategy_profile_path"]).exists())



if __name__ == "__main__":
    unittest.main()
