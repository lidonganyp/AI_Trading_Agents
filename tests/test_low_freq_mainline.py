import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cli.paper_ops import build_low_freq_product_mainline, build_ops_status


class LowFreqMainlineTests(unittest.TestCase):
    def test_build_low_freq_product_mainline_writes_canonical_lane_and_ops_state(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "scripts").mkdir(parents=True, exist_ok=True)
            (root / "profiles").mkdir(parents=True, exist_ok=True)
            (root / "paper_runs" / "product").mkdir(parents=True, exist_ok=True)
            (root / "results" / "autonomy").mkdir(parents=True, exist_ok=True)

            base_ops_env_path = root / "scripts" / "ops_low_freq_commercial_v2.env"
            base_ops_env_path.write_text(
                "\n".join(
                    [
                        'PRODUCT_NAME="low_freq_commercial_core5_v2"',
                        'TICKERS="AMD,AAPL,JPM,LLY,XOM"',
                        'REGRESSION_TICKERS="AMD,AAPL,JPM,LLY"',
                        'ANALYSTS="market,news,fundamentals"',
                        'OPENAI_TEMPERATURE="0"',
                        'OPENAI_TOP_P="1"',
                        'OPENAI_SEED="7"',
                        'TRADINGAGENTS_ADAPTIVE_UNIVERSE_EXCLUDED_FILE="./assets/adaptive_excluded_external_candidates.txt"',
                        'RECENT_DAYS="30"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (root / "scripts" / "shadow_sample.env").write_text(
                'OUTPUT_DIR="./shadow_runs/product"\n',
                encoding="utf-8",
            )

            profile_path = root / "profiles" / "low_freq_commercial_core5_v4.json"
            profile_path.write_text(
                json.dumps(
                    {
                        "name": "low_freq_commercial_core5_v4",
                        "selected_analysts": ["market", "news", "fundamentals"],
                        "graph_mode": "minimal",
                        "adaptive_universe": True,
                        "adaptive_universe_file": "assets/bootstrap_universe_us_largecap.txt",
                        "adaptive_universe_target_size": 9,
                        "enable_buyish_confidence_relief": False,
                        "enable_hold_pilot_positions": False,
                        "enable_native_long_quality_tier_veto": True,
                        "enable_native_long_quality_veto": True,
                        "enable_selective_hold_upgrade": True,
                        "enable_selective_source_long_promotion": True,
                        "enable_single_name_short_probe": False,
                        "flat_context_probe_target_weight_floor": 0.02,
                        "max_position_weight": 0.12,
                        "max_positions": 8,
                        "max_short_positions": 1,
                        "max_short_probe_weight": 0.02,
                        "min_confidence": 0.66,
                        "min_rebalance_weight_delta": 0.01,
                        "native_long_quality_veto_long_expected_return_max": 0.012,
                        "native_long_quality_veto_long_h10_expected_return_max": 0.012,
                        "native_long_quality_veto_prediction_expected_return_max": 0.02,
                        "native_long_quality_veto_prediction_probability_max": 0.25,
                        "native_long_quality_veto_flat_long_probability_max": 0.3,
                        "native_long_quality_veto_flat_probability_edge_max": 0.03,
                        "native_long_quality_veto_flat_expected_return_edge_max": 0.03,
                        "native_long_quality_veto_flat_short_h10_edge_max": 0.045,
                        "native_long_quality_veto_short_h10_expected_return_max": 0.012,
                        "notes": "v4",
                        "selective_hold_upgrade_target_weight": 0.04,
                        "selective_source_long_promotion_target_weight": 0.04,
                        "short_probe_confidence_floor": 0.65,
                        "short_probe_expected_return_threshold": 0.03,
                        "short_probe_min_net_edge": 0.006,
                        "short_probe_probability_threshold": 0.8,
                        "source": "commercial_product_autonomy_v4",
                        "strong_flat_context_probe_target_weight_floor": 0.025,
                        "total_long_exposure": 0.6,
                        "total_short_exposure": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            batch_summary_path = root / "paper_runs" / "product" / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "completed_count": 32,
                        "after_cost_performance": {
                            "total_return": 0.0015328310490416719,
                            "excess_total_return": 0.0011,
                            "sharpe": 0.8984774016141652,
                            "max_drawdown": -0.02,
                        },
                        "cost_stress_summary": {
                            "performance": {
                                "excess_total_return": 0.0004,
                            }
                        },
                        "turnover_summary": {
                            "avg_daily_turnover_ratio": 0.058283,
                            "max_daily_turnover_ratio": 0.167403,
                        },
                        "trade_activity": {
                            "days_with_trade_evidence": 20,
                            "days_with_executions": 16,
                            "trade_evidence_day_ratio": 1.0,
                            "avg_gross_exposure_ratio": 0.107008,
                            "max_gross_exposure_ratio": 0.189425,
                        },
                        "learning_runtime": {
                            "refresh": {
                                "recent_online_metrics": {
                                    "false_breakout_rate": 0.18,
                                }
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            comparison_report_path = root / "results" / "autonomy" / "comparison.json"
            comparison_report_path.write_text(
                json.dumps(
                    {
                        "best_research_candidate": "v4_clean",
                        "eligible_candidates": ["v4_clean"],
                        "ranking": ["v4_clean"],
                        "results": [
                            {
                                "label": "v4_clean",
                                "eligible_for_promotion": True,
                                "promotion_blockers": [],
                                "score": 30.458815,
                                "profile_path": str(profile_path),
                                "summary_path": str(batch_summary_path),
                                "headline": {
                                    "avg_gross_exposure_ratio": 0.107008,
                                    "sharpe": 0.898477,
                                    "total_return": 0.001533,
                                },
                                "metrics": {
                                    "avg_daily_turnover_ratio": 0.058283,
                                    "avg_gross_exposure_ratio": 0.107008,
                                    "days_with_executions": 16,
                                    "fallback_signal_count": 28,
                                    "max_daily_turnover_ratio": 0.167403,
                                    "max_gross_exposure_ratio": 0.189425,
                                    "primary_signal_count": 178,
                                    "sharpe": 0.8984774016141652,
                                    "total_return": 0.0015328310490416719,
                                    "trade_evidence_day_ratio": 1.0,
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            promoted_profile_output_path = root / "profiles" / "low_freq_commercial_mainline.json"
            ops_env_output_path = root / "scripts" / "ops_low_freq_commercial_mainline.env"
            product_controls_output_path = root / "scripts" / "ops_low_freq_product_mainline_controls.json"
            output_dir = root / "results" / "mainline" / "low_freq_product"

            with patch("cli.paper_ops._repo_root", return_value=root):
                result = build_low_freq_product_mainline(
                    comparison_report_path=comparison_report_path,
                    output_dir=output_dir,
                    base_ops_env_path=base_ops_env_path,
                    ops_env_output_path=ops_env_output_path,
                    promoted_profile_output_path=promoted_profile_output_path,
                    product_controls_output_path=product_controls_output_path,
                )

            self.assertEqual(result["current_phase"], "shadow_ready")
            self.assertTrue(result["eligible_for_promotion"])
            self.assertTrue(result["selected_candidate_comparison_mainline_ready"])
            self.assertEqual(result["mainline_ready_candidate_labels"], [])
            self.assertTrue(result["mainline_objective_gate"]["passed"])
            self.assertTrue(promoted_profile_output_path.exists())
            self.assertTrue(ops_env_output_path.exists())
            self.assertTrue(product_controls_output_path.exists())

            promoted_profile = json.loads(promoted_profile_output_path.read_text(encoding="utf-8"))
            self.assertTrue(promoted_profile["enable_hold_pilot_positions"])
            self.assertTrue(promoted_profile["enable_buyish_confidence_relief"])
            self.assertEqual(promoted_profile["max_positions"], 9)
            self.assertAlmostEqual(promoted_profile["total_long_exposure"], 0.65)
            self.assertAlmostEqual(promoted_profile["min_confidence"], 0.64)
            self.assertAlmostEqual(promoted_profile["min_rebalance_weight_delta"], 0.008)
            self.assertAlmostEqual(promoted_profile["probe_min_rebalance_weight_delta"], 0.004)

            env_text = ops_env_output_path.read_text(encoding="utf-8")
            self.assertIn('SHADOW_SIGNAL_MODE="hybrid"', env_text)
            self.assertIn('TRADINGAGENTS_STRATEGY_PROFILE_PATH="./profiles/low_freq_commercial_mainline.json"', env_text)
            self.assertIn('LOW_FREQ_MAINLINE_STATE_PATH="./results/mainline/low_freq_product/low_freq_product_mainline_state.json"', env_text)

            controls = json.loads(product_controls_output_path.read_text(encoding="utf-8"))
            self.assertEqual(controls["product_name"], "low_freq_commercial_core5_v4")
            self.assertEqual(controls["strategy_governance"]["current_phase"], "shadow_ready")
            self.assertFalse(controls["strategy_governance"]["autonomous_order_submission_allowed"])
            self.assertEqual(
                controls["strategy_governance"]["mainline_objective"]["primary_goal"],
                "bounded_higher_frequency_positive_after_cost_returns",
            )
            self.assertEqual(
                controls["strategy_governance"]["mainline_objective"]["max_avg_daily_turnover_ratio"],
                0.25,
            )
            self.assertEqual(
                controls["strategy_governance"]["mainline_objective"]["max_false_breakout_rate"],
                0.35,
            )
            self.assertEqual(
                controls["strategy_governance"]["mainline_objective"]["min_days_with_executions"],
                16,
            )
            self.assertAlmostEqual(
                controls["strategy_governance"]["mainline_objective"]["min_avg_gross_exposure_ratio"],
                0.107008,
            )
            self.assertTrue(controls["strategy_governance"]["mainline_objective_gate"]["passed"])
            self.assertEqual(
                controls["strategy_governance"]["mainline_ready_candidate_labels"],
                [],
            )
            self.assertTrue(
                controls["strategy_governance"]["selected_candidate_comparison_mainline_ready"]
            )
            self.assertIn(
                "finer_probe_rebalance_overlay",
                controls["strategy_governance"]["applied_overlays"],
            )

            with patch.dict(
                os.environ,
                {"OPS_ENV_PATH": str(ops_env_output_path)},
                clear=False,
            ), patch("cli.paper_ops._repo_root", return_value=root), patch(
                "cli.paper_ops.build_learning_monitor_payload",
                return_value={"online_metrics": {}, "alerts": []},
            ):
                ops_status = build_ops_status(repo_root=root)

            self.assertEqual(ops_status["mainline"]["status"], "ok")
            self.assertEqual(ops_status["mainline"]["current_phase"], "shadow_ready")
            self.assertTrue(ops_status["mainline"]["eligible_for_promotion"])
            self.assertTrue(ops_status["mainline"]["mainline_objective_gate"]["passed"])

    def test_build_low_freq_product_mainline_prefers_reported_mainline_ready_candidate(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "scripts").mkdir(parents=True, exist_ok=True)
            (root / "profiles").mkdir(parents=True, exist_ok=True)
            (root / "paper_runs" / "product").mkdir(parents=True, exist_ok=True)
            (root / "results" / "autonomy").mkdir(parents=True, exist_ok=True)

            base_ops_env_path = root / "scripts" / "ops_low_freq_commercial_v2.env"
            base_ops_env_path.write_text(
                "\n".join(
                    [
                        'PRODUCT_NAME="low_freq_commercial_core5_v2"',
                        'TICKERS="AMD,AAPL,JPM,LLY,XOM"',
                        'REGRESSION_TICKERS="AMD,AAPL,JPM,LLY"',
                        'ANALYSTS="market,news,fundamentals"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )


            v4_profile_path = root / "profiles" / "v4.json"
            v3_profile_path = root / "profiles" / "v3.json"
            profile_payload = {
                "selected_analysts": ["market", "news", "fundamentals"],
                "graph_mode": "minimal",
                "max_positions": 8,
                "max_position_weight": 0.12,
                "min_confidence": 0.66,
                "total_long_exposure": 0.6,
            }
            v4_profile_path.write_text(json.dumps({"name": "v4_candidate", **profile_payload}), encoding="utf-8")
            v3_profile_path.write_text(json.dumps({"name": "v3_candidate", **profile_payload}), encoding="utf-8")

            v4_summary_path = root / "paper_runs" / "product" / "v4_batch_summary.json"
            v3_summary_path = root / "paper_runs" / "product" / "v3_batch_summary.json"
            good_summary = {
                "completed_count": 32,
                "after_cost_performance": {
                    "total_return": 0.002,
                    "excess_total_return": 0.001,
                    "sharpe": 0.8,
                    "max_drawdown": -0.02,
                },
                "cost_stress_summary": {"performance": {"excess_total_return": 0.0003}},
                "turnover_summary": {"avg_daily_turnover_ratio": 0.06},
                "trade_activity": {
                    "days_with_trade_evidence": 20,
                    "days_with_executions": 16,
                    "trade_evidence_day_ratio": 1.0,
                    "avg_gross_exposure_ratio": 0.11,
                    "max_gross_exposure_ratio": 0.18,
                },
                "learning_runtime": {
                    "refresh": {"recent_online_metrics": {"false_breakout_rate": 0.2}}
                },
            }
            v4_summary_path.write_text(json.dumps(good_summary), encoding="utf-8")
            v3_summary_path.write_text(json.dumps(good_summary), encoding="utf-8")

            comparison_report_path = root / "results" / "autonomy" / "comparison.json"
            comparison_report_path.write_text(
                json.dumps(
                    {
                        "best_research_candidate": "v4_clean",
                        "eligible_candidates": ["v4_clean", "v3_safe"],
                        "mainline_ready_candidate_names": ["v3_safe"],
                        "ranking": ["v4_clean", "v3_safe"],
                        "results": [
                            {
                                "label": "v4_clean",
                                "eligible_for_promotion": True,
                                "promotion_blockers": [],
                                "score": 30.0,
                                "profile_path": str(v4_profile_path),
                                "summary_path": str(v4_summary_path),
                                "metrics": {
                                    "avg_daily_turnover_ratio": 0.06,
                                    "avg_gross_exposure_ratio": 0.11,
                                    "days_with_executions": 16,
                                    "sharpe": 0.8,
                                    "total_return": 0.002,
                                },
                                "mainline_readiness": {"ready_for_mainline_promotion": False},
                            },
                            {
                                "label": "v3_safe",
                                "eligible_for_promotion": True,
                                "promotion_blockers": [],
                                "score": 20.0,
                                "profile_path": str(v3_profile_path),
                                "summary_path": str(v3_summary_path),
                                "metrics": {
                                    "avg_daily_turnover_ratio": 0.06,
                                    "avg_gross_exposure_ratio": 0.11,
                                    "days_with_executions": 16,
                                    "sharpe": 0.8,
                                    "total_return": 0.002,
                                },
                                "mainline_readiness": {"ready_for_mainline_promotion": True},
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with patch("cli.paper_ops._repo_root", return_value=root):
                result = build_low_freq_product_mainline(
                    comparison_report_path=comparison_report_path,
                    output_dir=root / "results" / "mainline" / "low_freq_product",
                    base_ops_env_path=base_ops_env_path,
                )

            self.assertEqual(result["selected_candidate_label"], "v3_safe")
            self.assertTrue(result["selected_candidate_comparison_mainline_ready"])
            self.assertEqual(result["mainline_ready_candidate_labels"], ["v3_safe"])

    def test_build_low_freq_product_mainline_rejects_explicit_non_mainline_ready_candidate(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "scripts").mkdir(parents=True, exist_ok=True)
            (root / "profiles").mkdir(parents=True, exist_ok=True)
            (root / "paper_runs" / "product").mkdir(parents=True, exist_ok=True)
            (root / "results" / "autonomy").mkdir(parents=True, exist_ok=True)

            base_ops_env_path = root / "scripts" / "ops_low_freq_commercial_v2.env"
            base_ops_env_path.write_text(
                'PRODUCT_NAME="x"\nTICKERS="AMD"\n',
                encoding="utf-8",
            )

            profile_path = root / "profiles" / "v4.json"
            profile_path.write_text(
                json.dumps(
                    {
                        "name": "v4_candidate",
                        "selected_analysts": ["market", "news", "fundamentals"],
                        "graph_mode": "minimal",
                        "max_positions": 8,
                        "max_position_weight": 0.12,
                        "min_confidence": 0.66,
                        "total_long_exposure": 0.6,
                    }
                ),
                encoding="utf-8",
            )
            summary_path = root / "paper_runs" / "product" / "batch_summary.json"
            summary_path.write_text(json.dumps({"completed_count": 10}), encoding="utf-8")
            comparison_report_path = root / "results" / "autonomy" / "comparison.json"
            comparison_report_path.write_text(
                json.dumps(
                    {
                        "eligible_candidates": ["v4_clean", "v3_safe"],
                        "mainline_ready_candidate_names": ["v3_safe"],
                        "results": [
                            {
                                "label": "v4_clean",
                                "eligible_for_promotion": True,
                                "promotion_blockers": [],
                                "score": 30.0,
                                "profile_path": str(profile_path),
                                "summary_path": str(summary_path),
                                "metrics": {},
                            },
                            {
                                "label": "v3_safe",
                                "eligible_for_promotion": True,
                                "promotion_blockers": [],
                                "score": 20.0,
                                "profile_path": str(profile_path),
                                "summary_path": str(summary_path),
                                "metrics": {},
                                "mainline_readiness": {"ready_for_mainline_promotion": True},
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with patch("cli.paper_ops._repo_root", return_value=root):
                with self.assertRaisesRegex(ValueError, "not mainline-ready"):
                    build_low_freq_product_mainline(
                        comparison_report_path=comparison_report_path,
                        output_dir=root / "results" / "mainline" / "low_freq_product",
                        base_ops_env_path=base_ops_env_path,
                        candidate_label="v4_clean",
                    )

    def test_build_low_freq_product_mainline_blocks_shadow_when_mainline_objective_gate_fails(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "scripts").mkdir(parents=True, exist_ok=True)
            (root / "profiles").mkdir(parents=True, exist_ok=True)
            (root / "paper_runs" / "product").mkdir(parents=True, exist_ok=True)
            (root / "results" / "autonomy").mkdir(parents=True, exist_ok=True)

            base_ops_env_path = root / "scripts" / "ops_low_freq_commercial_v2.env"
            base_ops_env_path.write_text(
                "\n".join(
                    [
                        'PRODUCT_NAME="low_freq_commercial_core5_v2"',
                        'TICKERS="AMD,AAPL,JPM,LLY,XOM"',
                        'REGRESSION_TICKERS="AMD,AAPL,JPM,LLY"',
                        'ANALYSTS="market,news,fundamentals"',
                        'RECENT_DAYS="30"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            profile_path = root / "profiles" / "low_freq_commercial_core5_v4.json"
            profile_path.write_text(
                json.dumps(
                    {
                        "name": "low_freq_commercial_core5_v4",
                        "selected_analysts": ["market", "news", "fundamentals"],
                        "graph_mode": "minimal",
                        "max_positions": 8,
                        "max_position_weight": 0.12,
                        "min_confidence": 0.66,
                        "total_long_exposure": 0.6,
                    }
                ),
                encoding="utf-8",
            )
            batch_summary_path = root / "paper_runs" / "product" / "batch_summary.json"
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "completed_count": 32,
                        "after_cost_performance": {
                            "total_return": 0.001,
                            "excess_total_return": -0.002,
                            "sharpe": 0.5,
                            "max_drawdown": -0.03,
                        },
                        "cost_stress_summary": {
                            "performance": {
                                "excess_total_return": -0.004,
                            }
                        },
                        "turnover_summary": {
                            "avg_daily_turnover_ratio": 0.04,
                        },
                        "trade_activity": {
                            "days_with_trade_evidence": 12,
                            "days_with_executions": 5,
                            "trade_evidence_day_ratio": 0.5,
                            "avg_gross_exposure_ratio": 0.04,
                        },
                        "learning_runtime": {
                            "refresh": {
                                "recent_online_metrics": {
                                    "false_breakout_rate": 0.41,
                                }
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            comparison_report_path = root / "results" / "autonomy" / "comparison.json"
            comparison_report_path.write_text(
                json.dumps(
                    {
                        "eligible_candidates": ["v4_clean"],
                        "ranking": ["v4_clean"],
                        "results": [
                            {
                                "label": "v4_clean",
                                "eligible_for_promotion": True,
                                "promotion_blockers": [],
                                "score": 10.0,
                                "profile_path": str(profile_path),
                                "summary_path": str(batch_summary_path),
                                "metrics": {
                                    "avg_daily_turnover_ratio": 0.04,
                                    "avg_gross_exposure_ratio": 0.04,
                                    "days_with_executions": 5,
                                    "sharpe": 0.5,
                                    "total_return": 0.001,
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with patch("cli.paper_ops._repo_root", return_value=root):
                result = build_low_freq_product_mainline(
                    comparison_report_path=comparison_report_path,
                    output_dir=root / "results" / "mainline" / "low_freq_product",
                    base_ops_env_path=base_ops_env_path,
                )

            self.assertFalse(result["eligible_for_promotion"])
            self.assertEqual(result["current_phase"], "paper_repair_loop")
            self.assertFalse(result["mainline_objective_gate"]["passed"])
            self.assertIn(
                "after_cost_excess_total_return<0.0",
                result["mainline_objective_gate"]["blockers"],
            )
            self.assertIn(
                "stressed_after_cost_excess_total_return<0.0",
                result["mainline_objective_gate"]["blockers"],
            )
            self.assertIn(
                "days_with_executions<12",
                result["mainline_objective_gate"]["blockers"],
            )


if __name__ == "__main__":
    unittest.main()
