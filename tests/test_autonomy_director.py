import json
import tempfile
import unittest
from pathlib import Path

from tradingagents.reporting import build_autonomy_director_report


class AutonomyDirectorTests(unittest.TestCase):
    def test_director_prefers_rearchitecture_and_generates_candidates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            profile_path = root / "base_profile.json"
            batch_summary_path = root / "batch_summary.json"
            live_smoke_path = root / "live_smoke_result.json"
            go_live_path = root / "go_live_package.json"
            output_path = root / "autonomy_director_report.json"
            candidate_catalog_path = root / "candidate_catalog.json"
            expansion_universe = root / "assets" / "bootstrap_universe_us_largecap.txt"
            expansion_universe.parent.mkdir(parents=True, exist_ok=True)
            expansion_universe.write_text("AAPL\nMSFT\nJPM\nLLY\nXOM\nPG\n", encoding="utf-8")

            profile_path.write_text(
                json.dumps(
                    {
                        "name": "low_freq_test_base",
                        "selected_analysts": ["market", "news", "fundamentals"],
                        "graph_mode": "minimal",
                        "adaptive_universe": False,
                        "adaptive_universe_file": "./assets/base_watchlist.txt",
                        "adaptive_universe_target_size": 5,
                        "enable_buyish_confidence_relief": False,
                        "enable_hold_pilot_positions": False,
                        "enable_native_long_quality_tier_veto": True,
                        "enable_native_long_quality_veto": True,
                        "enable_selective_hold_upgrade": False,
                        "enable_selective_source_long_promotion": False,
                        "enable_single_name_short_probe": False,
                        "flat_context_probe_target_weight_floor": 0.02,
                        "max_position_weight": 0.1,
                        "max_positions": 5,
                        "max_short_positions": 1,
                        "max_short_probe_weight": 0.02,
                        "min_confidence": 0.68,
                        "min_rebalance_weight_delta": 0.015,
                        "native_long_quality_veto_long_expected_return_max": 0.012,
                        "native_long_quality_veto_long_h10_expected_return_max": 0.012,
                        "native_long_quality_veto_prediction_expected_return_max": 0.02,
                        "native_long_quality_veto_prediction_probability_max": 0.25,
                        "native_long_quality_veto_short_h10_expected_return_max": 0.012,
                        "notes": "base",
                        "selective_hold_upgrade_target_weight": 0.03,
                        "selective_source_long_promotion_target_weight": 0.03,
                        "short_probe_confidence_floor": 0.65,
                        "short_probe_expected_return_threshold": 0.03,
                        "short_probe_min_net_edge": 0.006,
                        "short_probe_probability_threshold": 0.8,
                        "source": "test",
                        "strong_flat_context_probe_target_weight_floor": 0.025,
                        "total_long_exposure": 0.45,
                        "total_short_exposure": 0.0,
                    }
                ),
                encoding="utf-8",
            )
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "error_count": 0,
                        "fallback_ratio": 0.0,
                        "runtime_contract": {"mode": {"name": "paper"}},
                        "trade_activity": {
                            "days_with_executions": 6,
                            "days_with_trade_evidence": 8,
                            "avg_gross_exposure_ratio": 0.008,
                        },
                        "after_cost_performance": {
                            "total_return": -0.001,
                            "excess_total_return": 0.04,
                            "sharpe": -0.9,
                            "max_drawdown": -0.01,
                        },
                        "learning_runtime": {
                            "model_loaded_runs": 8,
                            "prediction_count": 32,
                            "adjusted_count": 8,
                        },
                    }
                ),
                encoding="utf-8",
            )
            live_smoke_path.write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "approval_status": "pending",
                        "kill_switch_state": {"active": False},
                        "reconciliation_summary": {
                            "status": "matched",
                            "projected_target_difference": {"status": "matched"},
                        },
                        "learning_runtime": {
                            "monitor": {
                                "online_metrics": {
                                    "recent_30d": {
                                        "false_breakout_rate": 0.0,
                                    }
                                }
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            go_live_path.write_text(
                json.dumps(
                    {
                        "overall_status": "not_ready",
                        "failed_readiness_checks": ["avg_gross_exposure_ratio", "sharpe"],
                    }
                ),
                encoding="utf-8",
            )

            report = build_autonomy_director_report(
                strategy_profile_path=profile_path,
                batch_summary_path=batch_summary_path,
                live_smoke_result_path=live_smoke_path,
                go_live_package_path=go_live_path,
                output_path=output_path,
                candidate_catalog_path=candidate_catalog_path,
            )

            self.assertEqual(
                report["architecture_decision"]["recommended_path"],
                "re-architect_on_existing_stack",
            )
            self.assertFalse(report["architecture_decision"]["rewrite_recommended"])
            self.assertEqual(report["control_plane"]["current_phase"], "paper_repair_loop")
            self.assertFalse(report["control_plane"]["autonomous_order_submission_allowed"])
            self.assertGreaterEqual(report["candidate_count"], 3)
            self.assertTrue(output_path.exists())
            self.assertTrue(candidate_catalog_path.exists())
            self.assertIn(
                "low_freq_test_base_auto_density_relief",
                [item["name"] for item in report["candidate_profiles"]],
            )

    def test_director_generates_mainline_frequency_candidate_for_positive_edge_low_density_base(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            profile_path = root / "base_profile.json"
            batch_summary_path = root / "batch_summary.json"
            live_smoke_path = root / "live_smoke_result.json"
            go_live_path = root / "go_live_package.json"

            profile_path.write_text(
                json.dumps(
                    {
                        "name": "low_freq_test_base",
                        "selected_analysts": ["market", "news", "fundamentals"],
                        "graph_mode": "minimal",
                        "max_positions": 5,
                        "max_position_weight": 0.1,
                        "min_confidence": 0.68,
                        "min_rebalance_weight_delta": 0.015,
                        "total_long_exposure": 0.45,
                    }
                ),
                encoding="utf-8",
            )
            batch_summary_path.write_text(
                json.dumps(
                    {
                        "trade_activity": {
                            "days_with_executions": 10,
                            "avg_gross_exposure_ratio": 0.04,
                        },
                        "after_cost_performance": {
                            "total_return": 0.012,
                            "sharpe": 0.4,
                        },
                    }
                ),
                encoding="utf-8",
            )
            live_smoke_path.write_text(
                json.dumps({"status": "ok", "kill_switch_state": {"active": False}}),
                encoding="utf-8",
            )
            go_live_path.write_text(
                json.dumps({"overall_status": "not_ready"}),
                encoding="utf-8",
            )

            report = build_autonomy_director_report(
                strategy_profile_path=profile_path,
                batch_summary_path=batch_summary_path,
                live_smoke_result_path=live_smoke_path,
                go_live_package_path=go_live_path,
            )

            self.assertIn(
                "low_freq_test_base_auto_mainline_frequency",
                [item["name"] for item in report["candidate_profiles"]],
            )


if __name__ == "__main__":
    unittest.main()
