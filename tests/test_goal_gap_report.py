import json
import tempfile
import unittest
from pathlib import Path

from tradingagents.reporting import build_autonomy_goal_gap_report


class GoalGapReportTests(unittest.TestCase):
    def test_build_autonomy_goal_gap_report_surfaces_core_blockers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            batch_summary_path = root / "batch_summary.json"
            live_smoke_path = root / "live_smoke_result.json"
            go_live_path = root / "go_live_package.json"
            queue_path = root / "approval_queue.json"

            batch_summary_path.write_text(
                json.dumps(
                    {
                        "error_count": 0,
                        "fallback_ratio": 0.0,
                        "runtime_contract": {"mode": {"name": "paper"}},
                        "trade_activity": {
                            "days_with_executions": 5,
                            "days_with_trade_evidence": 8,
                            "avg_gross_exposure_ratio": 0.04,
                        },
                        "after_cost_performance": {
                            "total_return": 0.003,
                            "excess_total_return": 0.043,
                            "sharpe": 1.35,
                            "max_drawdown": -0.006,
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
            queue_path.write_text(
                json.dumps(
                    [
                        {
                            "request_id": "req-1",
                            "trade_date": "2026-03-29",
                            "created_at_utc": "2026-03-29T00:00:00Z",
                            "status": "approved",
                            "orders": [],
                            "notes": "manual approval completed",
                            "submission_records": [],
                            "last_error": None,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            live_smoke_path.write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "approval_status": "pending",
                        "approval_queue_path": str(queue_path),
                        "approval_request_id": "req-1",
                        "kill_switch_state": {"active": False},
                        "reconciliation_summary": {
                            "status": "matched",
                            "projected_target_difference": {"status": "needs_rebalance"},
                        },
                    }
                ),
                encoding="utf-8",
            )
            go_live_path.write_text(
                json.dumps(
                    {
                        "overall_status": "not_ready",
                        "failed_readiness_checks": ["avg_gross_exposure_ratio"],
                    }
                ),
                encoding="utf-8",
            )

            report = build_autonomy_goal_gap_report(
                batch_summary_path=batch_summary_path,
                live_smoke_result_path=live_smoke_path,
                go_live_package_path=go_live_path,
            )

        self.assertEqual(
            report["overall_assessment"]["stage"],
            "autonomous_low_frequency_possible_but_alpha_not_proven",
        )
        self.assertIn("insufficient_exposure_to_validate_alpha", report["blockers"])
        self.assertIn("broker_state_still_far_from_internal_target", report["blockers"])
        self.assertIn("current_architecture_not_suitable_for_hft", report["blockers"])
        self.assertEqual(
            report["target_definition"]["primary_goal"],
            "bounded_higher_frequency_positive_after_cost_returns",
        )
        self.assertEqual(report["observed"]["live_smoke"]["approval_status"], "approved")
        self.assertEqual(report["observed"]["live_smoke"]["projected_target_difference_status"], "needs_rebalance")
        self.assertEqual(report["priority_actions"][0]["priority"], "P0")


if __name__ == "__main__":
    unittest.main()
