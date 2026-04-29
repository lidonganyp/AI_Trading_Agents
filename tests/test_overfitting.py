import unittest

from tradingagents.backtest import (
    ParameterSweepResult,
    compute_overfitting_diagnostics,
    rank_parameter_sweeps,
)


class OverfittingDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.results = [
            ParameterSweepResult({"window": 5}, train_score=1.8, validation_score=0.6, test_score=0.5),
            ParameterSweepResult({"window": 10}, train_score=1.3, validation_score=1.1, test_score=1.0),
            ParameterSweepResult({"window": 20}, train_score=1.1, validation_score=1.0, test_score=0.9),
            ParameterSweepResult({"window": 40}, train_score=0.8, validation_score=0.7, test_score=0.6),
        ]

    def test_compute_overfitting_diagnostics_summarizes_gap_and_rank_stability(self):
        diagnostics = compute_overfitting_diagnostics(self.results)

        self.assertEqual(diagnostics.candidate_count, 4)
        self.assertEqual(diagnostics.best_train_params, {"window": 5})
        self.assertEqual(diagnostics.best_validation_params, {"window": 10})
        self.assertGreater(diagnostics.train_validation_gap, 0)
        self.assertIsNotNone(diagnostics.spearman_train_validation)
        self.assertIsNotNone(diagnostics.spearman_train_test)

    def test_rank_parameter_sweeps_sorts_by_validation_score(self):
        ranked = rank_parameter_sweeps(self.results, sort_by="validation_score")

        self.assertEqual(ranked[0].params, {"window": 10})
        self.assertEqual(ranked[-1].params, {"window": 5})


if __name__ == "__main__":
    unittest.main()
