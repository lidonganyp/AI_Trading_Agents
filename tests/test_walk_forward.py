import unittest

from tradingagents.backtest import generate_walk_forward_windows


class WalkForwardTests(unittest.TestCase):
    def test_generate_walk_forward_windows(self):
        dates = [
            "2026-01-01",
            "2026-01-02",
            "2026-01-03",
            "2026-01-04",
            "2026-01-05",
            "2026-01-06",
            "2026-01-07",
        ]

        windows = generate_walk_forward_windows(
            dates,
            train_size=3,
            validation_size=2,
            test_size=1,
            step_size=1,
        )

        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0].train_start, "2026-01-01")
        self.assertEqual(windows[0].test_end, "2026-01-06")
        self.assertEqual(windows[1].train_start, "2026-01-02")
        self.assertEqual(windows[1].test_end, "2026-01-07")

    def test_generate_walk_forward_windows_supports_gaps_between_stages(self):
        dates = [
            "2026-01-01",
            "2026-01-02",
            "2026-01-03",
            "2026-01-04",
            "2026-01-05",
            "2026-01-06",
            "2026-01-07",
            "2026-01-08",
            "2026-01-09",
        ]

        windows = generate_walk_forward_windows(
            dates,
            train_size=3,
            validation_size=2,
            test_size=1,
            step_size=1,
            train_validation_gap=1,
            validation_test_gap=1,
        )

        self.assertEqual(len(windows), 2)
        self.assertEqual(windows[0].train_end, "2026-01-03")
        self.assertEqual(windows[0].validation_start, "2026-01-05")
        self.assertEqual(windows[0].validation_end, "2026-01-06")
        self.assertEqual(windows[0].test_start, "2026-01-08")
        self.assertEqual(windows[0].test_end, "2026-01-08")


if __name__ == "__main__":
    unittest.main()
