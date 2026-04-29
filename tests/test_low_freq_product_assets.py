import unittest
from pathlib import Path

from tradingagents.optimizer import StrategyProfile


class LowFreqProductAssetsTests(unittest.TestCase):
    def test_low_freq_commercial_profile_is_loadable(self):
        repo_root = Path(__file__).resolve().parents[1]
        profile_path = repo_root / "profiles" / "low_freq_commercial_core5_v1.json"

        profile = StrategyProfile.read_json(profile_path)

        self.assertEqual(profile.name, "low_freq_commercial_core5_v1")
        self.assertEqual(profile.graph_mode, "minimal")
        self.assertEqual(profile.selected_analysts, ["market", "news", "fundamentals"])
        self.assertLessEqual(profile.total_long_exposure, 0.6)
        self.assertEqual(profile.total_short_exposure, 0.0)

    def test_low_freq_commercial_env_template_references_existing_profile(self):
        repo_root = Path(__file__).resolve().parents[1]
        env_path = repo_root / "scripts" / "ops_low_freq_commercial.env.example"
        values = {}
        for line in env_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, raw_value = stripped.split("=", 1)
            value = raw_value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                value = value[1:-1]
            values[key.strip()] = value

        profile_path = repo_root / values["TRADINGAGENTS_STRATEGY_PROFILE_PATH"].removeprefix("./")
        self.assertTrue(profile_path.exists())
        self.assertEqual(values["LIVE_SMOKE_OUTPUT_DIR"], "./live_runs/low_freq_product_daily")
        self.assertEqual(values["GO_LIVE_PACKAGE_DIR"], "./go_live_packages/low_freq_product_daily")
        self.assertEqual(values["LIVE_PATH_REGRESSION_DIR"], "./mode_compare/low_freq_product_daily")
        self.assertEqual(values["TRADINGAGENTS_EXPERIENCE_DB_PATH"], "./results/learning/low_freq_product_lane/experience.db")
        self.assertEqual(values["TRADINGAGENTS_META_MODEL_PATH"], "./results/learning/low_freq_product_lane/meta_model.json")
        self.assertEqual(
            values["TRADINGAGENTS_CHALLENGER_META_MODEL_PATH"],
            "./results/learning/low_freq_product_lane/meta_model_challenger.json",
        )
        self.assertEqual(
            values["TRADINGAGENTS_LEARNING_HISTORY_PATH"],
            "./results/learning/low_freq_product_lane/learning_metrics_history.jsonl",
        )
        self.assertEqual(values["LOW_FREQ_PRODUCT_CONTROLS_PATH"], "./scripts/ops_low_freq_product_controls.json")
        self.assertEqual(
            values["LOW_FREQ_PRODUCT_CHECKLIST_STATUS_PATH"],
            "./results/automation_logs/low_freq_product_checklist_status.json",
        )
        self.assertEqual(
            values["LOW_FREQ_PRODUCT_KILL_SWITCH_TEST_PATH"],
            "./results/automation_logs/low_freq_product_kill_switch_test.json",
        )

    def test_low_freq_product_learning_lane_init_script_exists(self):
        repo_root = Path(__file__).resolve().parents[1]
        script_path = repo_root / "scripts" / "init_low_freq_product_learning_lane.sh"
        content = script_path.read_text(encoding="utf-8")

        self.assertTrue(script_path.exists())
        self.assertIn("low_freq_product_lane", content)
        self.assertIn("ExperienceStore", content)

    def test_shadow_cron_scripts_honor_product_shadow_output_dir(self):
        repo_root = Path(__file__).resolve().parents[1]
        for script_name in ("shadow_capture_cron.sh", "shadow_measure_cron.sh"):
            script_path = repo_root / "scripts" / script_name
            content = script_path.read_text(encoding="utf-8")
            self.assertIn("SHADOW_OUTPUT_DIR", content)
            self.assertIn('OUTPUT_DIR="${SHADOW_OUTPUT_DIR:-${OUTPUT_DIR:-./shadow_runs/daily_watchlist}}"', content)

    def test_low_freq_product_control_assets_exist(self):
        repo_root = Path(__file__).resolve().parents[1]
        controls_path = repo_root / "scripts" / "ops_low_freq_product_controls.json.example"
        sync_script = repo_root / "scripts" / "sync_low_freq_product_checklist.sh"
        kill_switch_script = repo_root / "scripts" / "test_low_freq_product_kill_switch.sh"

        self.assertTrue(controls_path.exists())
        self.assertTrue(sync_script.exists())
        self.assertTrue(kill_switch_script.exists())
        self.assertIn("operator_directive_via_codex", controls_path.read_text(encoding="utf-8"))
        self.assertIn("LOW_FREQ_PRODUCT_CONTROLS_PATH", sync_script.read_text(encoding="utf-8"))
        self.assertIn("manual_kill_switch_test", kill_switch_script.read_text(encoding="utf-8"))

    def test_low_freq_commercial_v2_profile_and_env_are_loadable(self):
        repo_root = Path(__file__).resolve().parents[1]
        profile_path = repo_root / "profiles" / "low_freq_commercial_core5_v2.json"
        env_path = repo_root / "scripts" / "ops_low_freq_commercial_v2.env.example"
        controls_path = repo_root / "scripts" / "ops_low_freq_product_v2_controls.json.example"
        tickers_path = repo_root / "assets" / "low_freq_commercial_core5_v2_tickers.txt"

        profile = StrategyProfile.read_json(profile_path)
        self.assertEqual(profile.name, "low_freq_commercial_core5_v2")
        self.assertEqual(profile.total_short_exposure, 0.0)
        self.assertLessEqual(profile.total_long_exposure, 0.45)
        self.assertTrue(profile.enable_native_long_quality_veto)
        self.assertTrue(profile.enable_native_long_quality_tier_veto)
        self.assertFalse(profile.enable_buyish_confidence_relief)
        self.assertTrue(env_path.exists())
        self.assertTrue(controls_path.exists())
        self.assertTrue(tickers_path.exists())
        self.assertIn("low_freq_product_v2_lane", env_path.read_text(encoding="utf-8"))
        self.assertIn("low_freq_commercial_core5_v2", controls_path.read_text(encoding="utf-8"))
        self.assertIn("JPM", tickers_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
