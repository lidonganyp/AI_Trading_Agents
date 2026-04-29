import os
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from tradingagents.runtime_settings import load_role_runtime_settings, load_runtime_settings


class RuntimeSettingsTests(unittest.TestCase):
    def test_config_token_is_ignored_without_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    model_provider = "gateway"
                    model = "gpt-5.4"

                    [model_providers.gateway]
                    base_url = "https://gateway.example.com/v1"
                    experimental_bearer_token = "SECRET_TOKEN"
                    """
                ),
                encoding="utf-8",
            )

            with patch("tradingagents.runtime_settings._load_repo_dotenv", return_value=None), patch.dict(
                os.environ,
                {},
                clear=True,
            ):
                settings = load_runtime_settings(config_path=config_path)

        self.assertIsNone(settings["api_key"])
        self.assertTrue(settings["config_token_available"])
        self.assertFalse(settings["allow_config_token"])

    def test_config_token_can_be_enabled_explicitly(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    model_provider = "gateway"

                    [model_providers.gateway]
                    base_url = "https://gateway.example.com/v1"
                    experimental_bearer_token = "SECRET_TOKEN"
                    """
                ),
                encoding="utf-8",
            )

            with patch("tradingagents.runtime_settings._load_repo_dotenv", return_value=None), patch.dict(
                os.environ,
                {"TRADINGAGENTS_ALLOW_CONFIG_TOKEN": "1"},
                clear=True,
            ):
                settings = load_runtime_settings(config_path=config_path)

        self.assertEqual(settings["api_key"], "SECRET_TOKEN")
        self.assertTrue(settings["allow_config_token"])

    def test_role_runtime_settings_prefers_role_specific_env(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    model_provider = "gateway"
                    model = "gpt-5.4"
                    model_reasoning_effort = "medium"

                    [model_providers.gateway]
                    base_url = "https://gateway.example.com/v1"
                    experimental_bearer_token = "BASE_TOKEN"
                    """
                ),
                encoding="utf-8",
            )

            with patch("tradingagents.runtime_settings._load_repo_dotenv", return_value=None), patch.dict(
                os.environ,
                {
                    "TRADINGAGENTS_ALLOW_CONFIG_TOKEN": "1",
                    "TRADINGAGENTS_FUNDAMENTALS_OPENAI_API_KEY": "FUND_TOKEN",
                    "TRADINGAGENTS_FUNDAMENTALS_OPENAI_BASE_URL": "https://fund.example.com/v1",
                    "TRADINGAGENTS_FUNDAMENTALS_OPENAI_MODEL": "gpt-5.4-mini",
                    "TRADINGAGENTS_FUNDAMENTALS_OPENAI_REASONING_EFFORT": "low",
                    "TRADINGAGENTS_FUNDAMENTALS_OPENAI_TEMPERATURE": "0",
                    "TRADINGAGENTS_FUNDAMENTALS_OPENAI_TOP_P": "0.2",
                    "TRADINGAGENTS_FUNDAMENTALS_OPENAI_SEED": "11",
                },
                clear=True,
            ):
                settings = load_role_runtime_settings(
                    "fundamentals", config_path=config_path
                )

        self.assertTrue(settings["override_active"])
        self.assertEqual(settings["api_key"], "FUND_TOKEN")
        self.assertEqual(settings["base_url"], "https://fund.example.com/v1")
        self.assertEqual(settings["model"], "gpt-5.4-mini")
        self.assertEqual(settings["reasoning_effort"], "low")
        self.assertEqual(settings["temperature"], 0.0)
        self.assertEqual(settings["top_p"], 0.2)
        self.assertEqual(settings["seed"], 11)

    def test_allow_config_token_can_be_forced_without_env(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    model_provider = "gateway"

                    [model_providers.gateway]
                    base_url = "https://gateway.example.com/v1"
                    experimental_bearer_token = "SECRET_TOKEN"
                    """
                ),
                encoding="utf-8",
            )

            with patch("tradingagents.runtime_settings._load_repo_dotenv", return_value=None), patch.dict(
                os.environ,
                {},
                clear=True,
            ):
                settings = load_runtime_settings(
                    config_path=config_path,
                    allow_config_token=True,
                )

        self.assertEqual(settings["api_key"], "SECRET_TOKEN")
        self.assertTrue(settings["allow_config_token"])

    def test_role_runtime_settings_allows_blank_reasoning_effort_override(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    model_provider = "gateway"
                    model = "gpt-5.4"
                    model_reasoning_effort = "xhigh"

                    [model_providers.gateway]
                    base_url = "https://gateway.example.com/v1"
                    experimental_bearer_token = "BASE_TOKEN"
                    """
                ),
                encoding="utf-8",
            )

            with patch("tradingagents.runtime_settings._load_repo_dotenv", return_value=None), patch.dict(
                os.environ,
                {
                    "TRADINGAGENTS_FUNDAMENTALS_OPENAI_API_KEY": "FUND_TOKEN",
                    "TRADINGAGENTS_FUNDAMENTALS_OPENAI_REASONING_EFFORT": "",
                },
                clear=True,
            ):
                settings = load_role_runtime_settings(
                    "fundamentals",
                    config_path=config_path,
                    allow_config_token=False,
                )

        self.assertTrue(settings["override_active"])
        self.assertEqual(settings["api_key"], "FUND_TOKEN")
        self.assertIsNone(settings["reasoning_effort"])

    def test_role_runtime_settings_can_disable_role_overrides(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    model_provider = "gateway"
                    model = "gpt-5.4"

                    [model_providers.gateway]
                    base_url = "https://gateway.example.com/v1"
                    experimental_bearer_token = "BASE_TOKEN"
                    """
                ),
                encoding="utf-8",
            )

            with patch("tradingagents.runtime_settings._load_repo_dotenv", return_value=None), patch.dict(
                os.environ,
                {
                    "OPENAI_API_KEY": "MAIN_TOKEN",
                    "OPENAI_BASE_URL": "https://main.example/v1",
                    "OPENAI_MODEL": "gpt-5.4",
                    "TRADINGAGENTS_FUNDAMENTALS_OPENAI_API_KEY": "FUND_TOKEN",
                    "TRADINGAGENTS_FUNDAMENTALS_OPENAI_BASE_URL": "https://role.example/v1",
                    "TRADINGAGENTS_FUNDAMENTALS_OPENAI_MODEL": "deepseek-chat",
                    "TRADINGAGENTS_DISABLE_ROLE_RUNTIME_OVERRIDES": "1",
                },
                clear=True,
            ):
                settings = load_role_runtime_settings(
                    "fundamentals",
                    config_path=config_path,
                    allow_config_token=False,
                )

        self.assertFalse(settings["override_active"])
        self.assertTrue(settings["role_overrides_disabled"])
        self.assertEqual(settings["api_key"], "MAIN_TOKEN")
        self.assertEqual(settings["base_url"], "https://main.example/v1")
        self.assertEqual(settings["model"], "gpt-5.4")

    def test_runtime_settings_load_sampling_controls_from_config_and_env(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    model_provider = "gateway"
                    model = "gpt-5.4"
                    model_temperature = 0.3
                    model_top_p = 0.7
                    model_seed = 17

                    [model_providers.gateway]
                    base_url = "https://gateway.example.com/v1"
                    """
                ),
                encoding="utf-8",
            )

            with patch("tradingagents.runtime_settings._load_repo_dotenv", return_value=None), patch.dict(
                os.environ,
                {
                    "OPENAI_TEMPERATURE": "0.1",
                    "OPENAI_TOP_P": "0.9",
                    "OPENAI_SEED": "23",
                },
                clear=True,
            ):
                settings = load_runtime_settings(config_path=config_path)

        self.assertEqual(settings["temperature"], 0.1)
        self.assertEqual(settings["top_p"], 0.9)
        self.assertEqual(settings["seed"], 23)

    def test_role_runtime_settings_allows_blank_sampling_overrides(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    model_provider = "gateway"
                    model = "gpt-5.4"
                    model_temperature = 0.3
                    model_top_p = 0.7
                    model_seed = 17

                    [model_providers.gateway]
                    base_url = "https://gateway.example.com/v1"
                    """
                ),
                encoding="utf-8",
            )

            with patch("tradingagents.runtime_settings._load_repo_dotenv", return_value=None), patch.dict(
                os.environ,
                {
                    "TRADINGAGENTS_FUNDAMENTALS_OPENAI_TEMPERATURE": "",
                    "TRADINGAGENTS_FUNDAMENTALS_OPENAI_TOP_P": "",
                    "TRADINGAGENTS_FUNDAMENTALS_OPENAI_SEED": "",
                },
                clear=True,
            ):
                settings = load_role_runtime_settings(
                    "fundamentals",
                    config_path=config_path,
                    allow_config_token=False,
                )

        self.assertTrue(settings["override_active"])
        self.assertIsNone(settings["temperature"])
        self.assertIsNone(settings["top_p"])
        self.assertIsNone(settings["seed"])


if __name__ == "__main__":
    unittest.main()
