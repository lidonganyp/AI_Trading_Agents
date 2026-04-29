import os

from dotenv import load_dotenv

from tradingagents.runtime_warnings import suppress_known_runtime_warnings
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.runtime_settings import load_runtime_settings


suppress_known_runtime_warnings()


def main() -> None:
    load_dotenv()

    # The local proxy environment is inconsistent for httpx/OpenAI SDK.
    # This demo entrypoint uses the configured gateway directly instead.
    for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        os.environ.pop(key, None)

    settings = load_runtime_settings()
    if not settings["api_key"]:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Set it in the environment, or opt into "
            "config.toml experimental_bearer_token with TRADINGAGENTS_ALLOW_CONFIG_TOKEN=1."
        )

    os.environ["OPENAI_API_KEY"] = settings["api_key"]
    os.environ["OPENAI_BASE_URL"] = settings["base_url"]

    config = DEFAULT_CONFIG.copy()
    config["backend_url"] = settings["base_url"]
    config["deep_think_llm"] = settings["model"]
    config["quick_think_llm"] = settings["model"]
    config["max_debate_rounds"] = 1
    if settings["reasoning_effort"]:
        config["openai_reasoning_effort"] = settings["reasoning_effort"]
    if settings["alpha_vantage_min_interval_seconds"] is not None:
        config["alpha_vantage_min_interval_seconds"] = float(settings["alpha_vantage_min_interval_seconds"])

    config["data_vendors"] = {
        "core_stock_apis": "alpha_vantage" if os.getenv("ALPHA_VANTAGE_API_KEY") else "yfinance,alpha_vantage",
        "technical_indicators": "alpha_vantage" if os.getenv("ALPHA_VANTAGE_API_KEY") else "yfinance,alpha_vantage",
        "fundamental_data": "alpha_vantage" if os.getenv("ALPHA_VANTAGE_API_KEY") else "yfinance,alpha_vantage",
        "news_data": "alpha_vantage" if os.getenv("ALPHA_VANTAGE_API_KEY") else "yfinance,alpha_vantage",
    }

    ta = TradingAgentsGraph(debug=True, config=config)
    _, decision = ta.propagate("NVDA", "2024-05-10")
    print(decision)


if __name__ == "__main__":
    main()
