import os

_HAS_ALPHA_VANTAGE_KEY = bool(os.getenv("ALPHA_VANTAGE_API_KEY"))
_DEFAULT_MARKET_DATA_VENDOR = (
    "alpha_vantage" if _HAS_ALPHA_VANTAGE_KEY else "yfinance,alpha_vantage"
)

DEFAULT_CONFIG = {
    "project_dir": os.path.abspath(os.path.join(os.path.dirname(__file__), ".")),
    "results_dir": os.getenv("TRADINGAGENTS_RESULTS_DIR", "./results"),
    "data_cache_dir": os.path.join(
        os.path.abspath(os.path.join(os.path.dirname(__file__), ".")),
        "dataflows/data_cache",
    ),
    # LLM settings
    "llm_provider": "openai",
    "deep_think_llm": "gpt-5.2",
    "quick_think_llm": "gpt-5-mini",
    "backend_url": "https://api.openai.com/v1",
    "historical_mode": False,
    "llm_timeout_seconds": None,
    "llm_max_retries": None,
    "graph_execution_mode": "full",  # full, compressed, minimal, direct
    "enable_current_date_fast_analysts": True,
    "enable_current_date_investment_short_circuit": True,
    "enable_current_date_risk_short_circuit": True,
    "enable_current_date_independent_macro_news": False,
    "enable_learning_context": True,
    "meta_model_path": os.getenv(
        "TRADINGAGENTS_META_MODEL_PATH", "./results/learning/meta_model.json"
    ),
    "experiments_dir": os.getenv("TRADINGAGENTS_EXPERIMENTS_DIR", "./experiments"),
    # Provider-specific thinking configuration
    "google_thinking_level": None,      # "high", "minimal", etc.
    "openai_reasoning_effort": None,    # "medium", "high", "low"
    "openai_temperature": None,
    "openai_top_p": None,
    "openai_seed": None,
    "anthropic_effort": None,           # "high", "medium", "low"
    # Debate and discussion settings
    "max_debate_rounds": 1,
    "max_risk_discuss_rounds": 1,
    "max_recur_limit": 100,
    "alpha_vantage_min_interval_seconds": float(
        os.getenv("ALPHA_VANTAGE_MIN_INTERVAL_SECONDS", "12")
    ),
    "sec_api_user_agent": os.getenv("SEC_API_USER_AGENT"),
    # Data vendor configuration
    # Category-level configuration (default for all tools in category)
    "data_vendors": {
        "core_stock_apis": _DEFAULT_MARKET_DATA_VENDOR,       # Options: alpha_vantage, yfinance
        "technical_indicators": _DEFAULT_MARKET_DATA_VENDOR,  # Options: alpha_vantage, yfinance
        "fundamental_data": _DEFAULT_MARKET_DATA_VENDOR,      # Options: alpha_vantage, yfinance
        "news_data": _DEFAULT_MARKET_DATA_VENDOR,             # Options: alpha_vantage, yfinance
    },
    # Tool-level configuration (takes precedence over category-level)
    "tool_vendors": {
        # Example: "get_stock_data": "alpha_vantage",  # Override category default
    },
}
