import os
from typing import Any, Optional

import httpx
from langchain_openai import ChatOpenAI

from .base_client import BaseLLMClient, normalize_content
from .validators import validate_model


class NormalizedChatOpenAI(ChatOpenAI):
    """ChatOpenAI with normalized content output.

    The Responses API returns content as a list of typed blocks
    (reasoning, text, etc.). This normalizes to string for consistent
    downstream handling.
    """

    def invoke(self, input, config=None, **kwargs):
        return normalize_content(super().invoke(input, config, **kwargs))

# Kwargs forwarded from user config to ChatOpenAI
_PASSTHROUGH_KWARGS = (
    "timeout", "max_retries", "reasoning_effort",
    "temperature", "top_p", "seed",
    "api_key", "callbacks", "http_client", "http_async_client",
)

# Provider base URLs and API key env vars
_PROVIDER_CONFIG = {
    "xai": ("https://api.x.ai/v1", "XAI_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),
}
_OFFICIAL_OPENAI_BASE_URLS = {
    "https://api.openai.com",
    "https://api.openai.com/v1",
}


def _normalize_base_url(base_url: Optional[str]) -> Optional[str]:
    if not base_url:
        return None
    return base_url.rstrip("/")


def _should_use_responses_api(provider: str, base_url: Optional[str]) -> bool:
    """Use Responses API only for native OpenAI endpoints."""
    if provider != "openai":
        return False

    normalized = _normalize_base_url(base_url)
    if normalized is None:
        return True

    return normalized in _OFFICIAL_OPENAI_BASE_URLS


def _get_proxy_override() -> Optional[str]:
    """Ignore malformed ALL_PROXY entries and fall back to HTTP(S)_PROXY."""
    all_proxy = os.environ.get("ALL_PROXY") or os.environ.get("all_proxy")
    if not all_proxy or not all_proxy.startswith("socks://"):
        return None

    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        proxy_url = os.environ.get(key)
        if proxy_url and proxy_url.startswith(("http://", "https://", "socks5://")):
            return proxy_url

    return ""


def _http_client_kwargs(*, disable_proxy: bool = False) -> dict[str, Any]:
    """Build httpx client kwargs that tolerate malformed proxy env vars."""
    if disable_proxy:
        return {"trust_env": False}

    proxy_override = _get_proxy_override()
    if proxy_override is None:
        return {"trust_env": True}

    client_kwargs: dict[str, Any] = {"trust_env": False}
    if proxy_override:
        client_kwargs["proxy"] = proxy_override
    return client_kwargs


def build_http_client(*, disable_proxy: bool = False) -> httpx.Client:
    """Create a sync httpx client matching the OpenAI client proxy behavior."""
    return httpx.Client(**_http_client_kwargs(disable_proxy=disable_proxy))


def build_http_async_client(*, disable_proxy: bool = False) -> httpx.AsyncClient:
    """Create an async httpx client matching the OpenAI client proxy behavior."""
    return httpx.AsyncClient(**_http_client_kwargs(disable_proxy=disable_proxy))


def models_probe_url(base_url: Optional[str]) -> str:
    normalized = _normalize_base_url(base_url) or "https://api.openai.com/v1"
    if normalized.endswith("/v1"):
        return f"{normalized}/models"
    return f"{normalized}/v1/models"


def validate_openai_compatible_auth(
    *,
    api_key: str,
    base_url: Optional[str],
    timeout_seconds: float = 15.0,
    disable_proxy: bool = False,
) -> None:
    if not api_key:
        raise RuntimeError("Missing API key for OpenAI-compatible auth probe.")

    headers = {"Authorization": f"Bearer {api_key}"}
    probe_url = models_probe_url(base_url)
    with build_http_client(disable_proxy=disable_proxy) as client:
        response = client.get(
            probe_url,
            headers=headers,
            timeout=timeout_seconds,
            follow_redirects=True,
        )
    if response.is_success:
        return

    body = (response.text or response.reason_phrase or "").lower()
    if "token_invalidated" in body or "authentication token has been invalidated" in body:
        raise RuntimeError(
            "Gateway authentication failed (token_invalidated). "
            "Refresh OPENAI_API_KEY or the configured gateway credentials."
        )
    if response.status_code in {401, 403}:
        raise RuntimeError(
            f"Gateway authentication failed with status {response.status_code}. "
            "Refresh OPENAI_API_KEY or the configured gateway credentials."
        )
    response.raise_for_status()


class OpenAIClient(BaseLLMClient):
    """Client for OpenAI, Ollama, OpenRouter, and xAI providers.

    For native OpenAI models, uses the Responses API (/v1/responses) which
    supports reasoning_effort with function tools across all model families
    (GPT-4.1, GPT-5). Third-party compatible providers (xAI, OpenRouter,
    Ollama) use standard Chat Completions.
    """

    def __init__(
        self,
        model: str,
        base_url: Optional[str] = None,
        provider: str = "openai",
        **kwargs,
    ):
        super().__init__(model, base_url, **kwargs)
        self.provider = provider.lower()

    def get_llm(self) -> Any:
        """Return configured ChatOpenAI instance."""
        llm_kwargs = {"model": self.model}
        disable_proxy = bool(self.kwargs.get("disable_proxy"))

        # Provider-specific base URL and auth
        if self.provider in _PROVIDER_CONFIG:
            base_url, api_key_env = _PROVIDER_CONFIG[self.provider]
            llm_kwargs["base_url"] = base_url
            if api_key_env:
                api_key = os.environ.get(api_key_env)
                if api_key:
                    llm_kwargs["api_key"] = api_key
            else:
                llm_kwargs["api_key"] = "ollama"
        elif self.base_url:
            llm_kwargs["base_url"] = self.base_url

        # Forward user-provided kwargs
        for key in _PASSTHROUGH_KWARGS:
            if key in self.kwargs:
                llm_kwargs[key] = self.kwargs[key]

        # `disable_proxy` is an app-level flag, not an OpenAI API parameter.
        if disable_proxy:
            llm_kwargs.setdefault("http_client", build_http_client(disable_proxy=True))
            llm_kwargs.setdefault("http_async_client", build_http_async_client(disable_proxy=True))
        elif "http_client" not in llm_kwargs and "http_async_client" not in llm_kwargs:
            llm_kwargs["http_client"] = build_http_client()
            llm_kwargs["http_async_client"] = build_http_async_client()

        # Native OpenAI: use Responses API for consistent behavior across
        # all model families. Third-party providers use Chat Completions.
        if _should_use_responses_api(self.provider, llm_kwargs.get("base_url")):
            llm_kwargs["use_responses_api"] = True

        return NormalizedChatOpenAI(**llm_kwargs)

    def validate_model(self) -> bool:
        """Validate model for the provider."""
        return validate_model(self.provider, self.model)
