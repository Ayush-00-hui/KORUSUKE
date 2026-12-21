"""Factory for instantiating configured AI providers."""

from __future__ import annotations

import logging

from korusuke.ai.base import AIProvider
from korusuke.ai.cloud_provider import CloudAPIProvider
from korusuke.ai.mock_provider import MockAIProvider
from korusuke.ai.ollama_provider import OllamaProvider
from korusuke.ai.remote_provider import DGXSparkProvider, RemoteServerProvider
from korusuke.config import AISettings

logger = logging.getLogger(__name__)


def create_provider(ai_settings: AISettings, name_override: str | None = None) -> AIProvider:
    """Create the requested AIProvider instance without downloading models."""
    selected = (name_override or ai_settings.provider).lower()
    if selected == "mock":
        return MockAIProvider()
    if selected == "ollama":
        return OllamaProvider(
            base_url=ai_settings.ollama.base_url,
            model=ai_settings.ollama.model,
            timeout_seconds=ai_settings.timeout_seconds,
            temperature=ai_settings.temperature,
            max_tokens=ai_settings.max_tokens,
        )
    if selected == "remote":
        return RemoteServerProvider(
            base_url=ai_settings.remote.base_url,
            model=ai_settings.remote.model,
            api_key_env=ai_settings.remote.api_key_env,
            timeout_seconds=ai_settings.timeout_seconds,
            temperature=ai_settings.temperature,
            max_tokens=ai_settings.max_tokens,
        )
    if selected == "dgx_spark":
        return DGXSparkProvider(
            base_url=ai_settings.dgx_spark.base_url,
            model=ai_settings.dgx_spark.model,
            api_key_env=ai_settings.dgx_spark.api_key_env,
            timeout_seconds=ai_settings.timeout_seconds,
            temperature=ai_settings.temperature,
            max_tokens=ai_settings.max_tokens,
        )
    if selected == "cloud":
        return CloudAPIProvider(
            base_url=ai_settings.cloud.base_url,
            model=ai_settings.cloud.model,
            api_key_env=ai_settings.cloud.api_key_env,
            timeout_seconds=ai_settings.timeout_seconds,
            temperature=ai_settings.temperature,
            max_tokens=ai_settings.max_tokens,
        )
    logger.warning("Unknown AI provider '%s'; falling back to mock.", selected)
    return MockAIProvider()
