"""Optional cloud API provider (OpenAI-compatible REST endpoint)."""

from __future__ import annotations

import os

from korusuke.ai.remote_provider import OpenAICompatibleProvider


class CloudAPIProvider(OpenAICompatibleProvider):
    """Connects to an optional cloud LLM API when an API key env var is supplied."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("provider_name", "cloud")
        super().__init__(**kwargs)

    def health_check(self) -> tuple[bool, str]:
        if self.api_key_env and not os.getenv(self.api_key_env, "").strip():
            return False, f"Cloud API key missing (set env var {self.api_key_env})."
        return super().health_check()
