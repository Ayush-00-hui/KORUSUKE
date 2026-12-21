"""OpenAI-compatible providers for remote LAN servers and future DGX Spark backend."""

from __future__ import annotations

import os
import time

import httpx

from korusuke.ai.base import AIContext, AIProvider, ResponseValidator
from korusuke.models import AIResponse


class OpenAICompatibleProvider(AIProvider):
    """Generic lightweight httpx client for any OpenAI-compatible /chat/completions endpoint."""

    name = "remote"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str | None = None,
        timeout_seconds: float = 30.0,
        temperature: float = 0.7,
        max_tokens: int = 256,
        provider_name: str = "remote",
    ) -> None:
        self.name = provider_name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = httpx.Client(timeout=timeout_seconds)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            token = os.getenv(self.api_key_env, "").strip()
            if token:
                headers["Authorization"] = f"Bearer {token}"
        return headers

    def health_check(self) -> tuple[bool, str]:
        try:
            resp = self._client.get(f"{self.base_url}/models", headers=self._headers())
            if resp.status_code < 400:
                return True, f"{self.name} endpoint reachable ({self.base_url})."
            return False, f"{self.name} returned HTTP {resp.status_code}."
        except httpx.HTTPError as exc:
            return False, f"{self.name} unreachable at {self.base_url}: {exc}"

    def generate(self, context: AIContext) -> AIResponse:
        messages = [{"role": "system", "content": context.system_prompt}]
        for msg in context.history:
            messages.append({"role": msg.role, "content": msg.content})
        messages.append({"role": "user", "content": context.user_text})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        t0 = time.perf_counter()
        resp = self._client.post(
            f"{self.base_url}/chat/completions",
            headers=self._headers(),
            json=payload,
        )
        resp.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()
        raw_content = data["choices"][0]["message"]["content"]
        return ResponseValidator.validate_raw(raw_content, provider_name=self.name, latency_ms=latency_ms)

    def close(self) -> None:
        self._client.close()


class RemoteServerProvider(OpenAICompatibleProvider):
    """Remote homelab / LAN inference server (vLLM, llama.cpp server, LM Studio, etc.)."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("provider_name", "remote")
        super().__init__(**kwargs)


class DGXSparkProvider(OpenAICompatibleProvider):
    """Future NVIDIA DGX Spark backend using an OpenAI-compatible NIM / vLLM endpoint."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("provider_name", "dgx_spark")
        super().__init__(**kwargs)
