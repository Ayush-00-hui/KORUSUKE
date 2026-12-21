"""Local Ollama HTTP provider targeting small quantized 1-3B models."""

from __future__ import annotations

import logging
import time

import httpx

from korusuke.ai.base import AIContext, AIProvider, ResponseValidator
from korusuke.models import AIResponse

logger = logging.getLogger(__name__)

# Hardware-friendly recommendations for GTX 1650 (4 GB VRAM) + tight system RAM.
RECOMMENDED_MODELS = [
    ("qwen2.5:1.5b-instruct-q4_K_M", "~1.0 GB", "Best balance of English + Hinglish speed on 4 GB VRAM"),
    ("llama3.2:1b-instruct-q4_K_M", "~0.8 GB", "Lowest memory footprint; fast CPU/GPU fallback"),
    ("gemma2:2b-instruct-q4_K_M", "~1.6 GB", "Good reasoning quality if system RAM is freed up"),
]


class OllamaProvider(AIProvider):
    """Lightweight REST client for a locally running Ollama daemon (no ollama SDK required)."""

    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:1.5b-instruct-q4_K_M",
        timeout_seconds: float = 30.0,
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = httpx.Client(timeout=timeout_seconds)

    def health_check(self) -> tuple[bool, str]:
        try:
            resp = self._client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            if self.model in models or any(m.startswith(self.model.split(":")[0]) for m in models):
                return True, f"Ollama online with model '{self.model}'."
            return False, f"Ollama online, but '{self.model}' is not pulled. Installed: {models or 'none'}"
        except httpx.HTTPError as exc:
            return False, f"Ollama unreachable at {self.base_url}: {exc}"

    def generate(self, context: AIContext) -> AIResponse:
        messages = [{"role": "system", "content": context.system_prompt}]
        for msg in context.history:
            messages.append({"role": msg.role, "content": msg.content})
        messages.append({"role": "user", "content": context.user_text})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        t0 = time.perf_counter()
        resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
        resp.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()
        raw_content = data.get("message", {}).get("content", "")
        return ResponseValidator.validate_raw(raw_content, provider_name=self.name, latency_ms=latency_ms)

    def close(self) -> None:
        self._client.close()
