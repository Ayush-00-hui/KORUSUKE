"""OpenAI-compatible providers for llama.cpp server, remote LAN servers, and future DGX Spark."""

from __future__ import annotations

import json
import os
import threading
import time

import httpx

from korusuke.ai.base import (
    AIContext,
    AIProvider,
    ResponseValidator,
    StreamingJsonReplyExtractor,
    TokenCallback,
)
from korusuke.models import AIResponse


class OpenAICompatibleProvider(AIProvider):
    """Streaming httpx client for any OpenAI-compatible /chat/completions endpoint."""

    name = "remote"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str | None = None,
        timeout_seconds: float = 45.0,
        temperature: float = 0.7,
        max_tokens: int = 512,
        stream: bool = True,
        provider_name: str = "remote",
    ) -> None:
        self.name = provider_name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.stream_enabled = stream
        self._client = httpx.Client(timeout=httpx.Timeout(timeout_seconds, connect=5.0))
        self._lock = threading.RLock()
        self._active_cancel: threading.Event | None = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            token = os.getenv(self.api_key_env, "").strip()
            if token:
                headers["Authorization"] = f"Bearer {token}"
        return headers

    def list_models(self) -> list[str]:
        try:
            resp = self._client.get(f"{self.base_url}/models", headers=self._headers())
            if resp.status_code < 400:
                return [m.get("id", "") for m in resp.json().get("data", []) if m.get("id")]
        except httpx.HTTPError:
            pass
        return []

    def switch_model(self, model: str) -> tuple[bool, str]:
        target = model.strip()
        if not target:
            return False, "Model name cannot be empty."
        with self._lock:
            self.model = target
        return True, f"Switched {self.name} target model to '{target}'."

    def cancel_active(self) -> None:
        with self._lock:
            if self._active_cancel is not None:
                self._active_cancel.set()

    def health_check(self) -> tuple[bool, str]:
        try:
            resp = self._client.get(f"{self.base_url}/models", headers=self._headers())
            if resp.status_code < 400:
                return True, f"{self.name} endpoint reachable ({self.base_url})."
            return False, f"{self.name} returned HTTP {resp.status_code}."
        except httpx.HTTPError as exc:
            return False, f"{self.name} unreachable at {self.base_url}: {exc}"

    def _build_messages(self, context: AIContext) -> list[dict[str, str]]:
        messages = [{"role": "system", "content": context.system_prompt}]
        if context.memory_summary:
            messages.append({"role": "system", "content": f"Earlier conversation summary: {context.memory_summary}"})
        for msg in context.history:
            messages.append({"role": msg.role, "content": msg.content})
        messages.append({"role": "user", "content": context.user_text})
        return messages

    def generate(self, context: AIContext) -> AIResponse:
        if self.stream_enabled and context.stream:
            return self.generate_stream(context, on_token=context.on_token, cancel_event=context.cancel_event)
        messages = self._build_messages(context)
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
        return ResponseValidator.validate_raw(
            raw_content,
            provider_name=self.name,
            latency_ms=latency_ms,
            model_used=self.model,
            ttft_ms=latency_ms,
        )

    def generate_stream(
        self,
        context: AIContext,
        on_token: TokenCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> AIResponse:
        cb = on_token or context.on_token
        ev = cancel_event or context.cancel_event or threading.Event()
        with self._lock:
            self._active_cancel = ev

        payload = {
            "model": self.model,
            "messages": self._build_messages(context),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
        }
        t0 = time.perf_counter()
        ttft_ms = 0.0
        chunks: list[str] = []
        cancelled = False
        extractor = StreamingJsonReplyExtractor()

        try:
            with self._client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if ev.is_set():
                        cancelled = True
                        break
                    if not line:
                        continue
                    data_line = line[5:].strip() if line.startswith("data:") else line.strip()
                    if data_line == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_line)
                    except json.JSONDecodeError:
                        continue
                    delta = (
                        obj.get("choices", [{}])[0].get("delta", {}).get("content", "")
                        if obj.get("choices")
                        else ""
                    )
                    if delta:
                        if ttft_ms == 0.0:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        chunks.append(delta)
                        if cb is not None:
                            tok = extractor.feed(delta)
                            if tok:
                                cb(tok)
        finally:
            with self._lock:
                if self._active_cancel is ev:
                    self._active_cancel = None

        latency_ms = (time.perf_counter() - t0) * 1000.0
        raw_content = "".join(chunks)
        eval_count = max(1, len(raw_content) // 4) if raw_content else 0
        tps = round(eval_count / max(0.001, latency_ms / 1000.0), 1) if eval_count else 0.0
        validated = ResponseValidator.validate_raw(
            raw_content,
            provider_name=self.name,
            latency_ms=latency_ms,
            model_used=self.model,
            ttft_ms=ttft_ms or latency_ms,
            tokens_per_second=tps,
            eval_count=eval_count,
            cancelled=cancelled,
        )
        if cb is not None and not cancelled and not extractor.emitted_any and validated.reply:
            cb(validated.reply)
        return validated

    def close(self) -> None:
        self.cancel_active()
        self._client.close()


class LlamaCppProvider(OpenAICompatibleProvider):
    """Local llama.cpp llama-server OpenAI-compatible provider."""

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("provider_name", "llamacpp")
        kwargs.setdefault("base_url", "http://127.0.0.1:8080/v1")
        kwargs.setdefault("model", "local-model")
        super().__init__(**kwargs)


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
