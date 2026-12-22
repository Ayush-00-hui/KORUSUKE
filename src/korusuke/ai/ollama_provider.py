"""Local Ollama HTTP provider with streaming, cancellation, TTFT/TPS telemetry, and model switching."""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any

import httpx

from korusuke.ai.base import (
    AIContext,
    AIProvider,
    ResponseValidator,
    StreamingJsonReplyExtractor,
    TokenCallback,
)
from korusuke.models import AIResponse, ChatMessage

logger = logging.getLogger(__name__)

# Tiered model recommendations matched to actual hardware profiles.
RECOMMENDED_MODELS = [
    ("qwen2.5:7b-instruct-q4_K_M", "~4.7 GB", "Primary for RTX 5070 (8 GB VRAM): strong English, Hinglish & JSON tool-calling"),
    ("qwen2.5:3b-instruct-q4_K_M", "~1.9 GB", "Balanced/fast for 4-8 GB VRAM: leaves generous VRAM for GPU speech pipeline"),
    ("qwen2.5:1.5b-instruct-q4_K_M", "~1.0 GB", "Ultra-light fallback for GTX 1650 (4 GB VRAM) or CPU-only systems"),
]


class OllamaProvider(AIProvider):
    """Streaming REST client for a locally running Ollama daemon with cancellation and metrics."""

    name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:7b-instruct-q4_K_M",
        timeout_seconds: float = 45.0,
        temperature: float = 0.7,
        max_tokens: int = 512,
        num_ctx: int = 4096,
        keep_alive: str = "5m",
        stream: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.stream_enabled = stream
        self._client = httpx.Client(timeout=httpx.Timeout(timeout_seconds, connect=5.0))
        self._lock = threading.RLock()
        self._active_cancel: threading.Event | None = None

    def list_models(self) -> list[str]:
        try:
            resp = self._client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            return [m.get("name", "") for m in resp.json().get("models", []) if m.get("name")]
        except httpx.HTTPError:
            return []

    def list_running_models(self) -> list[dict[str, Any]]:
        try:
            resp = self._client.get(f"{self.base_url}/api/ps")
            resp.raise_for_status()
            return list(resp.json().get("models", []))
        except httpx.HTTPError:
            return []

    def switch_model(self, model: str) -> tuple[bool, str]:
        target = model.strip()
        if not target:
            return False, "Model name cannot be empty."
        installed = self.list_models()
        with self._lock:
            self.model = target
        if not installed:
            return False, f"Switched target model to '{target}', but Ollama appears offline."
        if target in installed or any(m.startswith(target.split(":")[0] + ":") for m in installed):
            return True, f"Active Ollama model switched to '{target}'."
        return False, f"Model '{target}' is not pulled yet. Installed: {', '.join(installed)}"

    def health_check(self) -> tuple[bool, str]:
        try:
            resp = self._client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            if self.model in models or any(m == self.model.split(":")[0] for m in models):
                return True, f"Ollama online with model '{self.model}'."
            return False, f"Ollama online, but '{self.model}' is not pulled. Installed: {models or 'none'}"
        except httpx.HTTPError as exc:
            return False, f"Ollama unreachable at {self.base_url}: {exc}"

    def cancel_active(self) -> None:
        with self._lock:
            if self._active_cancel is not None:
                self._active_cancel.set()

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
        return self._generate_sync(context)

    def _generate_sync(self, context: AIContext) -> AIResponse:
        payload = {
            "model": self.model,
            "messages": self._build_messages(context),
            "stream": False,
            "format": "json",
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
                "num_ctx": max(512, context.num_ctx or self.num_ctx),
            },
        }
        t0 = time.perf_counter()
        resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
        resp.raise_for_status()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()
        raw_content = data.get("message", {}).get("content", "")
        eval_count = int(data.get("eval_count") or 0)
        eval_dur_ns = int(data.get("eval_duration") or 0)
        tps = round((eval_count / (eval_dur_ns / 1e9)), 1) if eval_count > 0 and eval_dur_ns > 0 else 0.0
        return ResponseValidator.validate_raw(
            raw_content,
            provider_name=self.name,
            latency_ms=latency_ms,
            model_used=self.model,
            ttft_ms=latency_ms,
            tokens_per_second=tps,
            eval_count=eval_count,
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
            "stream": True,
            "format": "json",
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
                "num_ctx": max(512, context.num_ctx or self.num_ctx),
            },
        }
        t0 = time.perf_counter()
        ttft_ms = 0.0
        chunks: list[str] = []
        eval_count = 0
        eval_dur_ns = 0
        cancelled = False
        extractor = StreamingJsonReplyExtractor()

        try:
            with self._client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if ev.is_set():
                        cancelled = True
                        break
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    delta = obj.get("message", {}).get("content", "")
                    if delta:
                        if ttft_ms == 0.0:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        chunks.append(delta)
                        if cb is not None:
                            tok = extractor.feed(delta)
                            if tok:
                                cb(tok)
                    if obj.get("done"):
                        eval_count = int(obj.get("eval_count") or 0)
                        eval_dur_ns = int(obj.get("eval_duration") or 0)
                        break
        finally:
            with self._lock:
                if self._active_cancel is ev:
                    self._active_cancel = None

        latency_ms = (time.perf_counter() - t0) * 1000.0
        raw_content = "".join(chunks)
        if eval_count == 0 and raw_content:
            eval_count = max(1, len(raw_content) // 4)
        tps = 0.0
        if eval_count > 0 and eval_dur_ns > 0:
            tps = round(eval_count / (eval_dur_ns / 1e9), 1)
        elif eval_count > 0 and latency_ms > 0:
            tps = round(eval_count / (latency_ms / 1000.0), 1)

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
        # If stream returned plain text without JSON wrapper, emit remaining reply to callback.
        if cb is not None and not cancelled and not extractor.emitted_any and validated.reply:
            cb(validated.reply)
        return validated

    def summarize_messages(self, messages: list[ChatMessage]) -> str:
        if not messages:
            return ""
        transcript = "\n".join(f"{m.role}: {m.content[:240]}" for m in messages[-16:])
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Summarize this conversation in 2-3 concise sentences preserving user facts, projects, and active tasks.",
                },
                {"role": "user", "content": transcript},
            ],
            "stream": False,
            "keep_alive": self.keep_alive,
            # Match chat num_ctx so Ollama never evicts/reallocates the KV-cache context buffer.
            "options": {"temperature": 0.2, "num_predict": 140, "num_ctx": self.num_ctx},
        }
        try:
            resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            summary = str(resp.json().get("message", {}).get("content", "")).strip()
            if summary:
                return summary[:600]
        except Exception:
            pass
        return super().summarize_messages(messages)

    def close(self) -> None:
        self.cancel_active()
        self._client.close()
