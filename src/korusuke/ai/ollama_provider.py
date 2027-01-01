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
from korusuke.ai.model_manager import (
    DEFAULT_MODEL_PROFILES,
    ProviderCapability,
    select_best_model_for_vram,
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
        health_cache_ttl: float = 15.0,
        max_concurrent: int = 1,
        max_retries: int = 1,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.stream_enabled = stream
        self._health_cache_ttl = max(0.0, float(health_cache_ttl))
        self._health_cache: tuple[float, tuple[bool, str]] | None = None
        self._cap_cache: tuple[float, ProviderCapability] | None = None
        self._concurrency_sem = threading.BoundedSemaphore(max(1, int(max_concurrent)))
        self._max_retries = max(0, min(2, int(max_retries)))
        self._client = httpx.Client(timeout=httpx.Timeout(timeout_seconds, connect=5.0))
        self._lock = threading.RLock()
        self._active_cancel: threading.Event | None = None

    def invalidate_cache(self) -> None:
        with self._lock:
            self._health_cache = None
            self._cap_cache = None

    def list_models(self) -> list[str]:
        try:
            resp = self._client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            models = list(resp.json().get("models", []))
            with self._lock:
                if not hasattr(self, "_digest_cache"):
                    self._digest_cache: dict[str, str] = {}
                for m in models:
                    nm = str(m.get("name") or "")
                    dg = str(m.get("digest") or "")[:12]
                    if nm and dg:
                        self._digest_cache[nm] = dg
            return [m.get("name", "") for m in models if m.get("name")]
        except httpx.HTTPError:
            return []

    def get_model_digest(self, model_name: str = "") -> str:
        target = (model_name or self.model).strip()
        with self._lock:
            dmap = getattr(self, "_digest_cache", {})
            if target in dmap:
                return dmap[target]
        self.list_models()
        with self._lock:
            return getattr(self, "_digest_cache", {}).get(target, "")

    def warmup_model_async(self, model_name: str = "") -> None:
        """Non-blocking keep-alive warmup for the selected fast companion model."""
        target = (model_name or self.model).strip()
        if not target:
            return

        def _warm() -> None:
            try:
                self._client.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": target,
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": False,
                        "keep_alive": self.keep_alive,
                        "options": {"num_predict": 1, "num_ctx": max(512, self.num_ctx)},
                    },
                    timeout=30.0,
                )
            except Exception:
                logger.debug("Async Ollama warmup skipped for '%s'", target)

        threading.Thread(target=_warm, daemon=True, name=f"ollama-warm-{target[:16]}").start()

    def list_running_models(self) -> list[dict[str, Any]]:
        try:
            resp = self._client.get(f"{self.base_url}/api/ps")
            resp.raise_for_status()
            return list(resp.json().get("models", []))
        except httpx.HTTPError:
            return []

    def unload_model(self, model_name: str = "") -> tuple[bool, str]:
        target = (model_name or self.model).strip()
        if not target:
            return False, "No model specified to unload."
        try:
            resp = self._client.post(
                f"{self.base_url}/api/chat",
                json={"model": target, "messages": [], "keep_alive": 0, "stream": False},
            )
            resp.raise_for_status()
            return True, f"Unloaded '{target}' from GPU/RAM (keep_alive=0)."
        except httpx.HTTPError as exc:
            return False, f"Failed to unload '{target}': {exc}"

    def switch_model(self, model: str) -> tuple[bool, str]:
        target = model.strip()
        if not target:
            return False, "Model name cannot be empty."
        installed = self.list_models()
        with self._lock:
            self.model = target
            self._health_cache = None
            self._cap_cache = None
        if not installed:
            return False, f"Switched target model to '{target}', but Ollama appears offline."
        if target in installed or any(m.startswith(target.split(":")[0] + ":") for m in installed):
            return True, f"Active Ollama model switched to '{target}'."
        return False, f"Model '{target}' is not pulled yet. Installed: {', '.join(installed)}"

    def recommend_for_vram(self, available_vram_mb: int) -> str:
        """Choose the best installed model profile for the machine's current VRAM budget."""
        installed = self.list_models()
        prof = select_best_model_for_vram(available_vram_mb, installed, preferred_baseline=self.model)
        return prof.name

    def discover_capabilities(self, force_refresh: bool = False) -> ProviderCapability:
        now = time.monotonic()
        with self._lock:
            if not force_refresh and self._cap_cache is not None:
                ts, cached = self._cap_cache
                if (now - ts) < self._health_cache_ttl and cached.model == self.model:
                    return cached

        installed = self.list_models()
        reachable = bool(installed) or self.health_check()[0]
        model_installed = self.model in installed or any(m == self.model.split(":")[0] for m in installed)
        supports_tools = True
        ctx_len = self.num_ctx
        quant = ""
        family = ""
        if model_installed:
            try:
                show = self._client.post(f"{self.base_url}/api/show", json={"name": self.model})
                if show.status_code == 200:
                    sdata = show.json()
                    details = sdata.get("details", {}) or {}
                    quant = str(details.get("quantization_level") or "")
                    family = str(details.get("family") or "")
                    caps = [str(c).lower() for c in (sdata.get("capabilities") or [])]
                    if caps:
                        supports_tools = "tools" in caps
                    model_info = sdata.get("model_info", {}) or {}
                    for k, v in model_info.items():
                        if k.endswith("context_length") and isinstance(v, int) and v > 0:
                            ctx_len = v
                            break
            except httpx.HTTPError:
                pass

        cap = ProviderCapability(
            provider=self.name,
            model=self.model,
            reachable=reachable,
            model_installed=model_installed,
            supports_native_tools=supports_tools,
            supports_streaming=True,
            context_length=ctx_len,
            quantization_level=quant,
            family=family,
            installed_models=installed,
            checked_at=now,
        )
        with self._lock:
            self._cap_cache = (now, cap)
        return cap

    def health_check(self, force_refresh: bool = False) -> tuple[bool, str]:
        now = time.monotonic()
        with self._lock:
            if not force_refresh and self._health_cache is not None:
                ts, cached = self._health_cache
                if (now - ts) < self._health_cache_ttl:
                    return cached
        try:
            resp = self._client.get(f"{self.base_url}/api/tags")
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            if self.model in models or any(m == self.model.split(":")[0] for m in models):
                res = (True, f"Ollama online with model '{self.model}'.")
            else:
                res = (False, f"Ollama online, but '{self.model}' is not pulled. Installed: {models or 'none'}")
        except httpx.HTTPError as exc:
            res = (False, f"Ollama unreachable at {self.base_url}: {exc}")
        with self._lock:
            self._health_cache = (now, res)
        return res

    def cancel_active(self) -> None:
        with self._lock:
            if self._active_cancel is not None:
                self._active_cancel.set()

    def _build_messages(self, context: AIContext) -> list[dict[str, str]]:
        # Fold context into a single system message so smaller local models (3B)
        # never misinterpret secondary system blocks as a summarization prompt.
        sys_parts = [context.system_prompt.strip()]
        if context.memory_summary:
            sys_parts.append(
                f"Background notes (context only — do NOT summarize these; reply directly to the latest user message):\n{context.memory_summary}"
            )
        if context.working_memory_context:
            sys_parts.append(f"Active working context:\n{context.working_memory_context}")
        messages = [{"role": "system", "content": "\n\n".join(p for p in sys_parts if p)}]
        for msg in context.history:
            messages.append({"role": msg.role, "content": msg.content})
        messages.append({"role": "user", "content": context.user_text})
        return messages

    def generate(self, context: AIContext) -> AIResponse:
        if self.stream_enabled and context.stream:
            return self.generate_stream(context, on_token=context.on_token, cancel_event=context.cancel_event)
        return self._generate_sync(context)

    def _post_with_retry(self, payload: dict[str, Any], cancel_event: threading.Event | None) -> httpx.Response:
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise httpx.ReadTimeout("Cancelled before request")
            try:
                resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
                return resp
            except (httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                last_exc = exc
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code not in {502, 503, 504}:
                    raise
                if attempt >= self._max_retries:
                    raise
                time.sleep(0.15)
        assert last_exc is not None
        raise last_exc

    def _generate_sync(self, context: AIContext) -> AIResponse:
        use_native_tools = bool(context.tool_schemas and context.allow_tools)
        target_model = context.model_override.strip() or self.model
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": self._build_messages(context),
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
                "num_ctx": max(512, context.num_ctx or self.num_ctx),
            },
        }
        if use_native_tools:
            payload["tools"] = context.tool_schemas
        else:
            payload["format"] = "json"

        t0 = time.perf_counter()
        with self._concurrency_sem:
            resp = self._post_with_retry(payload, context.cancel_event)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        data = resp.json()
        msg = data.get("message", {}) or {}
        raw_content = str(msg.get("content") or "")
        # Retry once without JSON grammar constraint if a 3B model returned an empty string in chat mode.
        if not use_native_tools and not raw_content.strip() and (context.cancel_event is None or not context.cancel_event.is_set()):
            retry_payload = {k: v for k, v in payload.items() if k != "format"}
            with self._concurrency_sem:
                retry_resp = self._post_with_retry(retry_payload, context.cancel_event)
            rdata = retry_resp.json()
            rmsg = rdata.get("message", {}) or {}
            raw_content = str(rmsg.get("content") or "")
            if raw_content.strip():
                data = rdata
                msg = rmsg
        native_calls = ResponseValidator._validate_tool_calls(msg.get("tool_calls"))
        if native_calls and not raw_content.strip():
            raw_content = json.dumps({"reply": "", "emotion": "thinking"})
        eval_count = int(data.get("eval_count") or 0)
        eval_dur_ns = int(data.get("eval_duration") or 0)
        tps = round((eval_count / (eval_dur_ns / 1e9)), 1) if eval_count > 0 and eval_dur_ns > 0 else 0.0
        validated = ResponseValidator.validate_raw(
            raw_content,
            provider_name=self.name,
            latency_ms=latency_ms,
            model_used=target_model,
            ttft_ms=latency_ms,
            tokens_per_second=tps,
            eval_count=eval_count,
        )
        if native_calls:
            seen = {(tc.tool, json.dumps(tc.args, sort_keys=True)) for tc in validated.tool_calls}
            for nc in native_calls:
                key = (nc.tool, json.dumps(nc.args, sort_keys=True))
                if key not in seen:
                    validated.tool_calls.append(nc)
        return validated

    def generate_json_raw(self, system_prompt: str, user_text: str) -> str:
        """Request low-temperature structured JSON directly from Ollama without AIResponse stripping."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            "stream": False,
            "format": "json",
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0.1, "num_predict": 512, "num_ctx": max(2048, self.num_ctx)},
        }
        with self._concurrency_sem:
            resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str((data.get("message") or {}).get("content") or "")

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

        use_native_tools = bool(context.tool_schemas and context.allow_tools)
        target_model = context.model_override.strip() or self.model
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": self._build_messages(context),
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
                "num_ctx": max(512, context.num_ctx or self.num_ctx),
            },
        }
        if use_native_tools:
            payload["tools"] = context.tool_schemas
        else:
            payload["format"] = "json"

        t0 = time.perf_counter()
        ttft_ms = 0.0
        chunks: list[str] = []
        raw_native_calls: list[dict[str, Any]] = []
        eval_count = 0
        eval_dur_ns = 0
        cancelled = False
        extractor = StreamingJsonReplyExtractor()

        with self._concurrency_sem:
            try:
                for attempt in range(self._max_retries + 1):
                    if ev.is_set():
                        cancelled = True
                        break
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
                                msg = obj.get("message", {}) or {}
                                if isinstance(msg.get("tool_calls"), list):
                                    raw_native_calls.extend(msg["tool_calls"])
                                delta = msg.get("content", "")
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
                        break
                    except (httpx.TimeoutException, httpx.HTTPStatusError) as exc:
                        # Retry transient timeout/50x failure only if zero chunks received yet; fail fast on ConnectError.
                        if chunks or attempt >= self._max_retries:
                            raise
                        if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code not in {502, 503, 504}:
                            raise
                        time.sleep(0.15)
            finally:
                with self._lock:
                    if self._active_cancel is ev:
                        self._active_cancel = None

        latency_ms = (time.perf_counter() - t0) * 1000.0
        raw_content = "".join(chunks)
        # Retry once without JSON grammar constraint if a 3B model returned empty content in chat mode.
        if (
            not cancelled
            and not use_native_tools
            and not raw_native_calls
            and not raw_content.strip()
            and not ev.is_set()
        ):
            retry_payload = {k: v for k, v in payload.items() if k != "format"}
            retry_payload["stream"] = False
            try:
                with self._concurrency_sem:
                    rresp = self._post_with_retry(retry_payload, ev)
                rdata = rresp.json()
                rmsg = rdata.get("message", {}) or {}
                rc = str(rmsg.get("content") or "")
                if rc.strip():
                    raw_content = rc
                    eval_count = int(rdata.get("eval_count") or eval_count)
                    eval_dur_ns = int(rdata.get("eval_duration") or eval_dur_ns)
                    latency_ms = (time.perf_counter() - t0) * 1000.0
            except Exception:
                pass
        native_calls = ResponseValidator._validate_tool_calls(raw_native_calls)
        if native_calls and not raw_content.strip():
            raw_content = json.dumps({"reply": "", "emotion": "thinking"})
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
            model_used=target_model,
            ttft_ms=ttft_ms or latency_ms,
            tokens_per_second=tps,
            eval_count=eval_count,
            cancelled=cancelled,
        )
        if native_calls:
            seen = {(tc.tool, json.dumps(tc.args, sort_keys=True)) for tc in validated.tool_calls}
            for nc in native_calls:
                key = (nc.tool, json.dumps(nc.args, sort_keys=True))
                if key not in seen:
                    validated.tool_calls.append(nc)
        # If stream returned plain text without JSON wrapper, emit remaining reply to callback.
        if cb is not None and not cancelled and not extractor.emitted_any and validated.reply:
            cb(validated.reply)
        return validated

    def generate_json_raw(self, system_prompt: str, user_text: str) -> str:
        """Request low-temperature structured JSON directly from Ollama without AIResponse stripping."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            "stream": False,
            "format": "json",
            "keep_alive": self.keep_alive,
            "options": {"temperature": 0.1, "num_predict": 512, "num_ctx": max(2048, self.num_ctx)},
        }
        with self._concurrency_sem:
            resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return str((data.get("message") or {}).get("content") or "")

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
