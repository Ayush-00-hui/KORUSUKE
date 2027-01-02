"""Local LLM profiles, capability discovery, quantization-aware selection, and token budgeting."""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable

from korusuke.hardware import PerformanceMode, detect_gpu
from korusuke.models import ChatMessage


@dataclass(frozen=True)
class ModelProfile:
    """Validated local model configuration matched to GPU/RAM budget."""

    name: str
    params_b: float
    quantization: str
    approx_vram_mb: int
    context_cap: int
    supports_native_tools: bool = True
    role: str = "primary"  # "primary" | "balanced" | "light" | "workstation"
    notes: str = ""


DEFAULT_MODEL_PROFILES: tuple[ModelProfile, ...] = (
    ModelProfile(
        name="korusuke-hinglish:3b",
        params_b=3.1,
        quantization="Q8_0",
        approx_vram_mb=3280,
        context_cap=4096,
        supports_native_tools=True,
        role="balanced",
        notes="Fine-tuned Hinglish + tool-calling Qwen2.5-3B QLoRA companion brain.",
    ),
    ModelProfile(
        name="qwen2.5:7b-instruct-q4_K_M",
        params_b=7.6,
        quantization="Q4_K_M",
        approx_vram_mb=4800,
        context_cap=8192,
        supports_native_tools=True,
        role="primary",
        notes="RTX 5070 8GB baseline: strong English, Hindi/Hinglish, and tool calling.",
    ),
    ModelProfile(
        name="qwen2.5:3b-instruct-q4_K_M",
        params_b=3.1,
        quantization="Q4_K_M",
        approx_vram_mb=2000,
        context_cap=8192,
        supports_native_tools=True,
        role="balanced",
        notes="4-8GB VRAM balanced profile: preserves generous headroom for GPU STT/TTS.",
    ),
    ModelProfile(
        name="qwen2.5:1.5b-instruct-q4_K_M",
        params_b=1.5,
        quantization="Q4_K_M",
        approx_vram_mb=1100,
        context_cap=4096,
        supports_native_tools=True,
        role="light",
        notes="GTX 1650 (4GB) / Raspberry Pi 5 / CPU fallback profile.",
    ),
)


@dataclass(frozen=True)
class ProviderCapability:
    """Discovered runtime capability metadata from Ollama or remote provider."""

    provider: str
    model: str
    reachable: bool
    model_installed: bool
    supports_native_tools: bool = True
    supports_streaming: bool = True
    context_length: int = 4096
    quantization_level: str = ""
    family: str = ""
    installed_models: list[str] = field(default_factory=list)
    checked_at: float = field(default_factory=time.monotonic)


def estimate_tokens(text: str) -> int:
    """Fast conservative token estimator (~3.6 chars/token + whitespace buffer)."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / 3.6)))


def budget_history_messages(
    *,
    system_prompt: str,
    user_text: str,
    history: list[ChatMessage],
    memory_summary: str = "",
    working_memory_context: str = "",
    num_ctx: int = 4096,
    reserve_output_tokens: int = 512,
) -> tuple[list[ChatMessage], int]:
    """Trim oldest conversation messages so prompt tokens safely fit within `num_ctx`.

    Returns `(trimmed_history, estimated_prompt_tokens)`.
    """
    budget = max(512, int(num_ctx) - max(128, int(reserve_output_tokens)))
    fixed_tokens = (
        estimate_tokens(system_prompt)
        + estimate_tokens(user_text)
        + estimate_tokens(memory_summary)
        + estimate_tokens(working_memory_context)
        + 48  # framing overhead
    )
    remaining = max(0, budget - fixed_tokens)
    kept: list[ChatMessage] = []
    used = 0
    for msg in reversed(history):
        mtok = estimate_tokens(msg.content) + 8
        if kept and (used + mtok) > remaining:
            break
        if not kept and mtok > remaining:
            # Always preserve at least the latest turn truncated softly if needed.
            kept.append(msg)
            used += mtok
            break
        kept.append(msg)
        used += mtok
    kept.reverse()
    return kept, fixed_tokens + used


def select_best_model_for_vram(
    available_vram_mb: int,
    installed_models: list[str] | None = None,
    *,
    speech_headroom_mb: int = 1400,
    preferred_baseline: str = "qwen2.5:7b-instruct-q4_K_M",
    profiles: tuple[ModelProfile, ...] = DEFAULT_MODEL_PROFILES,
) -> ModelProfile:
    """Select the highest-quality profile that safely fits VRAM minus speech pipeline headroom.

    Prefers models already installed locally; never triggers downloads automatically.
    """
    usable_vram = max(0, int(available_vram_mb) - max(0, int(speech_headroom_mb)))
    installed = {m.strip().lower() for m in (installed_models or []) if m.strip()}

    fitting = [p for p in profiles if p.approx_vram_mb <= usable_vram]
    if not fitting:
        return profiles[-1]

    # Prefer baseline if it fits and is installed (or if installed list is empty).
    if installed:
        for p in fitting:
            if p.name.lower() in installed or any(m.startswith(p.name.split(":")[0].lower() + ":") for m in installed):
                if p.name.lower() == preferred_baseline.lower():
                    return p
        for p in fitting:
            if p.name.lower() in installed:
                return p
    for p in fitting:
        if p.name.lower() == preferred_baseline.lower():
            return p
    return fitting[0]


class ModelTier(str, Enum):
    """Logical model routing tiers matched to request complexity and VRAM budget."""

    FAST = "fast"
    BALANCED = "balanced"
    DEEP = "deep"
    VISION = "vision"


@dataclass(frozen=True)
class TierSelection:
    """Result returned by `TieredModelRouter.select_model`."""

    model: str
    tier: ModelTier
    reason: str
    switched: bool = False


class BrainProfile(str, Enum):
    """Explicit reversible R20.3 brain profiles (existing default stays LIGHTWEIGHT until owner approval)."""

    LIGHTWEIGHT = "lightweight"
    QUALITY = "quality"


class TieredModelRouter:
    """Selects fast compact local models or sticky deep 7B profile depending on active BrainProfile.

    Never auto-downloads models; strictly blocks shadow-only candidates from production fallback.
    """

    def __init__(self, brain_profile: BrainProfile | str = BrainProfile.LIGHTWEIGHT) -> None:
        self.brain_profile: BrainProfile = self._normalize_profile(brain_profile)

    @staticmethod
    def _normalize_profile(profile: BrainProfile | str | None) -> BrainProfile:
        val = (profile.value if isinstance(profile, BrainProfile) else str(profile or "lightweight")).strip().lower()
        return BrainProfile.QUALITY if val in {"quality", "7b_sticky", "sticky_7b"} else BrainProfile.LIGHTWEIGHT

    def set_brain_profile(self, profile: BrainProfile | str) -> BrainProfile:
        self.brain_profile = self._normalize_profile(profile)
        return self.brain_profile

    FAST_CANDIDATES: tuple[str, ...] = (
        "korusuke-companion-v3_1:3b",
        "korusuke-companion-v2_1:3b",
        "qwen2.5:1.5b-instruct-q4_K_M",
        "qwen2.5:3b-instruct-q4_K_M",
        "llama3.2:3b",
        "llama3.2:1b",
        "gemma2:2b",
        "phi3:mini",
    )
    DEEP_CANDIDATES: tuple[str, ...] = (
        "qwen2.5:7b-instruct-q4_K_M",
        "qwen2.5:7b",
        "llama3.1:8b",
        "mistral:7b",
    )
    # Phase R13.3 Layer D: Experimental shadow-only candidates (NEVER routed for live side effects).
    SHADOW_CANDIDATES: tuple[str, ...] = (
        "korusuke-companion-v4_4:3b",
    )
    VISION_CANDIDATES: tuple[str, ...] = (
        "qwen2.5vl",
        "qwen2-vl",
        "moondream",
        "llava",
        "llama3.2-vision",
        "minicpm-v",
    )

    @staticmethod
    def _match_installed(candidates: tuple[str, ...], installed_models: Iterable[str]) -> str | None:
        installed = [m.strip() for m in installed_models if m and m.strip()]
        low_map = {m.lower(): m for m in installed}
        for c in candidates:
            cl = c.lower()
            if cl in low_map:
                return low_map[cl]
            prefix = cl.split(":")[0]
            for il, orig in low_map.items():
                if il == prefix or il.startswith(prefix + ":"):
                    if ":1.5b" in cl and ":1.5b" not in il:
                        continue
                    if ":3b" in cl and ":3b" not in il:
                        continue
                    if ":7b" in cl and ":7b" not in il:
                        continue
                    return orig
        return None

    @classmethod
    def is_shadow_only(cls, model_name: str) -> bool:
        low = (model_name or "").strip().lower()
        return any(low == s.lower() for s in cls.SHADOW_CANDIDATES)

    def _safe_production_fallback(self, default_model: str, installed: list[str]) -> str:
        """Never allow a shadow-only candidate (e.g. V4.4) to leak via default_model fallback."""
        if default_model and not self.is_shadow_only(default_model):
            return default_model
        prod = self._match_installed(self.FAST_CANDIDATES, installed) or self._match_installed(self.DEEP_CANDIDATES, installed)
        return prod or ""

    def select_model(
        self,
        cognitive_mode: str,
        *,
        installed_models: Iterable[str],
        default_model: str,
        has_tools: bool = False,
        requires_vision: bool = False,
        free_vram_mib: float | None = None,
        brain_profile: BrainProfile | str | None = None,
    ) -> TierSelection:
        installed = [m.strip() for m in installed_models if m and m.strip() and not self.is_shadow_only(m)]
        mode = (cognitive_mode or "").strip().lower()
        safe_default = self._safe_production_fallback(default_model, installed)
        eff_profile = self._normalize_profile(brain_profile) if brain_profile is not None else self.brain_profile

        if requires_vision:
            vlm = self._match_installed(self.VISION_CANDIDATES, installed)
            if vlm:
                return TierSelection(model=vlm, tier=ModelTier.VISION, reason="vision model matched", switched=(vlm != default_model))
            return TierSelection(model=safe_default, tier=ModelTier.DEEP, reason="no local VLM pulled; safe production baseline retained", switched=(safe_default != default_model))

        # R20.3 QUALITY PROFILE: keep Qwen 7B resident for normal conversation & reasoning when VRAM allows
        # (eliminates costly 3B <-> 7B swaps on 8 GB GPUs; deterministic reflex still handles time/RAM/battery/apps!).
        if eff_profile == BrainProfile.QUALITY:
            vram_ok = (free_vram_mib is None) or (free_vram_mib >= 1000.0)
            deep = self._match_installed(self.DEEP_CANDIDATES, installed)
            if deep and vram_ok:
                return TierSelection(
                    model=deep,
                    tier=ModelTier.DEEP,
                    reason=f"quality profile: sticky resident '{deep}' selected for {mode or 'conversation'} turn",
                    switched=(deep != default_model),
                )
            fast_fb = self._match_installed(self.FAST_CANDIDATES, installed) or safe_default
            return TierSelection(
                model=fast_fb,
                tier=ModelTier.FAST,
                reason=f"quality profile VRAM/availability fallback to '{fast_fb}'",
                switched=(fast_fb != default_model),
            )

        # LIGHTWEIGHT PROFILE (preserved production default)
        if mode in {"fast", "conversation"} and not has_tools:
            fast = self._match_installed(self.FAST_CANDIDATES, installed)
            if fast:
                return TierSelection(
                    model=fast,
                    tier=ModelTier.FAST,
                    reason=f"lightweight '{fast}' selected for {mode} turn",
                    switched=(fast != default_model),
                )
            return TierSelection(
                model=safe_default,
                tier=ModelTier.BALANCED,
                reason="fast-tier model not pulled locally; safe production baseline retained",
                switched=(safe_default != default_model),
            )

        deep = self._match_installed(self.DEEP_CANDIDATES, installed) or safe_default
        return TierSelection(
            model=deep,
            tier=ModelTier.DEEP,
            reason=f"deep model '{deep}' selected for {mode or 'reasoning'} turn",
            switched=(deep != default_model),
        )


@dataclass(frozen=True)
class VRAMBudgetSnapshot:
    """Live RTX/GPU memory budget combined with currently loaded Ollama models."""

    gpu_name: str
    total_vram_mb: int
    free_vram_mb: int
    used_vram_mb: int
    speech_headroom_mb: int
    running_models: list[dict[str, object]] = field(default_factory=list)


class VRAMOrchestrator:
    """Actively monitors GPU VRAM budget and evicts idle Ollama models before OOM/shared-RAM spill."""

    _PARAM_RE = re.compile(r":(\d+(?:\.\d+)?)b\b", re.IGNORECASE)

    def __init__(
        self,
        *,
        safety_margin_mb: int = 450,
        speech_headroom_mb: int = 750,
        gpu_detector=detect_gpu,
    ) -> None:
        self.safety_margin_mb = max(128, int(safety_margin_mb))
        self.speech_headroom_mb = max(0, int(speech_headroom_mb))
        self._detect_gpu = gpu_detector

    def estimate_model_vram_mb(self, model_name: str) -> int:
        low = (model_name or "").strip().lower()
        for prof in DEFAULT_MODEL_PROFILES:
            if prof.name.lower() == low:
                return prof.approx_vram_mb
        # Q8_0 fine-tuned 3B companion models (V2.1 / V3.1 / V4.4) use ~3.1-3.3 GB VRAM
        if low.startswith("korusuke-companion-") and ":3b" in low:
            return 3280
        m = self._PARAM_RE.search(low)
        if m:
            params_b = float(m.group(1))
            return max(700, int(round(params_b * 720)))
        return 4800

    def snapshot(self, provider: object | None = None, *, performance_mode: PerformanceMode = PerformanceMode.BALANCED) -> VRAMBudgetSnapshot:
        gpu = self._detect_gpu()
        running: list[dict[str, object]] = []
        if provider is not None and hasattr(provider, "list_running_models"):
            try:
                running = list(provider.list_running_models())  # type: ignore[attr-defined]
            except Exception:
                running = []

        total_mb = int(gpu.vram_total_mb) if (gpu and gpu.vram_total_mb) else 0
        free_mb = int(gpu.vram_free_mb) if (gpu and gpu.vram_free_mb is not None) else 0
        used_mb = max(0, total_mb - free_mb) if total_mb > 0 else 0
        headroom = 0 if performance_mode == PerformanceMode.ECO else self.speech_headroom_mb
        return VRAMBudgetSnapshot(
            gpu_name=gpu.name if gpu else "CPU / Integrated",
            total_vram_mb=total_mb,
            free_vram_mb=free_mb,
            used_vram_mb=used_mb,
            speech_headroom_mb=headroom,
            running_models=running,
        )

    def ensure_fit(
        self,
        provider: object,
        target_model: str,
        *,
        performance_mode: PerformanceMode = PerformanceMode.BALANCED,
        auto_unload: bool = True,
    ) -> tuple[bool, list[str], str]:
        """Verify `target_model` fits inside active VRAM budget; unload idle other Ollama models if needed."""
        snap = self.snapshot(provider, performance_mode=performance_mode)
        running_names = [str(m.get("name") or m.get("model") or "").strip() for m in snap.running_models]
        running_names = [n for n in running_names if n]
        if target_model in running_names:
            return True, [], f"'{target_model}' already resident in VRAM ({snap.free_vram_mb} MiB free)."

        req_mb = self.estimate_model_vram_mb(target_model)
        needed = req_mb + self.safety_margin_mb + (snap.speech_headroom_mb if snap.total_vram_mb > 0 else 0)
        unloaded: list[str] = []

        if snap.total_vram_mb > 0 and snap.free_vram_mb < needed and auto_unload and hasattr(provider, "unload_model"):
            for loaded in running_names:
                if loaded.lower() == target_model.lower():
                    continue
                ok_u, _ = provider.unload_model(loaded)  # type: ignore[attr-defined]
                if ok_u:
                    unloaded.append(loaded)

        post = self.snapshot(provider, performance_mode=performance_mode) if unloaded else snap
        if post.total_vram_mb > 0 and post.free_vram_mb < (req_mb + self.safety_margin_mb):
            return (
                False,
                unloaded,
                f"Tight VRAM for '{target_model}' (~{req_mb} MiB est vs {post.free_vram_mb} MiB free on {post.gpu_name}).",
            )
        ev_note = f" Unloaded idle: {', '.join(unloaded)}." if unloaded else ""
        return True, unloaded, f"'{target_model}' fits safely (~{req_mb} MiB est, {post.free_vram_mb} MiB free).{ev_note}"

    def format_status(self, provider: object | None = None, *, performance_mode: PerformanceMode = PerformanceMode.BALANCED) -> str:
        snap = self.snapshot(provider, performance_mode=performance_mode)
        loaded_str = ", ".join(
            f"{m.get('name', m.get('model', '?'))} ({round(float(m.get('size_vram', 0) or 0) / (1024 * 1024))} MiB)"
            for m in snap.running_models
        ) or "none"
        if snap.total_vram_mb <= 0:
            return f"GPU: {snap.gpu_name} | Loaded Ollama models: {loaded_str}"
        return (
            f"GPU: {snap.gpu_name} | VRAM: {snap.used_vram_mb}/{snap.total_vram_mb} MiB used "
            f"({snap.free_vram_mb} MiB free, speech reserve {snap.speech_headroom_mb} MiB) | "
            f"Loaded Ollama models: {loaded_str}"
        )
