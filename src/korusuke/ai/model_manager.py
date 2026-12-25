"""Local LLM profiles, capability discovery, quantization-aware selection, and token budgeting."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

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
