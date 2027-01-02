"""Phase R20.3 Tests — Reversible QUALITY (7B-sticky) vs LIGHTWEIGHT (3B) Brain Profiles & Shadow Isolation."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.ai.model_manager import BrainProfile, TieredModelRouter

_INSTALLED = [
    "korusuke-companion-v3_1:3b",
    "korusuke-companion-v4_4:3b",
    "qwen2.5:7b-instruct-q4_K_M",
    "qwen2.5:3b-instruct-q4_K_M",
]


def test_r20_3_lightweight_default_preserved_and_quality_sticky_7b():
    # Default profile stays LIGHTWEIGHT until owner approval
    tr = TieredModelRouter()
    assert tr.brain_profile == BrainProfile.LIGHTWEIGHT
    s_lw = tr.select_model("conversation", installed_models=_INSTALLED, default_model="korusuke-companion-v3_1:3b")
    assert s_lw.model == "korusuke-companion-v3_1:3b"

    # QUALITY profile keeps Qwen 7B resident even for normal conversation turns!
    tr.set_brain_profile(BrainProfile.QUALITY)
    s_q = tr.select_model("conversation", installed_models=_INSTALLED, default_model="korusuke-companion-v3_1:3b", free_vram_mib=2400.0)
    assert s_q.model == "qwen2.5:7b-instruct-q4_K_M"

    # Under low VRAM (< 1000 MiB free), QUALITY safely falls back to verified 3B
    s_fb = tr.select_model("conversation", installed_models=_INSTALLED, default_model="qwen2.5:7b-instruct-q4_K_M", free_vram_mib=450.0)
    assert s_fb.model == "korusuke-companion-v3_1:3b"

    # Shadow candidate V4.4 is NEVER selected in either profile, even as default_model!
    s_sh1 = tr.select_model("conversation", installed_models=["korusuke-companion-v4_4:3b", "qwen2.5:7b-instruct-q4_K_M"], default_model="korusuke-companion-v4_4:3b")
    assert s_sh1.model != "korusuke-companion-v4_4:3b"
    tr.set_brain_profile("lightweight")
    s_sh2 = tr.select_model("reasoning", installed_models=["korusuke-companion-v4_4:3b", "korusuke-companion-v3_1:3b"], default_model="korusuke-companion-v4_4:3b")
    assert s_sh2.model == "korusuke-companion-v3_1:3b"
