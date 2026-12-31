"""Batch 7 (Phases 20-22) regression tests: independent Eval V3 integrity, arg-type validation & safe model routing."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

from korusuke.ai.model_manager import TieredModelRouter

ROOT = Path(__file__).resolve().parents[1]


def test_phase21_tiered_router_prefers_v3_1_and_keeps_7b_for_tools() -> None:
    router = TieredModelRouter()
    installed = [
        "qwen2.5:7b-instruct-q4_K_M",
        "qwen2.5:3b-instruct-q4_K_M",
        "korusuke-companion-v3_1:3b",
        "korusuke-companion-v2_1:3b",
        "korusuke-hinglish:3b",
    ]
    # Safe read-only conversation -> prefers V3.1 3B (36/36 JSON, 500ms, 30/36 quality)
    sel_fast = router.select_model("conversation", installed_models=installed, default_model="qwen2.5:7b-instruct-q4_K_M", has_tools=False)
    assert sel_fast.model == "korusuke-companion-v3_1:3b"

    # Fallback when V3.1 not installed -> uses V2.1 3B
    sel_fb = router.select_model(
        "conversation",
        installed_models=[m for m in installed if m != "korusuke-companion-v3_1:3b"],
        default_model="qwen2.5:7b-instruct-q4_K_M",
        has_tools=False,
    )
    assert sel_fb.model == "korusuke-companion-v2_1:3b"

    # ANY tool-enabled turn (even if mode='conversation') -> MUST stay on 7B!
    sel_tool = router.select_model("conversation", installed_models=installed, default_model="qwen2.5:7b-instruct-q4_K_M", has_tools=True)
    assert sel_tool.model == "qwen2.5:7b-instruct-q4_K_M"

    sel_act = router.select_model("action", installed_models=installed, default_model="qwen2.5:7b-instruct-q4_K_M", has_tools=True)
    assert sel_act.model == "qwen2.5:7b-instruct-q4_K_M"


def test_phase20_eval_v3_independent_hash_and_zero_overlap() -> None:
    ds_path = ROOT / "datasets" / "eval_v3_independent.jsonl"
    manifest_path = ROOT / "datasets" / "eval_v3_manifest.json"
    # Normalize line endings across Windows/Linux Git checkouts (core.autocrlf=true).
    raw_lf = ds_path.read_text(encoding="utf-8").encode("utf-8")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["frozen"] is True
    assert manifest["total_cases"] == 240
    assert manifest["unique_prompts"] == 240
    assert manifest["overlap_with_eval_v2"] == 0
    assert manifest["overlap_with_v2_1_train"] == 0
    assert hashlib.sha256(raw_lf).hexdigest() == manifest["sha256"]


def test_phase20_eval_v3_arg_type_checker_rejects_bad_types() -> None:
    spec = importlib.util.spec_from_file_location("eval_v3_benchmark", ROOT / "scripts" / "eval_v3_benchmark.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod._check_arg_types({"action": "set", "percent": 50}, {"action": "str", "percent": "int"}) is True
    assert mod._check_arg_types({"action": "set", "percent": "50"}, {"action": "str", "percent": "int"}) is False
    assert mod._check_arg_types({"action": "set", "percent": True}, {"action": "str", "percent": "int"}) is False
    assert mod._check_arg_types({"action": "   "}, {"action": "str"}) is False
