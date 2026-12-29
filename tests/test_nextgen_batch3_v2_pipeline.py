"""Batch 3 (Phases 7-10) regression tests for V2 dataset validation, safety gates & export guards."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_v2_dataset_quality_and_contamination_guards() -> None:
    prep = _load_script("prepare_v2_dataset", "scripts/prepare_v2_dataset.py")

    # Rejects v1 boilerplate, banned persona token, hardcoded user fact, and fake tool list
    assert prep._passes_quality([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Bilkul, main turant check karta hoon."}])[0] is False
    assert prep._passes_quality([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello bhaiya!"}])[0] is False
    assert prep._passes_quality([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Aapka main project INDRA hai."}])[0] is False
    assert prep._passes_quality([{"role": "user", "content": "hi"}, {"role": "assistant", "content": 'Theek hai, main yeh steps execute kar raha hoon: {"goal":"x","tools":["open"]}'}])[0] is False
    assert prep._passes_quality([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "Python lists are mutable sequences."}])[0] is True

    # Contamination guard catches exact and high-Jaccard overlap
    eval_norm = {prep._norm_text("Open Brave and search for FastAPI documentation")}
    eval_toks = [prep._token_set("Open Brave and search for FastAPI documentation")]
    assert prep._is_contaminated("open brave and search for fastapi documentation", eval_norm, eval_toks) is True
    assert prep._is_contaminated("Open Brave and search for FastAPI documentation please", eval_norm, eval_toks) is True
    assert prep._is_contaminated("How does cosine similarity work in RAG?", eval_norm, eval_toks) is False


def test_v2_export_protects_existing_models_and_supports_dry_run(tmp_path: Path) -> None:
    export_script = ROOT / "scripts" / "export_v2_ollama.py"
    for protected in ("korusuke-hinglish:3b", "qwen2.5:7b-instruct-q4_K_M", "qwen2.5:3b-instruct-q4_K_M"):
        r = subprocess.run(
            [sys.executable, str(export_script), "--run-dir", str(tmp_path), "--model-tag", protected, "--dry-run"],
            capture_output=True,
            text=True,
        )
        assert r.returncode == 2
        assert "protected" in r.stderr.lower()

    ok = subprocess.run(
        [sys.executable, str(export_script), "--run-dir", str(tmp_path), "--model-tag", "korusuke-companion-v2:3b", "--dry-run"],
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0
    payload = json.loads(ok.stdout)
    assert payload["dry_run"] is True
    assert payload["model_tag"] == "korusuke-companion-v2:3b"


def test_v2_trainer_blocks_unapproved_extended_and_bad_pilot_steps() -> None:
    train_script = ROOT / "scripts" / "train_v2_qlora.py"
    r_ext = subprocess.run(
        [sys.executable, str(train_script), "--mode", "extended"],
        capture_output=True,
        text=True,
    )
    assert r_ext.returncode == 2
    assert "approve-extended" in r_ext.stderr.lower()

    r_pilot = subprocess.run(
        [sys.executable, str(train_script), "--mode", "pilot", "--max-steps", "500"],
        capture_output=True,
        text=True,
    )
    assert r_pilot.returncode == 2


def test_v2_dataset_manifest_integrity_when_present() -> None:
    ds_dir = ROOT / "data" / "training_v2" / "v2_1"
    manifest_path = ds_dir / "manifest.json"
    if not manifest_path.is_file():
        pytest.skip("Gitignored V2 dataset not built in this CI environment.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["zero_eval_contamination"] is True
    assert manifest["frozen_eval_contamination"] == 0
    assert manifest["train_val_user_overlap"] == 0
    assert manifest["schema_valid"] == manifest["schema_checked"]
    assert manifest["accepted_unique"] >= 2000
    for split in ("train", "val", "test"):
        fp = ds_dir / f"{split}.jsonl"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == manifest["sha256"][split]


def test_informational_routing_disables_tools_for_en_hi_hinglish_qa() -> None:
    from korusuke.core.mode_selector import is_informational_question

    # QA / explanation prompts -> MUST disable tools
    assert is_informational_question("What is the time complexity of binary search?") is True
    assert is_informational_question("Explain what a stack data structure does in two sentences.") is True
    assert is_informational_question("कंप्यूटर मेमोरी क्या होती है?") is True
    assert is_informational_question("पायथन भाषा का मुख्य उपयोग क्या है?") is True
    assert is_informational_question("सीपीयू और जीपीयू में क्या अंतर है?") is True
    assert is_informational_question("Bhai aaj DBMS exam prep ke liye 3 quick tips bata") is True
    assert is_informational_question("Python list aur tuple me simple difference bata do") is True
    assert is_informational_question("RTX 5070 8GB pe local LLM kyun slow lag sakta hai?") is True

    # Real action commands -> MUST keep tools enabled
    assert is_informational_question("Check my CPU and RAM status") is False
    assert is_informational_question("Search the web for Python 3.13 release notes") is False
    assert is_informational_question("Set volume to 40 percent") is False
    assert is_informational_question("Start a 45 minute study timer") is False
    assert is_informational_question("Open Brave and search for FastAPI documentation") is False
