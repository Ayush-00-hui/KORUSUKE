"""Targeted regression tests for the Windows-aware GPU workload preflight policy."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import gpu_preflight_policy as gpp
import train_v4_2_qlora as t42
import train_v4_5_qlora as t45


def _valid_ms_sig() -> dict[str, str]:
    return {"status": "Valid", "signer": "CN=Microsoft Windows, O=Microsoft Corporation"}


def _valid_nv_sig() -> dict[str, str]:
    return {"status": "Valid", "signer": "CN=NVIDIA Corporation, O=NVIDIA Corporation"}


def test_verified_windows_desktop_and_compositor_allowed() -> None:
    rep = gpp.evaluate_gpu_workloads(
        nvidia_smi_ok=True,
        nvidia_smi_apps=[
            {"pid": 1001, "process_name": r"C:\Windows\explorer.exe", "nvidia_used_mb": None},
            {"pid": 1002, "process_name": r"C:\Program Files\NVIDIA Corporation\NVIDIA App\CEF\NVIDIA Overlay.exe", "nvidia_used_mb": None},
            {"pid": 1003, "process_name": r"C:\Program Files\WindowsApps\MicrosoftWindows.Client.WebExperience_1\WidgetBoard.exe", "nvidia_used_mb": None},
        ],
        pmon_by_pid={
            1001: {"type": "C+G", "sm_pct": None, "mem_pct": None, "enc_pct": None, "dec_pct": None, "fb_mb": 0.0},
            1002: {"type": "C+G", "sm_pct": None, "mem_pct": None, "enc_pct": None, "dec_pct": None, "fb_mb": 0.0},
            1003: {"type": "C+G", "sm_pct": None, "mem_pct": None, "enc_pct": None, "dec_pct": None, "fb_mb": 0.0},
        },
        pdh_gpu={
            "available": True,
            "dgpu_luid": "0x0_0x12144",
            "per_pid_vram_mb": {1001: 280.0, 1002: 20.0, 1003: 25.0, 2000: 2147.0},
            "per_pid_engine_util": {},
        },
        ollama_reachable=True,
        ollama_models=[],
        proc_identities={
            1001: {"name": "explorer.exe", "exe": r"C:\Windows\explorer.exe", "cmdline": "", "access_denied": False},
            1002: {"name": "NVIDIA Overlay.exe", "exe": r"C:\Program Files\NVIDIA Corporation\NVIDIA App\CEF\NVIDIA Overlay.exe", "cmdline": "", "access_denied": False},
            1003: {"name": "WidgetBoard.exe", "exe": r"C:\Program Files\WindowsApps\MicrosoftWindows.Client.WebExperience_1\WidgetBoard.exe", "cmdline": "", "access_denied": False},
            2000: {"name": "dwm.exe", "exe": r"C:\Windows\System32\dwm.exe", "cmdline": "", "access_denied": True},
        },
        signatures_by_path={
            r"c:\windows\explorer.exe": _valid_ms_sig(),
            r"c:\windows\system32\dwm.exe": _valid_ms_sig(),
            r"c:\program files\nvidia corporation\nvidia app\cef\nvidia overlay.exe": _valid_nv_sig(),
            r"c:\program files\windowsapps\microsoftwindows.client.webexperience_1\widgetboard.exe": _valid_ms_sig(),
        },
        self_pid=99999,
    )
    assert rep["ok"] is True
    assert rep["blocking_count"] == 0
    assert len(rep["desktop_graphics"]) == 4
    dwm = next(x for x in rep["desktop_graphics"] if x["name"] == "dwm.exe")
    assert dwm["classification"] == "desktop_compositor"
    assert dwm["vram_mb"] == 2147.0  # transparently reported, never hidden!


def test_spoofed_name_outside_os_path_blocked() -> None:
    rep = gpp.evaluate_gpu_workloads(
        nvidia_smi_ok=True,
        nvidia_smi_apps=[{"pid": 3001, "process_name": r"C:\Users\AYUSH\Temp\explorer.exe", "nvidia_used_mb": None}],
        proc_identities={3001: {"name": "explorer.exe", "exe": r"C:\Users\AYUSH\Temp\explorer.exe", "cmdline": "", "access_denied": False}},
        signatures_by_path={r"c:\users\ayush\temp\explorer.exe": _valid_ms_sig()},
        self_pid=99999,
    )
    assert rep["ok"] is False
    assert rep["blocking_workloads"][0]["classification"] == "unverified_or_spoofed_identity"


def test_invalid_authenticode_signature_blocked() -> None:
    rep = gpp.evaluate_gpu_workloads(
        nvidia_smi_ok=True,
        nvidia_smi_apps=[{"pid": 3002, "process_name": r"C:\Windows\System32\dwm.exe", "nvidia_used_mb": None}],
        proc_identities={3002: {"name": "dwm.exe", "exe": r"C:\Windows\System32\dwm.exe", "cmdline": "", "access_denied": True}},
        signatures_by_path={r"c:\windows\system32\dwm.exe": {"status": "NotSigned", "signer": ""}},
        self_pid=99999,
    )
    assert rep["ok"] is False
    assert rep["blocking_workloads"][0]["classification"] == "unverified_or_spoofed_identity"


def test_verified_os_binary_with_compute_activity_still_blocked() -> None:
    rep = gpp.evaluate_gpu_workloads(
        nvidia_smi_ok=True,
        nvidia_smi_apps=[{"pid": 3003, "process_name": r"C:\Windows\explorer.exe", "nvidia_used_mb": None}],
        pdh_gpu={"available": True, "dgpu_luid": "0x0", "per_pid_vram_mb": {3003: 50.0}, "per_pid_engine_util": {3003: {"compute": 2.4}}},
        proc_identities={3003: {"name": "explorer.exe", "exe": r"C:\Windows\explorer.exe", "cmdline": "", "access_denied": False}},
        signatures_by_path={r"c:\windows\explorer.exe": _valid_ms_sig()},
        self_pid=99999,
    )
    assert rep["ok"] is False
    assert rep["blocking_workloads"][0]["classification"] == "competing_compute"


def test_ollama_loaded_models_and_active_daemon_blocked_vs_idle() -> None:
    rep_loaded = gpp.evaluate_gpu_workloads(
        nvidia_smi_ok=True,
        nvidia_smi_apps=[],
        ollama_reachable=True,
        ollama_models=["qwen2.5:7b-instruct-q4_K_M"],
        self_pid=99999,
    )
    assert rep_loaded["ok"] is False
    assert rep_loaded["blocking_workloads"][0]["classification"] == "ai_inference"

    rep_idle = gpp.evaluate_gpu_workloads(
        nvidia_smi_ok=True,
        nvidia_smi_apps=[],
        pdh_gpu={"available": True, "dgpu_luid": "0x0", "per_pid_vram_mb": {4001: 0.3}, "per_pid_engine_util": {}},
        ollama_reachable=True,
        ollama_models=[],
        proc_identities={4001: {"name": "ollama.exe", "exe": r"C:\Users\AYUSH\AppData\Local\Programs\Ollama\ollama.exe", "cmdline": "ollama.exe serve", "access_denied": False}},
        self_pid=99999,
    )
    assert rep_idle["ok"] is True
    assert rep_idle["idle_services"][0]["classification"] == "idle_service"

    rep_active = gpp.evaluate_gpu_workloads(
        nvidia_smi_ok=True,
        nvidia_smi_apps=[],
        pdh_gpu={"available": True, "dgpu_luid": "0x0", "per_pid_vram_mb": {4001: 120.0}, "per_pid_engine_util": {}},
        ollama_reachable=True,
        ollama_models=[],
        proc_identities={4001: {"name": "ollama.exe", "exe": r"C:\Users\AYUSH\AppData\Local\Programs\Ollama\ollama.exe", "cmdline": "ollama.exe serve", "access_denied": False}},
        self_pid=99999,
    )
    assert rep_active["ok"] is False
    assert rep_active["blocking_workloads"][0]["classification"] == "ai_inference"


def test_python_cuda_and_llama_server_and_high_vram_and_3d_blocked() -> None:
    rep = gpp.evaluate_gpu_workloads(
        nvidia_smi_ok=True,
        nvidia_smi_apps=[],
        pdh_gpu={
            "available": True,
            "dgpu_luid": "0x0",
            "per_pid_vram_mb": {5001: 20.0, 5002: 10.0, 5003: 700.0, 5004: 80.0},
            "per_pid_engine_util": {5004: {"3d": 28.5}},
        },
        proc_identities={
            5001: {"name": "python.exe", "exe": r"C:\Python314\python.exe", "cmdline": "python.exe train_qlora.py --cuda", "access_denied": False},
            5002: {"name": "llama-server.exe", "exe": r"C:\tools\llama-server.exe", "cmdline": "", "access_denied": False},
            5003: {"name": "msedge.exe", "exe": r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "cmdline": "", "access_denied": False},
            5004: {"name": "game.exe", "exe": r"C:\Games\game.exe", "cmdline": "", "access_denied": False},
        },
        self_pid=99999,
    )
    assert rep["ok"] is False
    cls_map = {x["pid"]: x["classification"] for x in rep["blocking_workloads"]}
    assert cls_map[5001] == "competing_compute"
    assert cls_map[5002] == "ai_inference"
    assert cls_map[5003] == "high_vram_usage"
    assert cls_map[5004] == "heavy_3d_workload"


def test_user_gui_idle_not_mislabeled_as_windows_desktop() -> None:
    rep = gpp.evaluate_gpu_workloads(
        nvidia_smi_ok=True,
        nvidia_smi_apps=[{"pid": 6001, "process_name": r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "nvidia_used_mb": None}],
        pdh_gpu={"available": True, "dgpu_luid": "0x0", "per_pid_vram_mb": {6001: 45.0}, "per_pid_engine_util": {}},
        proc_identities={6001: {"name": "msedge.exe", "exe": r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "cmdline": "", "access_denied": False}},
        self_pid=99999,
    )
    assert rep["ok"] is True
    assert len(rep["desktop_graphics"]) == 0
    assert rep["advisory_user_gui"][0]["classification"] == "user_gui_idle"


def test_telemetry_unavailable_fails_closed() -> None:
    rep = gpp.evaluate_gpu_workloads(nvidia_smi_ok=False, nvidia_smi_apps=[], nvidia_smi_error="driver_reset")
    assert rep["ok"] is False
    assert rep["blocking_workloads"][0]["classification"] == "telemetry_unavailable"


def test_policy_script_hash_bound_and_strict_ram_vram_preserved(tmp_path: Path) -> None:
    assert "scripts/gpu_preflight_policy.py" in t45.REQUIRED_TRAINER_SCRIPTS
    assert t45.MIN_FREE_RAM_GB == 5.5
    assert t45.MIN_FREE_VRAM_MB == 6800

    # Even when GPU workload policy returns ok=True, low VRAM/RAM MUST still block!
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    ds_hashes = {}
    for sp in ("train", "val", "test"):
        fp = ds_dir / f"{sp}.jsonl"
        fp.write_text('{"group_id":"g","messages":[]}\n', encoding="utf-8", newline="\n")
        ds_hashes[sp] = t45._lf_sha256(fp)
    prop = {
        "authorized_operation": "canary_gpu_8_steps",
        "dataset_version": "v4_5_r3",
        "dataset_dir": str(ds_dir),
        "dataset_sha256_lf": ds_hashes,
        "holdout_sha256_lf": t45.verify_holdouts_fail_closed(),
        "trainer_sha256_lf": {
            "scripts/train_v4_5_qlora.py": t45._lf_sha256(ROOT / "scripts/train_v4_5_qlora.py"),
            "scripts/train_v4_2_qlora.py": t45._lf_sha256(ROOT / "scripts/train_v4_2_qlora.py"),
        },  # intentionally missing gpu_preflight_policy.py!
        "base_model_id": t45.BASE_MODEL,
        "base_model_revision": t45.PINNED_REV,
        "tokenizer_revision": t42.PINNED_TOKENIZER_REV,
        "candidate_output_tag": "korusuke-companion-v4_5_r3-canary:3b",
        "effective_config": {
            "optimizer": "PagedAdamW8bit", "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
            "learning_rate": 3e-5, "max_length": 768, "batch_size": 1,
            "gradient_accumulation_steps": 16, "max_optimizer_steps": 8, "seed": 1743,
        },
        "safety_gates": {"min_free_ram_gb": 5.5, "min_free_vram_mb": 6800, "thermal_hard_cutoff_c": 85.0},
        "token_mask_audit_summary": {"real_mask_audit_passed": True, "truncated_rows": 0, "non_assistant_supervised_tokens": 0},
    }
    prop["proposal_digest"] = t45._canonical_digest(prop)
    pp = tmp_path / "prop.json"
    ap = tmp_path / "appr.json"
    pp.write_text(json.dumps(prop), encoding="utf-8")
    ap.write_text(json.dumps({"approved_proposal_digest": prop["proposal_digest"], "authorized_operation": "canary_gpu_8_steps", "owner_dataset_reviewed": True}), encoding="utf-8")

    ok, reasons = t45.verify_approval_and_gates(
        ds_dir=ds_dir,
        proposal_path=pp,
        approval_path=ap,
        gpu_policy_fn=lambda: {"ok": True, "blocking_workloads": []},
        hw_preflight_fn=lambda **_kw: (False, {}, ["free_ram_low:4.2GB<5.5GB", "free_vram_low:5900MiB<6800MiB"]),
    )
    assert not ok
    assert "missing_trainer_hash:scripts/gpu_preflight_policy.py" in reasons
    assert "free_ram_low:4.2GB<5.5GB" in reasons
    assert "free_vram_low:5900MiB<6800MiB" in reasons
