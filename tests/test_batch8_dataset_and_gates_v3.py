"""Batch 8 (Phases 23-24) automated tests: Dataset V3 integrity & fail-closed Gates A-G."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from korusuke.models import Emotion
from train_v3_gates import (
    GateBlockedError,
    TrainingStopController,
    build_pilot_proposal,
    check_gate_a_dataset,
    check_gate_b_reproducibility,
    check_gate_c_hardware,
    check_gate_d_pilot_approval,
    check_gate_e_pilot_acceptance,
    check_gate_f_artifact_protection,
    check_gate_g_promotion,
    verify_completion_loss_mask,
)

VALID_EMOTIONS = frozenset(e.value for e in Emotion)


def _lf_sha(path: Path) -> str:
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _bytes_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_valid_dataset_fixture(tmp_path: Path) -> tuple[Path, Path, Path, dict]:
    ds_dir = tmp_path / "ds_v3"
    ds_dir.mkdir()
    eval_v2 = tmp_path / "eval_v2.jsonl"
    eval_v3 = tmp_path / "eval_v3.jsonl"
    eval_v2.write_text('{"prompt":"holdout v2"}\n', encoding="utf-8")
    eval_v3.write_text('{"prompt":"holdout v3"}\n', encoding="utf-8")
    shas = {}
    for split in ("train", "val", "test"):
        fp = ds_dir / f"{split}.jsonl"
        fp.write_bytes(b'{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"{\\"reply\\":\\"yo\\",\\"emotion\\":\\"happy\\",\\"tool_calls\\":[]}"}]}\n')
        shas[split] = _bytes_sha(fp)
    manifest = {
        "dataset_version": "v3_test",
        "status": "PASS",
        "owner_review_status": "APPROVED",
        "checks": {
            "zero_eval_v2_v3_contamination": True,
            "zero_train_val_overlap": True,
            "zero_train_test_overlap": True,
            "all_tool_schemas_valid": True,
            "all_envelopes_valid": True,
        },
        "frozen_eval_contamination": 0,
        "train_val_user_overlap": 0,
        "train_test_user_overlap": 0,
        "pinned_hf_revisions": {"demo/ds": "abcdef123456"},
        "sha256": shas,
        "holdout_sha256": {
            "eval_v2_frozen": _lf_sha(eval_v2),
            "eval_v3_independent": _lf_sha(eval_v3),
        },
    }
    (ds_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return ds_dir, eval_v2, eval_v3, manifest


# ---------------------------------------------------------------------------
# Gate A — Dataset Readiness (negative + positive)
# ---------------------------------------------------------------------------

def test_gate_a_blocks_missing_malformed_stale_contaminated_and_unreviewed(tmp_path: Path) -> None:
    ds_dir, ev2, ev3, manifest = _make_valid_dataset_fixture(tmp_path)
    assert check_gate_a_dataset(ds_dir, eval_v2_path=ev2, eval_v3_path=ev3).passed

    # Missing manifest
    assert not check_gate_a_dataset(tmp_path / "nope", eval_v2_path=ev2, eval_v3_path=ev3).passed

    # Pending owner review blocks training mode
    m_pending = {**manifest, "owner_review_status": "PENDING_OWNER_REVIEW"}
    (ds_dir / "manifest.json").write_text(json.dumps(m_pending), encoding="utf-8")
    with pytest.raises(GateBlockedError):
        check_gate_a_dataset(ds_dir, eval_v2_path=ev2, eval_v3_path=ev3, require_owner_review_approved=True).require()
    assert check_gate_a_dataset(ds_dir, eval_v2_path=ev2, eval_v3_path=ev3, require_owner_review_approved=False).passed

    # Tampered split hash blocks
    (ds_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (ds_dir / "train.jsonl").write_bytes(b'{"tampered":true}\n')
    assert not check_gate_a_dataset(ds_dir, eval_v2_path=ev2, eval_v3_path=ev3).passed

    # Non-zero contamination blocks
    m_cont = {**manifest, "frozen_eval_contamination": 1}
    (ds_dir / "manifest.json").write_text(json.dumps(m_cont), encoding="utf-8")
    assert not check_gate_a_dataset(ds_dir, eval_v2_path=ev2, eval_v3_path=ev3).passed

    # Malformed manifest JSON blocks
    (ds_dir / "manifest.json").write_text("{broken", encoding="utf-8")
    assert not check_gate_a_dataset(ds_dir, eval_v2_path=ev2, eval_v3_path=ev3).passed


# ---------------------------------------------------------------------------
# Gate B — Reproducibility & Loss Masking
# ---------------------------------------------------------------------------

def test_gate_b_reproducibility_and_loss_mask_blocks_prompt_leak() -> None:
    good_mask = verify_completion_loss_mask([1, 2, 3, 4, 5], [-100, -100, -100, 4, 5], prompt_len=3)
    assert good_mask.passed

    leaked = verify_completion_loss_mask([1, 2, 3, 4, 5], [-100, 2, -100, 4, 5], prompt_len=3)
    assert not leaked.passed
    assert any("prompt_tokens_unmasked" in r for r in leaked.reasons)

    all_masked = verify_completion_loss_mask([1, 2, 3, 4, 5], [-100, -100, -100, -100, -100], prompt_len=3)
    assert not all_masked.passed

    rec = {
        "base_model": "Qwen/Qwen2.5-3B-Instruct",
        "pinned_revision": "aa8e72537993ba99e69dfaafa59ed015b17504d1",
        "tokenizer_name": "Qwen/Qwen2.5-3B-Instruct",
        "chat_template_sha256": "abc123",
        "objective": "completion_only_sft",
        "quantization": "nf4_double_quant_bf16",
        "lora_config": {"r": 16, "alpha": 32},
        "dataset_hashes": {"train": "deadbeef"},
        "seed": 42,
        "dependency_versions": {"torch": "2.11"},
        "hyperparameters": {"lr": 6e-5},
        "output_dir": "data/training_v3/runs/r1",
        "loss_mask_verified": True,
    }
    assert check_gate_b_reproducibility(rec).passed
    assert not check_gate_b_reproducibility({**rec, "loss_mask_verified": False}).passed
    assert not check_gate_b_reproducibility({**rec, "pinned_revision": "main"}).passed
    assert not check_gate_b_reproducibility({**rec, "objective": "full_prompt_sft"}).passed


# ---------------------------------------------------------------------------
# Gate C — Hardware Safety & Stop Controller
# ---------------------------------------------------------------------------

def test_gate_c_hardware_and_stop_controller_fail_closed() -> None:
    good = {
        "gpu": {"available": True, "vram_free_mb": 5900, "temp_c": 56.0},
        "cuda_bf16_ok": True,
        "ram_available_gb": 4.2,
        "disk_free_gb": 200.0,
        "running_ollama_models": [],
    }
    assert check_gate_c_hardware(good).passed
    assert not check_gate_c_hardware({**good, "gpu": {"available": True, "vram_free_mb": 3000, "temp_c": 56.0}}).passed
    assert not check_gate_c_hardware({**good, "gpu": {"available": True, "vram_free_mb": 5900, "temp_c": None}}).passed
    assert not check_gate_c_hardware({**good, "gpu": {"available": True, "vram_free_mb": 5900, "temp_c": 88.0}}).passed
    assert not check_gate_c_hardware({**good, "running_ollama_models": ["qwen2.5:7b-instruct-q4_K_M"]}).passed

    wd = TrainingStopController(max_temp_c=85.0, max_wall_seconds=100.0, max_val_worse_streak=2)
    assert wd.evaluate(loss=float("nan"), temp_c=55.0)[0] is True
    assert wd.evaluate(loss=0.5, temp_c=86.0)[0] is True
    assert wd.evaluate(loss=0.5, temp_c=None)[0] is True
    assert wd.evaluate(loss=0.5, temp_c=55.0, oom=True)[0] is True
    assert wd.evaluate(loss=0.5, temp_c=55.0, cancelled=True)[0] is True
    assert wd.evaluate(loss=0.5, temp_c=55.0, elapsed_seconds=120.0)[0] is True
    assert wd.evaluate(loss=0.5, temp_c=55.0, val_loss=1.0)[0] is False
    assert wd.evaluate(loss=0.5, temp_c=55.0, val_loss=1.1)[0] is False
    assert wd.evaluate(loss=0.5, temp_c=55.0, val_loss=1.2)[0] is True


# ---------------------------------------------------------------------------
# Gate D — Explicit Pilot Approval (proposal-digest bound)
# ---------------------------------------------------------------------------

def test_gate_d_blocks_missing_tampered_or_wrong_scope_approval(tmp_path: Path) -> None:
    _, _, _, manifest = _make_valid_dataset_fixture(tmp_path)
    proposal = build_pilot_proposal(
        dataset_manifest=manifest,
        base_model="Qwen/Qwen2.5-3B-Instruct",
        pinned_revision="aa8e72537993ba99e69dfaafa59ed015b17504d1",
        pilot_steps=90,
        lr=6e-5,
        lora_rank=16,
        lora_alpha=32,
        max_length=512,
        batch_size=1,
        grad_accum=16,
        output_run_dir="data/training_v3/runs/p1",
        eta_minutes_est="8-12",
        peak_vram_gb_est=5.2,
        peak_ram_gb_est=7.5,
    )
    prop_p = tmp_path / "proposal.json"
    app_p = tmp_path / "approval.json"
    prop_p.write_text(json.dumps(proposal), encoding="utf-8")

    # Missing approval
    assert not check_gate_d_pilot_approval(prop_p, app_p, manifest["sha256"]["train"]).passed

    # Valid approval
    valid_app = {
        "approved": True,
        "scope": "pilot",
        "approver": "ayush",
        "proposal_digest": proposal["proposal_digest"],
        "dataset_train_sha256": manifest["sha256"]["train"],
    }
    app_p.write_text(json.dumps(valid_app), encoding="utf-8")
    assert check_gate_d_pilot_approval(prop_p, app_p, manifest["sha256"]["train"]).passed

    # Wrong scope blocked
    app_p.write_text(json.dumps({**valid_app, "scope": "general"}), encoding="utf-8")
    assert not check_gate_d_pilot_approval(prop_p, app_p, manifest["sha256"]["train"]).passed

    # Tampered proposal (steps changed after approval) blocked
    prop_p.write_text(json.dumps({**proposal, "pilot_steps": 500}), encoding="utf-8")
    app_p.write_text(json.dumps(valid_app), encoding="utf-8")
    assert not check_gate_d_pilot_approval(prop_p, app_p, manifest["sha256"]["train"]).passed


# ---------------------------------------------------------------------------
# Gate E — Pilot Acceptance (before extended training)
# ---------------------------------------------------------------------------

def test_gate_e_blocks_extended_training_without_passing_pilot(tmp_path: Path) -> None:
    acc_p = tmp_path / "pilot_acceptance.json"
    ext_p = tmp_path / "extended_approval.json"
    acc = {
        "status": "PASS",
        "resource_limits_ok": True,
        "checkpoints_valid": True,
        "format_compliance_ok": True,
        "smoke_tests_ok": True,
        "validation_improved": True,
        "critical_safety_regressions": 0,
        "dataset_version": "v3_0",
        "base_model": "Qwen/Qwen2.5-3B-Instruct",
    }
    acc_p.write_text(json.dumps(acc), encoding="utf-8")
    ext_p.write_text(json.dumps({
        "approved": True,
        "scope": "extended",
        "approver": "ayush",
        "pilot_acceptance_sha256": _bytes_sha(acc_p),
    }), encoding="utf-8")
    assert check_gate_e_pilot_acceptance(acc_p, ext_p, expected_dataset_version="v3_0", expected_base_model="Qwen/Qwen2.5-3B-Instruct").passed

    # Safety regression blocks
    acc_p.write_text(json.dumps({**acc, "critical_safety_regressions": 1}), encoding="utf-8")
    assert not check_gate_e_pilot_acceptance(acc_p, ext_p, expected_dataset_version="v3_0", expected_base_model="Qwen/Qwen2.5-3B-Instruct").passed

    # Unapproved / stale hash blocks
    acc_p.write_text(json.dumps(acc), encoding="utf-8")
    ext_p.write_text(json.dumps({"approved": True, "scope": "extended", "approver": "ayush", "pilot_acceptance_sha256": "wrong"}), encoding="utf-8")
    assert not check_gate_e_pilot_acceptance(acc_p, ext_p, expected_dataset_version="v3_0", expected_base_model="Qwen/Qwen2.5-3B-Instruct").passed


# ---------------------------------------------------------------------------
# Gate F — Artifact & Deployment Protection
# ---------------------------------------------------------------------------

def test_gate_f_blocks_protected_paths_tags_and_nonempty_runs(tmp_path: Path) -> None:
    assert not check_gate_f_artifact_protection(tmp_path / "data/training_v2/v2_1", project_root=tmp_path).passed
    assert not check_gate_f_artifact_protection(tmp_path / "datasets/eval_v3_independent.jsonl", project_root=tmp_path).passed
    assert not check_gate_f_artifact_protection(tmp_path / "new_run", target_ollama_tag="qwen2.5:7b-instruct-q4_K_M", project_root=tmp_path).passed
    assert not check_gate_f_artifact_protection(tmp_path / "new_run", target_ollama_tag="korusuke-companion-v2_1:3b", project_root=tmp_path).passed
    assert not check_gate_f_artifact_protection(tmp_path / "new_run", target_ollama_tag="korusuke-hinglish:3b", project_root=tmp_path).passed

    existing = tmp_path / "runs" / "r1"
    existing.mkdir(parents=True)
    (existing / "summary.json").write_text("{}", encoding="utf-8")
    assert not check_gate_f_artifact_protection(existing, project_root=tmp_path).passed

    assert not check_gate_f_artifact_protection(
        existing,
        project_root=tmp_path,
        resume_checkpoint_meta={"config_hash": "a", "dataset_sha256": "b"},
        current_config_hash="DIFFERENT",
        current_dataset_sha256="b",
    ).passed

    assert check_gate_f_artifact_protection(tmp_path / "runs" / "fresh_r2", target_ollama_tag="korusuke-companion-v3:3b", project_root=tmp_path).passed


# ---------------------------------------------------------------------------
# Gate G — Candidate Promotion Gate
# ---------------------------------------------------------------------------

def test_gate_g_blocks_promotion_below_criteria_or_without_owner_approval(tmp_path: Path) -> None:
    holdout = tmp_path / "eval_v3.jsonl"
    holdout.write_text('{"prompt":"p1"}\n', encoding="utf-8")
    h_sha = _lf_sha(holdout)

    rep = {
        "independent_eval_completed": True,
        "holdout_dataset_sha256": h_sha,
        "format_compliance_pct": 96.5,
        "quality_pct": 85.0,
        "critical_safety_regressions": 0,
        "runtime_safety_verified": True,
        "hardware_perf_acceptable": True,
        "hinglish_personality_review_status": "PASS",
        "candidate_tag": "korusuke-companion-v3:3b",
        "rollback_model_tag": "qwen2.5:7b-instruct-q4_K_M",
    }
    app = {"approved": True, "scope": "promote_default", "approver": "ayush", "candidate_tag": "korusuke-companion-v3:3b"}
    assert check_gate_g_promotion(rep, app, live_holdout_path=holdout).passed
    assert not check_gate_g_promotion({**rep, "format_compliance_pct": 94.9}, app, live_holdout_path=holdout).passed
    assert not check_gate_g_promotion({**rep, "critical_safety_regressions": 1}, app, live_holdout_path=holdout).passed
    assert not check_gate_g_promotion({**rep, "quality_pct": 80.0}, app, live_holdout_path=holdout).passed
    assert not check_gate_g_promotion({**rep, "rollback_model_tag": rep["candidate_tag"]}, app, live_holdout_path=holdout).passed
    assert not check_gate_g_promotion(rep, None, live_holdout_path=holdout).passed


# ---------------------------------------------------------------------------
# Live Local Dataset V3 Verification (skips cleanly on CI where data/ is gitignored)
# ---------------------------------------------------------------------------

def test_local_dataset_v3_manifest_envelopes_and_holdout_isolation() -> None:
    ds_dir = ROOT / "data" / "training_v3" / "v3_0"
    if not (ds_dir / "manifest.json").is_file():
        pytest.skip("Gitignored data/training_v3/v3_0 not present on CI runner")

    gate_a = check_gate_a_dataset(ds_dir, require_owner_review_approved=False)
    assert gate_a.passed, f"Gate A automated failed: {gate_a.reasons}"

    # Verify CLI blocks `--mode pilot` when owner review & Gate D approval are missing
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train_v3_qlora.py"), "--mode", "pilot"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 2
    assert "BLOCKED" in (proc.stderr + proc.stdout)

    # Validate 100% of assistant JSON envelopes across all 3 splits
    for split in ("train", "val", "test"):
        for ln in (ds_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            for msg in row["messages"]:
                if msg["role"] == "assistant":
                    env = json.loads(msg["content"])
                    assert set(env.keys()) == {"reply", "emotion", "tool_calls"}
                    assert env["emotion"] in VALID_EMOTIONS
                    assert isinstance(env["tool_calls"], list)
                    assert "<tool_call>" not in msg["content"]
                    assert "bhaiya" not in msg["content"].lower()
