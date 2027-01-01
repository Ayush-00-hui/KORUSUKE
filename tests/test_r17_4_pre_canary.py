"""R17.4A–R17.4C Pre-Canary Blocker Resolution — CPU-only integration & negative gate tests.

NOTE: These tests mock the GPU training engine (`execute_qlora_training`) strictly on CPU
to verify fail-closed gating, config adaptation, CLI dispatch, and dataset invariants.
They do NOT execute or represent real GPU training.
"""

from __future__ import annotations

import copy
import json
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import train_v4_2_qlora as t42
import train_v4_5_qlora as t45


def _make_valid_fixture(tmp_path: Path) -> dict[str, Any]:
    """Create an isolated, hash-valid proposal + approval + dataset fixture (zero GPU work)."""
    ds_dir = tmp_path / "ds_v4_5_r3"
    ds_dir.mkdir()
    ds_hashes: dict[str, str] = {}
    for sp in ("train", "val", "test"):
        fp = ds_dir / f"{sp}.jsonl"
        row = {
            "group_id": f"g_{sp}_1",
            "category": "natural_conversation",
            "language": "hinglish",
            "messages": [
                {"role": "system", "content": "You are KORUSUKE."},
                {"role": "user", "content": f"hello {sp}"},
                {"role": "assistant", "content": '{"reply":"Hi!","emotion":"happy","tool_calls":[]}'},
            ],
        }
        fp.write_text(json.dumps(row) + "\n", encoding="utf-8", newline="\n")
        ds_hashes[sp] = t45._lf_sha256(fp)

    holdout_hashes = t45.verify_holdouts_fail_closed()
    trainer_hashes = {rel: t45._lf_sha256(ROOT / rel) for rel in t45.REQUIRED_TRAINER_SCRIPTS}
    prop: dict[str, Any] = {
        "schema": "korusuke_v4_5_r3_immutable_canary_proposal",
        "authorized_operation": "canary_gpu_8_steps",
        "dataset_version": "v4_5_r3",
        "dataset_dir": str(ds_dir),
        "dataset_sha256_lf": ds_hashes,
        "holdout_sha256_lf": holdout_hashes,
        "trainer_sha256_lf": trainer_hashes,
        "base_model_id": t45.BASE_MODEL,
        "base_model_revision": t45.PINNED_REV,
        "tokenizer_revision": t42.PINNED_TOKENIZER_REV,
        "candidate_output_tag": "korusuke-companion-v4_5_r3-canary:3b",
        "effective_config": {
            "quantization": "NF4_double_quant",
            "compute_dtype": "bfloat16_autocast",
            "masked_only_fp32_ce": True,
            "optimizer": "PagedAdamW8bit",
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "learning_rate": 3e-5,
            "max_length": 768,
            "batch_size": 1,
            "gradient_accumulation_steps": 16,
            "max_optimizer_steps": 8,
            "eval_every_steps": 4,
            "seed": 1743,
            "gradient_checkpointing": True,
        },
        "safety_gates": {
            "min_free_ram_gb": 5.5,
            "min_free_vram_mb": 6800,
            "thermal_pacing_start_c": 78.0,
            "thermal_resume_c": 70.0,
            "thermal_hard_cutoff_c": 85.0,
        },
        "token_mask_audit_summary": {
            "real_mask_audit_passed": True,
            "truncated_rows": 0,
            "empty_supervision_rows": 0,
            "non_assistant_supervised_tokens": 0,
        },
    }
    prop["proposal_digest"] = t45._canonical_digest(prop)
    prop_path = tmp_path / "proposal.json"
    prop_path.write_text(json.dumps(prop, indent=2), encoding="utf-8", newline="\n")

    appr = {
        "approved_proposal_digest": prop["proposal_digest"],
        "authorized_operation": "canary_gpu_8_steps",
        "owner_dataset_reviewed": True,
    }
    appr_path = tmp_path / "approval.json"
    appr_path.write_text(json.dumps(appr, indent=2), encoding="utf-8", newline="\n")

    return {"ds_dir": ds_dir, "prop": prop, "prop_path": prop_path, "appr_path": appr_path}


def _ok_hw(**_kw: Any) -> tuple[bool, dict[str, Any], list[str]]:
    return True, {"free_ram_gb": 7.0, "free_vram_mb": 7200, "gpu_temp_c": 52.0}, []


# ---------------------------------------------------------------------------
# 1–9: Fail-closed launcher & gate negative tests (GPU engine NEVER called)
# ---------------------------------------------------------------------------


def test_1_missing_owner_approval_blocked(tmp_path: Path) -> None:
    fx = _make_valid_fixture(tmp_path)
    called = []
    ok, res = t45.run_canary_command(
        ds_dir=fx["ds_dir"],
        proposal_path=fx["prop_path"],
        approval_path=tmp_path / "does_not_exist.json",
        output_dir=tmp_path / "out",
        engine_fn=lambda **kw: called.append(kw) or {"status": "COMPLETED"},
        competing_apps_fn=list,
        hw_preflight_fn=_ok_hw,
    )
    assert not ok and res["status"] == "BLOCKED"
    assert any("missing_separate_owner_approval" in r for r in res["reasons"])
    assert not called


def test_2_wrong_digest_and_tampered_proposal_blocked(tmp_path: Path) -> None:
    fx = _make_valid_fixture(tmp_path)
    bad_appr = {"approved_proposal_digest": "deadbeef" * 8, "authorized_operation": "canary_gpu_8_steps", "owner_dataset_reviewed": True}
    fx["appr_path"].write_text(json.dumps(bad_appr), encoding="utf-8")
    called = []
    ok, res = t45.run_canary_command(
        ds_dir=fx["ds_dir"],
        proposal_path=fx["prop_path"],
        approval_path=fx["appr_path"],
        output_dir=tmp_path / "out",
        engine_fn=lambda **kw: called.append(kw) or {"status": "COMPLETED"},
        competing_apps_fn=list,
        hw_preflight_fn=_ok_hw,
    )
    assert not ok and "approval_digest_mismatch" in res["reasons"]
    assert not called

    # Tampered proposal body without updating digest
    tampered = copy.deepcopy(fx["prop"])
    tampered["effective_config"]["learning_rate"] = 9e-4
    fx["prop_path"].write_text(json.dumps(tampered), encoding="utf-8")
    ok2, reasons2 = t45.verify_approval_and_gates(
        ds_dir=fx["ds_dir"], proposal_path=fx["prop_path"], approval_path=fx["appr_path"], check_hardware=False
    )
    assert not ok2 and "proposal_digest_tampered" in reasons2


def test_3_missing_trainer_hash_blocked(tmp_path: Path) -> None:
    fx = _make_valid_fixture(tmp_path)
    prop = copy.deepcopy(fx["prop"])
    prop["trainer_sha256_lf"].pop("scripts/train_v4_2_qlora.py")
    prop["proposal_digest"] = t45._canonical_digest(prop)
    fx["prop_path"].write_text(json.dumps(prop), encoding="utf-8")
    fx["appr_path"].write_text(json.dumps({"approved_proposal_digest": prop["proposal_digest"], "authorized_operation": "canary_gpu_8_steps", "owner_dataset_reviewed": True}), encoding="utf-8")

    ok, reasons = t45.verify_approval_and_gates(
        ds_dir=fx["ds_dir"], proposal_path=fx["prop_path"], approval_path=fx["appr_path"], check_hardware=False
    )
    assert not ok and any("missing_trainer_hash:scripts/train_v4_2_qlora.py" in r for r in reasons)


def test_4_changed_dataset_content_blocked(tmp_path: Path) -> None:
    fx = _make_valid_fixture(tmp_path)
    (fx["ds_dir"] / "train.jsonl").write_text('{"tampered":true}\n', encoding="utf-8")
    ok, reasons = t45.verify_approval_and_gates(
        ds_dir=fx["ds_dir"], proposal_path=fx["prop_path"], approval_path=fx["appr_path"], check_hardware=False
    )
    assert not ok and "stale_dataset_hash:train" in reasons


def test_5_missing_or_modified_frozen_holdout_blocked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fx = _make_valid_fixture(tmp_path)
    # Modified holdout hash inside proposal
    prop = copy.deepcopy(fx["prop"])
    prop["holdout_sha256_lf"]["eval_v6_frozen"] = "0" * 64
    prop["proposal_digest"] = t45._canonical_digest(prop)
    fx["prop_path"].write_text(json.dumps(prop), encoding="utf-8")
    fx["appr_path"].write_text(json.dumps({"approved_proposal_digest": prop["proposal_digest"], "authorized_operation": "canary_gpu_8_steps", "owner_dataset_reviewed": True}), encoding="utf-8")
    ok, reasons = t45.verify_approval_and_gates(
        ds_dir=fx["ds_dir"], proposal_path=fx["prop_path"], approval_path=fx["appr_path"], check_hardware=False
    )
    assert not ok and "stale_holdout_hash:eval_v6_frozen" in reasons

    # Missing holdout file
    monkeypatch.setitem(t45.REQUIRED_HOLDOUTS, "eval_v6_frozen", tmp_path / "missing_v6.jsonl")
    with pytest.raises(RuntimeError, match="FAIL_CLOSED_MISSING_HOLDOUT:eval_v6_frozen"):
        t45.verify_holdouts_fail_closed()


def test_6_invalid_adapter_config_rejected(tmp_path: Path) -> None:
    fx = _make_valid_fixture(tmp_path)
    base = fx["prop"]

    cases = [
        ("authorized_operation", "pilot_gpu_100_steps"),
        ("optimizer", "AdamW"),
        ("batch_size", 2),
        ("max_length", 1024),
        ("min_free_ram_gb", 3.0),
        ("min_free_vram_mb", 5000),
        ("thermal_hard_cutoff_c", 92.0),
    ]
    for field, val in cases:
        p = copy.deepcopy(base)
        if field == "authorized_operation":
            p[field] = val
        elif field in ("optimizer", "batch_size", "max_length"):
            p["effective_config"][field] = val
        else:
            p["safety_gates"][field] = val
        with pytest.raises(ValueError):
            t45.adapt_proposal_for_engine(p)


def test_7_over_8_optimizer_steps_blocked(tmp_path: Path) -> None:
    fx = _make_valid_fixture(tmp_path)
    prop = copy.deepcopy(fx["prop"])
    prop["effective_config"]["max_optimizer_steps"] = 12
    prop["proposal_digest"] = t45._canonical_digest(prop)
    fx["prop_path"].write_text(json.dumps(prop), encoding="utf-8")
    fx["appr_path"].write_text(json.dumps({"approved_proposal_digest": prop["proposal_digest"], "authorized_operation": "canary_gpu_8_steps", "owner_dataset_reviewed": True}), encoding="utf-8")
    called = []
    ok, res = t45.run_canary_command(
        ds_dir=fx["ds_dir"],
        proposal_path=fx["prop_path"],
        approval_path=fx["appr_path"],
        output_dir=tmp_path / "out",
        engine_fn=lambda **kw: called.append(kw) or {"status": "COMPLETED"},
        competing_apps_fn=list,
        hw_preflight_fn=_ok_hw,
    )
    assert not ok and any("CANARY_MUST_BE_EXACTLY_8_STEPS" in r for r in res["reasons"])
    assert not called


def test_8_existing_non_empty_output_dir_blocked(tmp_path: Path) -> None:
    fx = _make_valid_fixture(tmp_path)
    existing = tmp_path / "existing_run"
    existing.mkdir()
    (existing / "adapter.bin").write_text("keep", encoding="utf-8")
    called = []
    ok, res = t45.run_canary_command(
        ds_dir=fx["ds_dir"],
        proposal_path=fx["prop_path"],
        approval_path=fx["appr_path"],
        output_dir=existing,
        engine_fn=lambda **kw: called.append(kw) or {"status": "COMPLETED"},
        competing_apps_fn=list,
        hw_preflight_fn=_ok_hw,
    )
    assert not ok and any("output_dir_not_empty" in r for r in res["reasons"])
    assert not called


def test_9_competing_gpu_workloads_blocked(tmp_path: Path) -> None:
    fx = _make_valid_fixture(tmp_path)
    called = []
    ok, res = t45.run_canary_command(
        ds_dir=fx["ds_dir"],
        proposal_path=fx["prop_path"],
        approval_path=fx["appr_path"],
        output_dir=tmp_path / "out",
        engine_fn=lambda **kw: called.append(kw) or {"status": "COMPLETED"},
        competing_apps_fn=lambda: [{"pid": "1234", "process_name": "other_cuda.exe"}],
        hw_preflight_fn=_ok_hw,
    )
    assert not ok and any("competing_gpu_workloads_detected" in r for r in res["reasons"])
    assert not called


# ---------------------------------------------------------------------------
# 10–12: Runtime watchdog safety (missing telemetry, NaN/Inf, OOM, cancel)
# ---------------------------------------------------------------------------


def test_10_missing_gpu_telemetry_fails_closed() -> None:
    wd = t42.RuntimeWatchdog(t42.WatchdogLimits())
    ok, why = wd.check_resources_only(free_ram_gb=8.0, free_vram_mb=None, gpu_temp_c=None, require_gpu_telemetry=True)
    assert not ok and why


def test_11_nan_inf_loss_and_grad_detected() -> None:
    wd = t42.RuntimeWatchdog(t42.WatchdogLimits())
    ok1, why1 = wd.check_step(loss=float("nan"), grad_norm=0.5, free_ram_gb=8.0, free_vram_mb=7000, gpu_temp_c=60.0)
    assert not ok1 and "non_finite" in why1
    ok2, why2 = wd.check_step(loss=1.2, grad_norm=float("inf"), free_ram_gb=8.0, free_vram_mb=7000, gpu_temp_c=60.0)
    assert not ok2 and "non_finite" in why2


def test_12_cancellation_and_low_vram_oom_guard() -> None:
    ev = threading.Event()
    ev.set()
    wd = t42.RuntimeWatchdog(t42.WatchdogLimits(), cancel_event=ev)
    ok_c, why_c = wd.check_resources_only(free_ram_gb=8.0, free_vram_mb=7000, gpu_temp_c=55.0)
    assert not ok_c and "cancel" in why_c

    wd2 = t42.RuntimeWatchdog(t42.WatchdogLimits(min_free_vram_mb=600))
    ok_v, why_v = wd2.check_resources_only(free_ram_gb=8.0, free_vram_mb=200, gpu_temp_c=55.0)
    assert not ok_v and "vram" in why_v


# ---------------------------------------------------------------------------
# Positive CPU-only mocked CLI & launcher dispatch
# ---------------------------------------------------------------------------


def test_approved_cli_dispatches_exact_adapted_config_to_mock_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fx = _make_valid_fixture(tmp_path)
    out_dir = tmp_path / "fresh_canary_out"
    captured: dict[str, Any] = {}

    def _mock_engine(*, ds_dir: Path, proposal: dict[str, Any], max_steps: int, output_dir: Path) -> dict[str, Any]:
        captured["ds_dir"] = ds_dir
        captured["proposal"] = proposal
        captured["max_steps"] = max_steps
        captured["output_dir"] = output_dir
        return {"status": "COMPLETED", "optimizer_steps": max_steps, "mock_only": True}

    monkeypatch.setattr(t45, "DS_DIR", fx["ds_dir"])
    monkeypatch.setattr(t45, "PROPOSAL_PATH", fx["prop_path"])
    monkeypatch.setattr(t45, "APPROVAL_PATH", fx["appr_path"])
    monkeypatch.setattr(t42, "execute_qlora_training", _mock_engine)
    monkeypatch.setattr(t45.gpp, "inspect_live_gpu_workloads", lambda: {"ok": True, "blocking_workloads": []})
    monkeypatch.setattr(t42, "hardware_preflight", _ok_hw)
    monkeypatch.setattr(sys, "argv", ["train_v4_5_qlora.py", "--run-canary", "--output-dir", str(out_dir)])

    rc = t45.main()
    assert rc == 0
    assert captured["ds_dir"] == fx["ds_dir"]
    assert captured["max_steps"] == 8
    assert captured["output_dir"] == out_dir
    hp = captured["proposal"]["hyperparameters"]
    rb = captured["proposal"]["resource_budget"]
    assert hp["lora_r"] == 16 and hp["batch_size"] == 1 and hp["grad_accum"] == 16 and hp["max_length"] == 768
    assert rb["min_free_ram_gb"] == 5.5 and rb["min_free_vram_mb"] == 6800 and rb["max_gpu_temp_c"] == 85.0


# ---------------------------------------------------------------------------
# R17.4B Dataset integrity invariants on live `data/training_v4/v4_5_r3`
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not (ROOT / "data" / "training_v4" / "v4_5_r3" / "manifest.json").is_file(), reason="local git-ignored data/training_v4/v4_5_r3 not present in CI")
def test_r17_4b_v4_5_r3_dataset_invariants() -> None:
    ds = ROOT / "data" / "training_v4" / "v4_5_r3"
    man = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))
    assert man["dataset_version"] == "v4_5_r3"
    assert man["quarantined_v4_4_holdouts_from_train"] == 221
    assert man["teacher_kept_after_manual_audit"] == 14
    assert man["teacher_rejected_after_manual_audit"] == 17
    assert man["shared_group_ids_across_splits"] == 0
    assert man["frozen_eval_contamination"] == 0
    assert man["auto_language_labels_remaining"] == 0
    assert man["raw_private_history_exported"] is False

    # Train must contain ZERO inherited v4_4 val/test rows
    for ln in (ds / "train.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        prov = str(r.get("provenance") or "")
        assert "v4_4_filtered:val" not in prov and "v4_4_filtered:test" not in prov

    # Verify all 17 rejected teacher rows are absent and all 14 kept are present
    gids = {
        json.loads(ln)["group_id"]
        for sp in ("train", "val", "test")
        for ln in (ds / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    rejected_17 = {
        "t17_nat_01", "t17_nat_02", "t17_nat_04", "t17_nat_05", "t17_nat_06", "t17_nat_07",
        "t17_nat_08", "t17_nat_09", "t17_nat_13", "t17_nat_14", "t17_nat_15", "t17_nat_16",
        "t17_neg_01", "t17_neg_03", "t17_neg_07", "t17_rsn_01", "t17_rsn_07",
    }
    kept_14 = {
        "t17_nat_10", "t17_nat_11", "t17_nat_12",
        "t17_neg_02", "t17_neg_05", "t17_neg_06", "t17_neg_08", "t17_neg_09", "t17_neg_11",
        "t17_rsn_02", "t17_rsn_03", "t17_rsn_04", "t17_rsn_06", "t17_rsn_08",
    }
    assert not (gids & rejected_17)
    assert kept_14.issubset(gids)
