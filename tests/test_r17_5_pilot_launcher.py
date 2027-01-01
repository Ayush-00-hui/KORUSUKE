"""Phase R17.5A — CPU-only integration & negative gate tests for the V4.5r3 pilot launcher.

NOTE: These tests mock `execute_qlora_training()` strictly on CPU.
They do NOT execute or represent real GPU training.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import train_v4_2_qlora as t42
import train_v4_5_qlora as t45


def _make_pilot_fixture(tmp_path: Path) -> dict[str, Any]:
    """Isolated fixture mirroring `v4_5_r3_pilot` row counts (920/140/139) with real hashes."""
    ds_dir = tmp_path / "v4_5_r3_pilot"
    ds_dir.mkdir()
    ds_hashes: dict[str, str] = {}
    for sp, count in (("train", 920), ("val", 140), ("test", 139)):
        fp = ds_dir / f"{sp}.jsonl"
        lines = [json.dumps({"group_id": f"g_{sp}_{i}", "messages": []}) for i in range(count)]
        fp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        ds_hashes[sp] = t45._lf_sha256(fp)

    prop: dict[str, Any] = {
        "schema": "korusuke_v4_5_r3_pilot_immutable_proposal",
        "authorized_operation": "pilot_gpu_100_steps",
        "dataset_version": "v4_5_r3_pilot",
        "dataset_dir": str(ds_dir),
        "dataset_sha256_lf": ds_hashes,
        "holdout_sha256_lf": t45.verify_holdouts_fail_closed(),
        "trainer_sha256_lf": {rel: t45._lf_sha256(ROOT / rel) for rel in t45.REQUIRED_TRAINER_SCRIPTS},
        "base_model_id": t45.BASE_MODEL,
        "base_model_revision": t45.PINNED_REV,
        "tokenizer_revision": t42.PINNED_TOKENIZER_REV,
        "adapter_strategy": "fresh_lora_adapter_on_pinned_base_not_canary_adapter",
        "candidate_output_tag": "korusuke-companion-v4_5_r3-pilot:3b",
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
            "max_optimizer_steps": 100,
            "eval_every_steps": 20,
            "checkpoint_every_steps": 20,
            "val_eval_limit": 140,
            "measure_baseline_val_loss_before_training": True,
            "save_best_val_checkpoint": True,
            "seed": 1743,
            "gradient_checkpointing": True,
        },
        "resource_estimates": {"max_wall_minutes_budget": 55.0},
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
    prop_path = tmp_path / "pilot_proposal.json"
    prop_path.write_text(json.dumps(prop, indent=2), encoding="utf-8", newline="\n")

    appr = {
        "approved_proposal_digest": prop["proposal_digest"],
        "authorized_operation": "pilot_gpu_100_steps",
        "owner_dataset_reviewed": True,
    }
    appr_path = tmp_path / "pilot_approval.json"
    appr_path.write_text(json.dumps(appr, indent=2), encoding="utf-8", newline="\n")
    return {"ds_dir": ds_dir, "prop": prop, "prop_path": prop_path, "appr_path": appr_path}


def _ok_hw(**_kw: Any) -> tuple[bool, dict[str, Any], list[str]]:
    return True, {"free_ram_gb": 6.5, "free_vram_mb": 7000, "gpu_temp_c": 52.0}, []


def test_pilot_missing_approval_blocked(tmp_path: Path) -> None:
    fx = _make_pilot_fixture(tmp_path)
    called = []
    ok, res = t45.run_pilot_command(
        ds_dir=fx["ds_dir"],
        proposal_path=fx["prop_path"],
        approval_path=tmp_path / "absent.json",
        output_dir=tmp_path / "out",
        engine_fn=lambda **kw: called.append(kw) or {"status": "COMPLETED"},
        gpu_policy_fn=lambda: {"ok": True, "blocking_workloads": []},
        hw_preflight_fn=_ok_hw,
    )
    assert not ok and res["status"] == "BLOCKED"
    assert any("missing_separate_owner_approval" in r for r in res["reasons"])
    assert not called


def test_pilot_wrong_digest_and_canary_approval_rejected(tmp_path: Path) -> None:
    fx = _make_pilot_fixture(tmp_path)
    fx["appr_path"].write_text(json.dumps({
        "approved_proposal_digest": "0" * 64,
        "authorized_operation": "canary_gpu_8_steps",
        "owner_dataset_reviewed": True,
    }), encoding="utf-8")
    ok, reasons = t45.verify_pilot_approval_and_gates(
        ds_dir=fx["ds_dir"], proposal_path=fx["prop_path"], approval_path=fx["appr_path"], check_hardware=False
    )
    assert not ok
    assert "approval_digest_mismatch" in reasons
    assert "approval_operation_mismatch" in reasons


def test_pilot_modified_dataset_and_row_count_rejected(tmp_path: Path) -> None:
    fx = _make_pilot_fixture(tmp_path)
    (fx["ds_dir"] / "train.jsonl").write_text('{"tampered":true}\n', encoding="utf-8")
    ok, reasons = t45.verify_pilot_approval_and_gates(
        ds_dir=fx["ds_dir"], proposal_path=fx["prop_path"], approval_path=fx["appr_path"], check_hardware=False
    )
    assert not ok
    assert "stale_dataset_hash:train" in reasons
    assert any("dataset_row_count_mismatch:train:1!=920" in r for r in reasons)


def test_pilot_over_100_steps_and_bad_config_rejected(tmp_path: Path) -> None:
    fx = _make_pilot_fixture(tmp_path)
    base = fx["prop"]
    cases = [
        ("max_optimizer_steps", 101),
        ("max_optimizer_steps", 120),
        ("max_optimizer_steps", 8),
        ("adapter_strategy", "resume_from_canary_adapter"),
        ("learning_rate", 1e-4),
        ("eval_every_steps", 50),
        ("checkpoint_every_steps", 50),
        ("max_wall_minutes_budget", 90.0),
        ("min_free_ram_gb", 4.0),
        ("min_free_vram_mb", 6000),
        ("thermal_hard_cutoff_c", 90.0),
        ("thermal_pacing_start_c", 82.0),
    ]
    for field, val in cases:
        p = copy.deepcopy(base)
        if field == "adapter_strategy":
            p[field] = val
        elif field == "max_wall_minutes_budget":
            p["resource_estimates"][field] = val
        elif field in ("min_free_ram_gb", "min_free_vram_mb", "thermal_hard_cutoff_c", "thermal_pacing_start_c"):
            p["safety_gates"][field] = val
        else:
            p["effective_config"][field] = val
        with pytest.raises(ValueError):
            t45.adapt_pilot_proposal_for_engine(p)


def test_pilot_existing_output_dir_blocked(tmp_path: Path) -> None:
    fx = _make_pilot_fixture(tmp_path)
    out = tmp_path / "existing_pilot"
    out.mkdir()
    (out / "ckpt.bin").write_text("keep", encoding="utf-8")
    called = []
    ok, res = t45.run_pilot_command(
        ds_dir=fx["ds_dir"],
        proposal_path=fx["prop_path"],
        approval_path=fx["appr_path"],
        output_dir=out,
        engine_fn=lambda **kw: called.append(kw) or {"status": "COMPLETED"},
        gpu_policy_fn=lambda: {"ok": True, "blocking_workloads": []},
        hw_preflight_fn=_ok_hw,
    )
    assert not ok and any("output_dir_not_empty" in r for r in res["reasons"])
    assert not called


def test_pilot_cli_dispatches_exact_config_to_mock_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fx = _make_pilot_fixture(tmp_path)
    out_dir = tmp_path / "fresh_pilot_out"
    captured: dict[str, Any] = {}

    def _mock_engine(*, ds_dir: Path, proposal: dict[str, Any], max_steps: int, output_dir: Path) -> dict[str, Any]:
        captured.update(ds_dir=ds_dir, proposal=proposal, max_steps=max_steps, output_dir=output_dir)
        return {"status": "COMPLETED", "optimizer_steps": max_steps, "mock_only": True}

    monkeypatch.setattr(t45, "PILOT_DS_DIR", fx["ds_dir"])
    monkeypatch.setattr(t45, "PILOT_PROPOSAL_PATH", fx["prop_path"])
    monkeypatch.setattr(t45, "PILOT_APPROVAL_PATH", fx["appr_path"])
    monkeypatch.setattr(t42, "execute_qlora_training", _mock_engine)
    monkeypatch.setattr(t45.gpp, "inspect_live_gpu_workloads", lambda: {"ok": True, "blocking_workloads": []})
    monkeypatch.setattr(t42, "hardware_preflight", _ok_hw)
    monkeypatch.setattr(sys, "argv", ["train_v4_5_qlora.py", "--run-pilot", "--output-dir", str(out_dir)])

    assert t45.main() == 0
    assert captured["ds_dir"] == fx["ds_dir"]
    assert captured["max_steps"] == 100
    assert captured["output_dir"] == out_dir
    hp = captured["proposal"]["hyperparameters"]
    rb = captured["proposal"]["resource_budget"]
    assert hp["lora_r"] == 16 and hp["lora_alpha"] == 32 and hp["lora_dropout"] == 0.05
    assert hp["lr"] == 3e-5 and hp["batch_size"] == 1 and hp["grad_accum"] == 16 and hp["max_length"] == 768
    assert hp["eval_every_steps"] == 20 and hp["checkpoint_every_steps"] == 20 and hp["val_eval_limit"] == 140
    assert hp["measure_baseline_val_loss_before_training"] is True and hp["save_best_val_checkpoint"] is True
    assert rb["max_wall_minutes"] == 55.0 and rb["cooldown_trigger_c"] == 78.0 and rb["cooldown_resume_c"] == 70.0
    assert rb["max_gpu_temp_c"] == 85.0 and rb["min_free_ram_gb"] == 5.5 and rb["min_free_vram_mb"] == 6800


@pytest.mark.skipif(not (ROOT / "data" / "training_v4" / "v4_5_r3_pilot" / "manifest.json").is_file(), reason="local git-ignored data/training_v4/v4_5_r3_pilot not present in CI")
def test_real_pilot_dataset_hashes_and_zero_migrations() -> None:
    ds = ROOT / "data" / "training_v4" / "v4_5_r3_pilot"
    man = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))
    assert man["splits"] == {"train": 920, "val": 140, "test": 139}
    assert man["r2_val_or_test_in_pilot_train"] == 0
    assert man["shared_group_ids_across_splits"] == 0
    assert man["frozen_eval_contamination"] == 0
    tr_gids = {json.loads(ln)["group_id"] for ln in (ds / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()}
    te_gids = {json.loads(ln)["group_id"] for ln in (ds / "test.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()}
    assert "t17_neg_08" not in tr_gids and "t17_rsn_04" not in tr_gids
    assert "t17_neg_08" in te_gids and "t17_rsn_04" in te_gids
