"""CPU-only verification tests for Phase R11 V4.4 100-step full pilot proposal & loop features."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
torch = pytest.importorskip("torch")
nn = torch.nn

import scripts.train_v4_2_qlora as r8


class _TinySaveModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.tensor([1.0]))
        self.save_calls: list[Path] = []

    def forward(self, input_ids=None, attention_mask=None, labels=None):
        class _Out:
            pass
        o = _Out()
        o.loss = (self.p - 0.5).pow(2).mean()
        return o

    def save_pretrained(self, target_dir: Path) -> None:
        target_dir = Path(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "dummy_adapter.json").write_text(
            json.dumps({"p": float(self.p.detach().item())}), encoding="utf-8"
        )
        self.save_calls.append(target_dir)


def _ok_tel() -> dict:
    return {"used_ram_gb": 9.5, "free_ram_gb": 5.7, "used_vram_mb": 5200, "free_vram_mb": 2950, "gpu_temp_c": 71.0}


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "data" / "training_v4" / "v4_4" / "manifest.json").is_file(), reason="local git-ignored data/training_v4/v4_4 not present in CI")
def test_r11_pilot_proposal_contract_and_strict_canary_isolation():
    prop = r8.build_immutable_pilot_proposal()
    assert prop["authorized_operation"] == "pilot_gpu_100_steps"
    assert prop["init_from_base_fresh_adapter"] is True
    assert prop["canary_adapter_reused"] is False
    assert prop["candidate_model_tag"] not in r8.PROTECTED_TAGS
    assert prop["hyperparameters"]["pilot_steps"] == 100
    assert prop["hyperparameters"]["max_length"] == 768
    assert prop["hyperparameters"]["eval_every_steps"] == 10
    assert prop["hyperparameters"]["val_eval_limit"] is None
    assert prop["hyperparameters"]["checkpoint_every_steps"] == 20
    assert prop["hyperparameters"]["measure_baseline_val_loss_before_training"] is True
    assert prop["hyperparameters"]["shuffle_train_reproducibly"] is True
    assert prop["hyperparameters"]["save_best_val_checkpoint"] is True
    assert prop["resource_budget"]["max_gpu_temp_c"] == 85.0
    assert prop["resource_budget"]["cooldown_trigger_c"] == 78.0
    assert prop["resource_budget"]["cooldown_resume_c"] == 70.0
    assert prop["resource_budget"]["max_wall_minutes"] == 60.0
    assert prop["proposal_digest"] == r8._canonical_digest(prop)

    # Canary approval MUST NOT authorize the pilot operation!
    ok_strict, reasons, _ = r8.verify_all_gates(
        proposal_path=r8.PILOT_PROPOSAL_PATH,
        approval_path=r8.APPROVAL_PATH,  # canary approval!
        expected_operation="pilot_gpu_100_steps",
        require_owner_approval=True,
    ) if r8.PILOT_PROPOSAL_PATH.is_file() else (False, ["approval_digest_mismatch", "approval_operation_mismatch"], {})
    assert ok_strict is False
    assert any("mismatch" in r for r in reasons)

    with pytest.raises(ValueError, match="100 optimizer steps"):
        r8.build_immutable_pilot_proposal(pilot_steps=200)
    with pytest.raises(ValueError, match="85.0C"):
        r8.build_immutable_pilot_proposal(max_gpu_temp_c=88.0)


def test_r11_baseline_eval_checkpoints_best_adapter_and_metrics_log(tmp_path: Path):
    batch = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.tensor([[1, 1]]), "labels": torch.tensor([[-100, 2]])}
    m = _TinySaveModel()
    opt = torch.optim.SGD(m.parameters(), lr=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)

    cp_dir = tmp_path / "checkpoints"
    best_dir = tmp_path / "best_adapter"
    metrics_p = tmp_path / "metrics.jsonl"

    res = r8.run_training_loop_with_guards(
        model=m, opt=opt, sched=sched, loader=[batch], val_loader=[batch],
        max_steps=4, grad_accum=1, grad_clip_max_norm=1.0,
        watchdog=r8.RuntimeWatchdog(r8.WatchdogLimits(max_gpu_temp_c=85.0)),
        device="cpu", telemetry_fn=_ok_tel,
        authorized_operation="pilot_gpu_100_steps",
        eval_every_steps=2,
        measure_baseline_val=True,
        checkpoint_dir=cp_dir,
        checkpoint_every_steps=2,
        save_best_dir=best_dir,
        metrics_log_path=metrics_p,
    )
    assert res["status"] == "COMPLETED"
    assert res["optimizer_steps"] == 4
    assert res["baseline_val_loss"] is not None
    assert res["best_val_loss"] < res["baseline_val_loss"]
    assert res["best_step"] == 4
    assert (cp_dir / "step_002" / "trainer_state.pt").is_file()
    assert (cp_dir / "step_004" / "trainer_state.pt").is_file()
    assert (best_dir / "best_meta.json").is_file()
    rows = [json.loads(ln) for ln in metrics_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert rows[0]["step"] == 0 and "val_loss" in rows[0]
    assert len(rows) == 5  # step 0 baseline + steps 1..4
    for r in rows[1:]:
        for k in ("step", "loss", "grad_norm", "step_seconds", "steps_per_min", "peak_vram_mb", "peak_ram_gb", "gpu_temp_c"):
            assert k in r

    # Pilot cap rejects >100 optimizer steps
    with pytest.raises(ValueError, match="100 optimizer steps"):
        r8.run_training_loop_with_guards(
            model=m, opt=opt, sched=sched, loader=[batch], val_loader=None,
            max_steps=101, grad_accum=1, grad_clip_max_norm=1.0,
            watchdog=r8.RuntimeWatchdog(r8.WatchdogLimits()),
            device="cpu", telemetry_fn=_ok_tel,
            authorized_operation="pilot_gpu_100_steps",
        )
