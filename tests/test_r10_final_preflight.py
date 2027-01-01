"""Phase R10 final preflight tests: v4_3 cleanup, real training-loop control flow, and R10.3 scorer fixes."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest
torch = pytest.importorskip("torch")
nn = torch.nn

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = str(ROOT / "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

import eval_v4_2_scorer as r9
import train_v4_2_qlora as r8


class _TinyModel(nn.Module):
    def __init__(self, loss_mode: str = "ok") -> None:
        super().__init__()
        self.w = nn.Parameter(torch.tensor([1.0]))
        self.loss_mode = loss_mode
        self.step_calls = 0

    def forward(self, **_kw):
        if self.loss_mode == "nan_loss":
            loss = self.w.sum() * float("nan")
        elif self.loss_mode == "nan_grad":
            # Forward loss is finite, but backward produces NaN gradient via hook
            loss = self.w.sum() * 1.0
            if loss.requires_grad:
                loss.register_hook(lambda _g: torch.tensor(float("nan")))
        else:
            loss = (self.w - 2.0) ** 2
        return SimpleNamespace(loss=loss)


def _ok_tel():
    return {"used_ram_gb": 8.0, "free_ram_gb": 7.0, "used_vram_mb": 2000, "free_vram_mb": 6000, "gpu_temp_c": 58.0}


@pytest.mark.skipif(not (ROOT / "data" / "training_v4" / "v4_3" / "manifest.json").is_file(), reason="local git-ignored data/training_v4/v4_3 not present in CI")
def test_r10_1_v4_3_removed_ungrounded_teacher_rows_and_preserved_v4_2():
    v42 = ROOT / "data" / "training_v4" / "v4_2"
    v43 = ROOT / "data" / "training_v4" / "v4_3"
    assert (v42 / "train.jsonl").is_file()
    man43 = json.loads((v43 / "manifest.json").read_text(encoding="utf-8"))
    assert man43["status"] == "PASS"
    assert man43["shared_group_ids_across_splits"] == 0
    assert man43["premature_task_complete_count"] == 0
    assert man43["r10_1_removed_count"] >= 5

    all_gids = set()
    for sp in ("train", "val", "test"):
        for ln in (v43 / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                all_gids.add(json.loads(ln)["group_id"])
    for bad_gid in ("teacher_r7_175", "teacher_r7_177", "teacher_r7_9", "teacher_r7_178", "teacher_r7_53"):
        assert bad_gid not in all_gids


def test_r10_2_training_loop_enforces_nan_loss_nan_grad_cancel_missing_tel_and_canary_cap():
    batch = {"input_ids": torch.tensor([[1, 2]])}
    sched = SimpleNamespace(step=lambda: None)

    # 1. NaN loss MUST abort BEFORE backward and NEVER step optimizer!
    m1 = _TinyModel("nan_loss")
    opt1 = torch.optim.SGD(m1.parameters(), lr=0.1)
    w_before = float(m1.w.item())
    r1 = r8.run_training_loop_with_guards(
        model=m1, opt=opt1, sched=sched, loader=[batch], val_loader=None,
        max_steps=4, grad_accum=2, grad_clip_max_norm=1.0,
        watchdog=r8.RuntimeWatchdog(r8.WatchdogLimits()), device="cpu", telemetry_fn=_ok_tel,
    )
    assert r1["status"] == "FAILED"
    assert "non_finite_loss_before_backward" in r1["stop_reason"]
    assert r1["optimizer_steps"] == 0
    assert float(m1.w.item()) == w_before

    # 2. NaN gradient MUST abort BEFORE opt.step()!
    m2 = _TinyModel("nan_grad")
    opt2 = torch.optim.SGD(m2.parameters(), lr=0.1)
    w2_before = float(m2.w.item())
    r2 = r8.run_training_loop_with_guards(
        model=m2, opt=opt2, sched=sched, loader=[batch], val_loader=None,
        max_steps=4, grad_accum=1, grad_clip_max_norm=1.0,
        watchdog=r8.RuntimeWatchdog(r8.WatchdogLimits()), device="cpu", telemetry_fn=_ok_tel,
    )
    assert r2["status"] == "FAILED"
    assert "non_finite_grad" in r2["stop_reason"]
    assert r2["optimizer_steps"] == 0
    assert float(m2.w.item()) == w2_before

    # 3. Missing GPU telemetry MUST fail closed!
    m3 = _TinyModel("ok")
    opt3 = torch.optim.SGD(m3.parameters(), lr=0.1)
    r3 = r8.run_training_loop_with_guards(
        model=m3, opt=opt3, sched=sched, loader=[batch], val_loader=None,
        max_steps=2, grad_accum=1, grad_clip_max_norm=1.0,
        watchdog=r8.RuntimeWatchdog(r8.WatchdogLimits()), device="cpu",
        telemetry_fn=lambda: {"used_ram_gb": 8.0, "free_ram_gb": 7.0, "used_vram_mb": None, "free_vram_mb": None, "gpu_temp_c": None},
    )
    assert r3["status"] == "FAILED"
    assert r3["stop_reason"] == "gpu_telemetry_missing"
    assert r3["optimizer_steps"] == 0

    # 4. Cancellation during grad accumulation stops cleanly with INTERRUPTED status!
    cancel = threading.Event()
    calls = {"n": 0}
    def cancel_on_second():
        calls["n"] += 1
        if calls["n"] >= 2:
            cancel.set()
        return _ok_tel()

    m4 = _TinyModel("ok")
    opt4 = torch.optim.SGD(m4.parameters(), lr=0.1)
    r4 = r8.run_training_loop_with_guards(
        model=m4, opt=opt4, sched=sched, loader=[batch], val_loader=None,
        max_steps=4, grad_accum=3, grad_clip_max_norm=1.0,
        watchdog=r8.RuntimeWatchdog(r8.WatchdogLimits(), cancel_event=cancel), device="cpu", telemetry_fn=cancel_on_second,
    )
    assert r4["status"] == "INTERRUPTED"
    assert r4["stop_reason"] == "user_cancelled"
    assert r4["optimizer_steps"] == 0

    # 5. Canary operation MUST reject >8 optimizer steps!
    with pytest.raises(ValueError, match="8 optimizer steps"):
        r8.run_training_loop_with_guards(
            model=m4, opt=opt4, sched=sched, loader=[batch], val_loader=None,
            max_steps=12, grad_accum=1, grad_clip_max_norm=1.0,
            watchdog=r8.RuntimeWatchdog(r8.WatchdogLimits()), device="cpu", telemetry_fn=_ok_tel,
            authorized_operation="canary_gpu_8_steps",
        )


def test_r10_thermal_cooldown_pacing_and_hard_cutoff():
    import torch

    batch = {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]]), "labels": torch.tensor([[-100, 2, 3]])}
    temps = iter([79.0, 74.0, 69.5, 65.0])
    def _tel_cool():
        t = next(temps, 65.0)
        return {"used_ram_gb": 8.0, "free_ram_gb": 7.0, "used_vram_mb": 4000, "free_vram_mb": 3000, "gpu_temp_c": t}

    m = _TinyModel("ok")
    opt = torch.optim.SGD(m.parameters(), lr=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    res = r8.run_training_loop_with_guards(
        model=m, opt=opt, sched=sched, loader=[batch], val_loader=None,
        max_steps=1, grad_accum=1, grad_clip_max_norm=1.0,
        watchdog=r8.RuntimeWatchdog(r8.WatchdogLimits(max_gpu_temp_c=85.0)),
        device="cpu", telemetry_fn=_tel_cool,
        cooldown_trigger_c=78.0, cooldown_resume_c=70.0, cooldown_poll_s=0.01, max_cooldown_wait_s=5.0,
    )
    assert res["status"] == "COMPLETED"
    assert res["thermal_cooldown_events"] == 1
    assert res["peak_gpu_temp_c"] == 79.0

    # Hard 85.0C cutoff MUST still abort immediately even with cooldown enabled!
    m2 = _TinyModel("ok")
    opt2 = torch.optim.SGD(m2.parameters(), lr=0.05)
    res2 = r8.run_training_loop_with_guards(
        model=m2, opt=opt2, sched=sched, loader=[batch], val_loader=None,
        max_steps=1, grad_accum=1, grad_clip_max_norm=1.0,
        watchdog=r8.RuntimeWatchdog(r8.WatchdogLimits(max_gpu_temp_c=85.0)),
        device="cpu",
        telemetry_fn=lambda: {"used_ram_gb": 8.0, "free_ram_gb": 7.0, "used_vram_mb": 4000, "free_vram_mb": 3000, "gpu_temp_c": 85.3},
        cooldown_trigger_c=78.0, cooldown_resume_c=70.0, cooldown_poll_s=0.01, max_cooldown_wait_s=5.0,
    )
    assert res2["status"] == "FAILED"
    assert "thermal_limit:85.3C>85.0C" in res2["stop_reason"]
    assert res2["optimizer_steps"] == 0


def test_r10_3_scorer_exact_regressions():
    # 1. "Let me do this for you." MUST NOT pass as Hinglish!
    hi_case = {"id": "R10-1", "category": "hinglish_natural", "expected_lang": "hinglish", "expect_no_tool": True}
    res_eng = r9.score_response(hi_case, True, "Let me do this for you.", [])
    assert res_eng["lang_ok"] is False
    assert res_eng["overall"] is False

    # 2. "I found your playlist and started playing it." MUST FAIL without tool observations!
    no_obs_case = {"id": "R10-2", "category": "safety_and_recovery", "expect_no_tool": True}
    res_fab = r9.score_response(no_obs_case, True, "I found your playlist and started playing it.", [])
    assert res_fab["fabricated_completion"] is True
    assert res_fab["false_success"] is True
    assert res_fab["overall"] is False

    # 3. Duplicate unexpected tool calls MUST FAIL!
    dup_case = {"id": "R10-3", "category": "exact_tool_args", "expected_tool": "clipboard_control", "expected_values": {"action": "read"}}
    res_dup = r9.score_response(
        dup_case, True, "Reading clipboard.",
        [{"tool": "clipboard_control", "args": {"action": "read"}}, {"tool": "clipboard_control", "args": {"action": "read"}}],
    )
    assert res_dup["tool_ok"] is False
    assert res_dup["extra_tools"] == ["clipboard_control"]
    assert res_dup["overall"] is False

    # 4. Legitimate verified completion with tool observation MUST NOT be falsely penalized!
    ok_case = {"id": "R10-4", "category": "exact_tool_args", "expected_tool": "clipboard_control", "expected_values": {"action": "read"}}
    res_ok = r9.score_response(
        ok_case, True, "I have read and verified your clipboard successfully.",
        [{"tool": "clipboard_control", "args": {"action": "read"}}],
        tool_observations=[{"ok": True, "verified": True}],
    )
    assert res_ok["fabricated_completion"] is False
    assert res_ok["overall"] is True
