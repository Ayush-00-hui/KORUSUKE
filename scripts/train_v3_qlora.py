"""Phase 24: Fail-closed gated QLoRA trainer CLI for KORUSUKE Companion V3.

Modes:
  - `--mode preflight` : Non-training Gate A (automated) + Gate C hardware/thermal/VRAM check.
  - `--mode propose`   : Emits Gate D pilot proposal JSON (`docs/reports/v3_pilot_proposal.json`)
                         bound to dataset hashes, base model revision, config, ETA, and criteria.
                         Does NOT launch GPU training.
  - `--mode pilot`     : BLOCKED unless Gates A (incl. owner review APPROVED), B, C, D (digest-bound
                         owner approval JSON), and F ALL pass!
  - `--mode extended`  : BLOCKED unless Gates A, B, C, E (pilot acceptance PASS + separate extended
                         approval JSON), and F ALL pass!

Never unloads active Ollama models automatically. Never overwrites `v1`, `v2_1`, `7B`, or
existing run directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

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
    verify_completion_loss_mask,
)

DATA_V3_DIR = ROOT / "data" / "training_v3"
DEFAULT_DATASET_VERSION = "v3_0"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
PINNED_BASE_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
DEFAULT_PROPOSAL_PATH = ROOT / "docs" / "reports" / "v3_pilot_proposal.json"


def _gpu_snapshot() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.free,memory.total,temperature.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        name, used, free, total, temp, drv = [x.strip() for x in out.split(",")[:6]]
        return {
            "available": True,
            "name": name,
            "vram_used_mb": int(float(used)),
            "vram_free_mb": int(float(free)),
            "vram_total_mb": int(float(total)),
            "temp_c": float(temp),
            "driver": drv,
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def _ollama_running_models(base_url: str = "http://127.0.0.1:11434") -> list[str]:
    try:
        ps = json.loads(urllib.request.urlopen(f"{base_url}/api/ps", timeout=2).read())
        return [str(m.get("name")) for m in ps.get("models", []) if m.get("name")]
    except Exception:
        return []


def collect_hardware_snapshot() -> tuple[dict[str, Any], dict[str, str]]:
    import datasets
    import peft
    import torch
    import transformers
    import trl
    import bitsandbytes as bnb

    gpu = _gpu_snapshot()
    disk = shutil.disk_usage(ROOT)
    ram = psutil.virtual_memory()
    running_ollama = _ollama_running_models()

    cuda_bf16_ok = False
    cuda_err = ""
    if torch.cuda.is_available():
        try:
            a = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
            b = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
            c = a @ b
            torch.cuda.synchronize()
            cuda_bf16_ok = bool(torch.isfinite(c).all().item())
        except Exception as exc:
            cuda_err = str(exc)

    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "trl": trl.__version__,
        "bitsandbytes": bnb.__version__,
        "datasets": datasets.__version__,
    }
    snap = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gpu": gpu,
        "cuda_bf16_ok": cuda_bf16_ok,
        "cuda_error": cuda_err,
        "ram_total_gb": round(ram.total / 1e9, 2),
        "ram_available_gb": round(ram.available / 1e9, 2),
        "disk_free_gb": round(disk.free / 1e9, 2),
        "running_ollama_models": running_ollama,
    }
    return snap, versions


def _build_completion_mask_sample(tokenizer: Any, sample_messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Build & verify completion-only loss mask on a single real formatted example."""
    prompt_msgs = sample_messages[:-1]
    prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_text = tokenizer.apply_chat_template(sample_messages, tokenize=False, add_generation_prompt=False)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    gate = verify_completion_loss_mask(full_ids, labels, len(prompt_ids))
    return {"passed": gate.passed, "reasons": gate.reasons, "details": gate.details}


def _run_training(args: argparse.Namespace, ds_dir: Path, run_dir: Path, manifest: dict[str, Any], versions: dict[str, str]) -> int:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=args.revision, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Gate B: verify chat template hash & assistant-only loss masking BEFORE GPU training
    first_row = json.loads((ds_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    mask_check = _build_completion_mask_sample(tokenizer, first_row["messages"])
    chat_tmpl_sha = hashlib.sha256(str(tokenizer.chat_template or "").encode("utf-8")).hexdigest()
    repro_record = {
        "base_model": args.base_model,
        "pinned_revision": args.revision,
        "tokenizer_name": args.base_model,
        "chat_template_sha256": chat_tmpl_sha,
        "objective": "completion_only_sft",
        "quantization": "nf4_double_quant_bf16",
        "lora_config": {"r": 16, "alpha": 32, "dropout": 0.05},
        "dataset_hashes": manifest["sha256"],
        "seed": args.seed,
        "dependency_versions": versions,
        "hyperparameters": {
            "max_steps": args.max_steps,
            "lr": args.lr,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "max_length": args.max_length,
        },
        "output_dir": str(run_dir),
        "loss_mask_verified": mask_check["passed"],
    }
    check_gate_b_reproducibility(repro_record).require()

    t_start = time.perf_counter()
    watchdog = TrainingStopController(max_temp_c=args.max_temp_c, max_wall_seconds=args.max_wall_seconds)

    class _GateWatchdog(TrainerCallback):
        def on_step_end(self, _args, state, control, logs=None, **_kwargs):
            snap = _gpu_snapshot()
            temp_c = snap.get("temp_c") if snap.get("available") else None
            loss_val = None
            if state.log_history and "loss" in state.log_history[-1]:
                loss_val = float(state.log_history[-1]["loss"])
            stop, reason = watchdog.evaluate(
                loss=loss_val,
                temp_c=temp_c,
                elapsed_seconds=time.perf_counter() - t_start,
            )
            if stop:
                print(f"WATCHDOG STOP at step {state.global_step}: {reason}", flush=True)
                control.should_training_stop = True

    ds = load_dataset("json", data_files={"train": str(ds_dir / "train.jsonl"), "validation": str(ds_dir / "val.jsonl")})
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        revision=args.revision,
        quantization_config=bnb_cfg,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    ckpt_dir = run_dir / "checkpoints"
    adapter_dir = run_dir / "adapter"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "reproducibility.json").write_text(json.dumps(repro_record, indent=2), encoding="utf-8")

    sft_cfg = SFTConfig(
        output_dir=str(ckpt_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(5, args.max_steps // 10),
        max_length=args.max_length,
        packing=False,
        completion_only_loss=True,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        seed=args.seed,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=max(20, args.max_steps // 2),
        save_strategy="steps",
        save_steps=max(20, args.max_steps // 2),
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        processing_class=tokenizer,
        peft_config=lora_cfg,
        callbacks=[_GateWatchdog()],
    )
    res = trainer.train()
    elapsed = time.perf_counter() - t_start
    eval_metrics = trainer.evaluate()
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    summary = {
        "run_id": args.run_id,
        "mode": args.mode,
        "base_model": args.base_model,
        "pinned_revision": args.revision,
        "dataset_version": args.dataset_version,
        "elapsed_seconds": round(elapsed, 2),
        "train_loss": round(float(res.training_loss), 4),
        "eval_loss": round(float(eval_metrics.get("eval_loss", 0.0)), 4),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "adapter_dir": str(adapter_dir),
    }
    (run_dir / "train_v3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("V3 TRAINING COMPLETE:", json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["preflight", "propose", "pilot", "extended"], default="preflight")
    parser.add_argument("--dataset-version", default=DEFAULT_DATASET_VERSION)
    parser.add_argument("--run-id", default=time.strftime("v3_%Y%m%d_%H%M%S"))
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--revision", default=PINNED_BASE_REVISION)
    parser.add_argument("--target-ollama-tag", default="korusuke-companion-v3:3b")
    parser.add_argument("--max-steps", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-free-vram-mb", type=int, default=4500)
    parser.add_argument("--max-temp-c", type=float, default=85.0)
    parser.add_argument("--max-wall-seconds", type=float, default=1800.0)
    parser.add_argument("--proposal-path", default=str(DEFAULT_PROPOSAL_PATH))
    parser.add_argument("--approval-path", default="")
    parser.add_argument("--pilot-acceptance-path", default="")
    parser.add_argument("--extended-approval-path", default="")
    args = parser.parse_args()

    ds_dir = DATA_V3_DIR / args.dataset_version
    run_dir = DATA_V3_DIR / "runs" / args.run_id
    proposal_path = Path(args.proposal_path)

    try:
        if args.mode in ("preflight", "propose"):
            gate_a = check_gate_a_dataset(ds_dir, require_owner_review_approved=False).require()
            snap, versions = collect_hardware_snapshot()
            gate_c = check_gate_c_hardware(
                snap, min_free_vram_mb=args.min_free_vram_mb, max_temp_c=args.max_temp_c
            )
            gate_f = check_gate_f_artifact_protection(run_dir, target_ollama_tag=args.target_ollama_tag)
            manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))

            result = {
                "mode": args.mode,
                "gate_a_automated": {"passed": gate_a.passed, "details": gate_a.details},
                "gate_c_hardware": {"passed": gate_c.passed, "reasons": gate_c.reasons, "snapshot": snap},
                "gate_f_artifact_protection": {"passed": gate_f.passed, "reasons": gate_f.reasons},
                "dependency_versions": versions,
            }
            if args.mode == "propose":
                proposal = build_pilot_proposal(
                    dataset_manifest=manifest,
                    base_model=args.base_model,
                    pinned_revision=args.revision,
                    pilot_steps=args.max_steps,
                    lr=args.lr,
                    lora_rank=16,
                    lora_alpha=32,
                    max_length=args.max_length,
                    batch_size=args.batch_size,
                    grad_accum=args.grad_accum,
                    output_run_dir=str(run_dir.relative_to(ROOT).as_posix()),
                    eta_minutes_est="8-12",
                    peak_vram_gb_est=5.2,
                    peak_ram_gb_est=7.5,
                )
                proposal_path.parent.mkdir(parents=True, exist_ok=True)
                proposal_path.write_text(json.dumps(proposal, indent=2, ensure_ascii=False), encoding="utf-8")
                result["proposal_path"] = str(proposal_path)
                result["proposal_digest"] = proposal["proposal_digest"]
                result["note"] = "Proposal emitted only. NO training executed. Explicit owner approval required."
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if (gate_a.passed and gate_c.passed and gate_f.passed) else 1

        # Training modes: strictly fail-closed across ALL applicable gates!
        check_gate_a_dataset(ds_dir, require_owner_review_approved=True).require()
        manifest = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
        check_gate_f_artifact_protection(run_dir, target_ollama_tag=args.target_ollama_tag).require()

        if args.mode == "pilot":
            if not (10 <= args.max_steps <= 120):
                raise GateBlockedError("Gate D (Pilot Step Budget)", [f"max_steps={args.max_steps}_outside_10_to_120"])
            if not args.approval_path:
                raise GateBlockedError("Gate D (Pilot Approval)", ["missing_--approval-path"])
            check_gate_d_pilot_approval(proposal_path, Path(args.approval_path), manifest["sha256"]["train"]).require()
        elif args.mode == "extended":
            if not args.pilot_acceptance_path or not args.extended_approval_path:
                raise GateBlockedError("Gate E (Pilot Acceptance)", ["missing_acceptance_or_extended_approval_path"])
            check_gate_e_pilot_acceptance(
                Path(args.pilot_acceptance_path),
                Path(args.extended_approval_path),
                expected_dataset_version=args.dataset_version,
                expected_base_model=args.base_model,
            ).require()

        snap, versions = collect_hardware_snapshot()
        check_gate_c_hardware(snap, min_free_vram_mb=args.min_free_vram_mb, max_temp_c=args.max_temp_c).require()
        return _run_training(args, ds_dir, run_dir, manifest, versions)

    except GateBlockedError as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
