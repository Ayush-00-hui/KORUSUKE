"""Phase 9 (Gates 2-4): Safe, versioned, resumable QLoRA trainer for KORUSUKE Companion V2.

Fixes every confirmed v1 defect in `scripts/train_hinglish_qlora.py` (which is preserved untouched):
  - NEVER overwrites v1 `adapter_korusuke_3b`, `checkpoints_3b`, or `train_summary.json`.
  - NEVER unloads active Ollama models automatically (requires explicit `--allow-unload-ollama`).
  - Pins exact base model revision (`Qwen/Qwen2.5-3B-Instruct@aa8e7253...`).
  - Verifies Gate 1 dataset manifest SHA-256 & `zero_eval_contamination == true` before running.
  - Supports `--mode preflight` (Gate 2 hardware/CUDA/VRAM/temp/package check without training),
    `--mode pilot` (50-100 optimizer steps), and `--mode extended` (requires `--approve-extended`).
  - Uses conservative LR (`8e-5`), BF16 compute, NF4 double quant, LoRA r=16/alpha=32/dropout=0.05,
    TRL `completion_only_loss` when supported, GPU temperature watchdog, and resumable checkpoints.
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
DATA_V2_DIR = ROOT / "data" / "training_v2"
DEFAULT_DATASET_VERSION = "v2_0"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
PINNED_BASE_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"


def _gpu_snapshot() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.free,memory.total,temperature.gpu,driver_version", "--format=csv,noheader,nounits"],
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


def _unload_ollama_explicit(base_url: str = "http://127.0.0.1:11434") -> list[str]:
    unloaded: list[str] = []
    for name in _ollama_running_models(base_url):
        req = urllib.request.Request(
            f"{base_url}/api/chat",
            data=json.dumps({"model": name, "messages": [], "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=5).read()
        unloaded.append(name)
    return unloaded


def _verify_dataset_gate1(ds_dir: Path) -> dict[str, Any]:
    manifest_path = ds_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Gate 1 manifest at {manifest_path}. Run scripts/prepare_v2_dataset.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("zero_eval_contamination"):
        raise RuntimeError("Gate 1 FAIL: dataset has non-zero eval contamination!")
    for split in ("train", "val", "test"):
        fp = ds_dir / f"{split}.jsonl"
        sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        if sha != manifest["sha256"][split]:
            raise RuntimeError(f"Dataset SHA-256 mismatch on {fp}!")
    return manifest


def run_preflight(ds_dir: Path, run_dir: Path, *, min_free_vram_mb: int = 4500, max_temp_c: float = 85.0) -> dict[str, Any]:
    import datasets
    import peft
    import torch
    import transformers
    import trl
    import bitsandbytes as bnb

    manifest = _verify_dataset_gate1(ds_dir)
    gpu = _gpu_snapshot()
    disk = shutil.disk_usage(ROOT)
    ram = psutil.virtual_memory()
    running_ollama = _ollama_running_models()

    # Tiny real CUDA BF16 tensor sanity check on RTX 5070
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
    checks = {
        "gate1_dataset_verified": True,
        "cuda_bf16_ok": cuda_bf16_ok,
        "vram_ok": gpu.get("available", False) and gpu.get("vram_free_mb", 0) >= min_free_vram_mb,
        "temp_ok": gpu.get("available", False) and gpu.get("temp_c", 99.0) < max_temp_c,
        "disk_ok": (disk.free / 1e9) >= 20.0,
        "no_ollama_contention": len(running_ollama) == 0,
    }
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base_model": DEFAULT_BASE_MODEL,
        "pinned_revision": PINNED_BASE_REVISION,
        "dataset_version": manifest["dataset_version"],
        "splits": manifest["splits"],
        "versions": versions,
        "gpu": gpu,
        "ram_total_gb": round(ram.total / 1e9, 2),
        "ram_available_gb": round(ram.available / 1e9, 2),
        "disk_free_gb": round(disk.free / 1e9, 2),
        "running_ollama_models": running_ollama,
        "cuda_error": cuda_err,
        "checks": checks,
        "gate2_pass": all(checks.values()),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "preflight.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["preflight", "pilot", "extended"], default="preflight")
    parser.add_argument("--dataset-version", default=DEFAULT_DATASET_VERSION)
    parser.add_argument("--run-id", default=time.strftime("v2_%Y%m%d_%H%M%S"))
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--revision", default=PINNED_BASE_REVISION)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-free-vram-mb", type=int, default=4500)
    parser.add_argument("--max-temp-c", type=float, default=85.0)
    parser.add_argument("--resume-from-checkpoint", default="")
    parser.add_argument("--allow-unload-ollama", action="store_true")
    parser.add_argument("--approve-extended", action="store_true")
    args = parser.parse_args()

    if args.mode == "extended" and not args.approve_extended:
        print("REFUSED: --mode extended requires explicit --approve-extended after pilot review.", file=sys.stderr)
        return 2
    if args.mode == "pilot" and not (10 <= args.max_steps <= 120):
        print("REFUSED: pilot --max-steps must be between 10 and 120.", file=sys.stderr)
        return 2

    ds_dir = DATA_V2_DIR / args.dataset_version
    run_dir = DATA_V2_DIR / "runs" / args.run_id
    if args.allow_unload_ollama:
        unloaded = _unload_ollama_explicit()
        if unloaded:
            print(f"Explicitly unloaded Ollama models: {unloaded}")

    preflight = run_preflight(ds_dir, run_dir, min_free_vram_mb=args.min_free_vram_mb, max_temp_c=args.max_temp_c)
    print(json.dumps(preflight, indent=2))
    if args.mode == "preflight":
        return 0 if preflight["gate2_pass"] else 1
    if not preflight["gate2_pass"]:
        print("REFUSED: Gate 2 preflight failed. Resolve failing checks before training.", file=sys.stderr)
        return 1

    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    class _SafetyWatchdog(TrainerCallback):
        def on_step_end(self, _args, state, control, **_kwargs):
            snap = _gpu_snapshot()
            if snap.get("available") and snap.get("temp_c", 0.0) >= args.max_temp_c:
                print(f"STOPPING: GPU temp {snap['temp_c']}C >= limit {args.max_temp_c}C at step {state.global_step}")
                control.should_training_stop = True

    ds = load_dataset("json", data_files={"train": str(ds_dir / "train.jsonl"), "validation": str(ds_dir / "val.jsonl")})
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=args.revision, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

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
        callbacks=[_SafetyWatchdog()],
    )
    t0 = time.perf_counter()
    res = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
    elapsed = time.perf_counter() - t0
    eval_metrics = trainer.evaluate()
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "run_id": args.run_id,
        "mode": args.mode,
        "base_model": args.base_model,
        "pinned_revision": args.revision,
        "dataset_version": args.dataset_version,
        "max_steps": args.max_steps,
        "lr": args.lr,
        "seed": args.seed,
        "elapsed_seconds": round(elapsed, 2),
        "train_loss": round(float(res.training_loss), 4),
        "eval_loss": round(float(eval_metrics.get("eval_loss", 0.0)), 4),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "adapter_dir": str(adapter_dir),
    }
    (run_dir / "train_v2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("V2 TRAINING COMPLETE:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
