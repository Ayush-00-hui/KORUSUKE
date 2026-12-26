"""4-bit NF4 QLoRA trainer for KORUSUKE Hinglish + Tool-Calling Qwen2.5-3B-Instruct.

Optimized for NVIDIA RTX 5070 Laptop GPU (8 GB VRAM):
  - Evicts any active Ollama models first so VRAM starts clean
  - 4-bit NF4 quantization + bfloat16 compute + paged_adamw_8bit + gradient checkpointing
  - Evaluates on val.jsonl and saves adapter to data/training/adapter_korusuke_3b
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "training"
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"


def unload_ollama_models(base_url: str = "http://127.0.0.1:11434") -> None:
    try:
        ps = json.loads(urllib.request.urlopen(f"{base_url}/api/ps", timeout=3).read())
        for m in ps.get("models", []):
            name = m.get("name")
            if not name:
                continue
            req = urllib.request.Request(
                f"{base_url}/api/chat",
                data=json.dumps({"model": name, "messages": [], "keep_alive": 0}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=5).read()
            print(f"Unloaded Ollama model '{name}' to reclaim VRAM.")
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--max-steps", type=int, default=450)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-4)
    args = parser.parse_args()

    unload_ollama_models()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for QLoRA training.")

    free_b, total_b = torch.cuda.mem_get_info()
    print(f"CUDA GPU: {torch.cuda.get_device_name(0)} | Free VRAM: {free_b/1e9:.2f} / {total_b/1e9:.2f} GB")

    train_file = DATA_DIR / "train.jsonl"
    val_file = DATA_DIR / "val.jsonl"
    if not train_file.is_file() or not val_file.is_file():
        raise FileNotFoundError("Run scripts/prepare_hinglish_dataset.py first.")

    ds = load_dataset("json", data_files={"train": str(train_file), "validation": str(val_file)})
    print(f"Loaded train={len(ds['train'])}, val={len(ds['validation'])}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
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
        quantization_config=bnb_cfg,
        device_map="auto",
        low_cpu_mem_usage=True,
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

    ckpt_dir = DATA_DIR / "checkpoints_3b"
    adapter_dir = DATA_DIR / "adapter_korusuke_3b"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    sft_cfg = SFTConfig(
        output_dir=str(ckpt_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=25,
        max_length=args.max_length,
        packing=False,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=150,
        save_strategy="steps",
        save_steps=150,
        save_total_limit=2,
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
    )

    t0 = time.perf_counter()
    print("Starting 4-bit QLoRA training...")
    train_res = trainer.train()
    elapsed = time.perf_counter() - t0
    eval_metrics = trainer.evaluate()

    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    summary = {
        "base_model": args.base_model,
        "max_steps": args.max_steps,
        "elapsed_seconds": round(elapsed, 2),
        "train_loss": round(float(train_res.training_loss), 4),
        "eval_loss": round(float(eval_metrics.get("eval_loss", 0.0)), 4),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "adapter_dir": str(adapter_dir),
    }
    (DATA_DIR / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("TRAINING COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
