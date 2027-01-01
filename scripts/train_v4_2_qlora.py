"""Phase R8: Real, Fail-Closed QLoRA Training Engine for KORUSUKE V4.2.

Features:
  - Uses ONE shared real-tokenizer ChatML preprocessing + assistant-only masking pipeline
    for BOTH `--inspect-batches` (CPU-only audit) AND actual QLoRA optimization.
  - Strictly masks `system`, `user`, `tool`, and `pad` tokens to `-100`.
  - Actual 4-bit NF4 double-quantized QLoRA loading (`Qwen/Qwen2.5-3B-Instruct` pinned revision),
    LoRA initialization (`r=16, alpha=32, dropout=0.05`), AdamW, cosine scheduler, gradient accumulation,
    gradient clipping, validation loop, early stopping, checkpoint saving, reproducible seeds, and
    unique non-overwriting run directories under `data/training_v4/runs/<run_id>/`.
  - Immutable proposal JSON bound to dataset hashes, all 4 holdout hashes, model & tokenizer revision,
    effective hyperparameters, code SHA-256, resource budget, output dir, and candidate model tag.
  - SEPARATE owner approval artifact (`data/training_v4/canary_approval.json`) referencing the exact
    immutable proposal digest and authorized operation. Agent NEVER creates approval files.
  - Full runtime watchdogs: non-finite loss/grad, OOM, low RAM, low VRAM, GPU thermal limit,
    validation deterioration, max wall time, cancellation, protected model tags, concurrent GPU load.

NEVER executes GPU training unless ALL gates + separate owner approval pass!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "data" / "training_v4" / "v4_4"
PROPOSAL_PATH = ROOT / "docs" / "reports" / "v4_4_canary_proposal.json"
APPROVAL_PATH = ROOT / "data" / "training_v4" / "canary_approval.json"
PILOT_PROPOSAL_PATH = ROOT / "docs" / "reports" / "v4_4_pilot_proposal.json"
PILOT_APPROVAL_PATH = ROOT / "data" / "training_v4" / "pilot_approval.json"
CODE_VERSION_TAG = "train_v4_2_qlora_r11_pilot_v1"

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
PINNED_MODEL_REV = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
PINNED_TOKENIZER_REV = "aa8e72537993ba99e69dfaafa59ed015b17504d1"

PROTECTED_TAGS = frozenset({
    "qwen2.5:7b-instruct-q4_K_M",
    "qwen2.5:3b-instruct-q4_K_M",
    "korusuke-hinglish:3b",
    "korusuke-companion-v2_1:3b",
    "korusuke-companion-v3_1:3b",
    "korusuke-companion-v3:3b",
})

HOLDOUT_FILES = {
    "eval_v2_frozen": ROOT / "datasets" / "eval_v2_frozen.jsonl",
    "eval_v3_independent": ROOT / "datasets" / "eval_v3_independent.jsonl",
    "eval_v4_realistic": ROOT / "datasets" / "eval_v4_realistic.jsonl",
    "eval_v5_acceptance": ROOT / "datasets" / "eval_v5_acceptance.jsonl",
}


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _canonical_digest(obj: dict[str, Any]) -> str:
    clean = {k: v for k, v in obj.items() if k != "proposal_digest"}
    raw = json.dumps(clean, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# Shared REAL Tokenizer ChatML Encoding + Assistant-Only Loss Masking (R8.2)
# ---------------------------------------------------------------------------

def load_pinned_tokenizer(local_files_only: bool = True):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        revision=PINNED_TOKENIZER_REV,
        local_files_only=local_files_only,
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def tokenize_and_mask_row(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    max_length: int = 1280,
) -> dict[str, Any]:
    """Build exact token `input_ids`, `attention_mask`, and assistant-only `labels`.

    `system`, `user`, `tool`, and `pad` tokens ALWAYS get `-100`.
    ONLY `assistant` content tokens + closing `<|im_end|>` are supervised!
    Uses the exact same function for both CPU auditing and live GPU training.
    """
    input_ids: list[int] = []
    labels: list[int] = []
    role_counts = {"system": 0, "user": 0, "tool": 0, "assistant": 0}
    supervised_spans: list[tuple[int, int]] = []

    im_end_str = "<|im_end|>"
    for m in messages:
        role = str(m.get("role") or "user")
        content = str(m.get("content") or "")
        header_ids = tokenizer.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
        body_ids = tokenizer.encode(content, add_special_tokens=False)
        end_ids = tokenizer.encode(f"{im_end_str}\n", add_special_tokens=False)
        im_end_tok = tokenizer.encode(im_end_str, add_special_tokens=False)

        # Header always masked (-100)
        input_ids.extend(header_ids)
        labels.extend([-100] * len(header_ids))

        if role == "assistant":
            start = len(input_ids)
            input_ids.extend(body_ids)
            labels.extend(body_ids)
            # Supervise closing <|im_end|>, mask trailing newline
            input_ids.extend(end_ids)
            sup_end = len(im_end_tok)
            labels.extend(end_ids[:sup_end])
            labels.extend([-100] * max(0, len(end_ids) - sup_end))
            supervised_spans.append((start, start + len(body_ids) + sup_end))
            role_counts["assistant"] += len(body_ids) + sup_end
        else:
            input_ids.extend(body_ids)
            labels.extend([-100] * len(body_ids))
            input_ids.extend(end_ids)
            labels.extend([-100] * len(end_ids))
            role_counts[role if role in role_counts else "user"] += len(header_ids) + len(body_ids) + len(end_ids)

    raw_len = len(input_ids)
    truncated = raw_len > max_length
    if truncated:
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]

    sup_tokens = sum(1 for y in labels if y != -100)
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
        "raw_token_len": raw_len,
        "truncated": truncated,
        "supervised_token_count": sup_tokens,
        "supervised_spans": supervised_spans,
        "role_counts": role_counts,
    }


def collate_masked_batch(batch: list[dict[str, Any]], pad_token_id: int) -> dict[str, Any]:
    import torch

    max_l = max(len(x["input_ids"]) for x in batch)
    ids, masks, lbls = [], [], []
    for x in batch:
        pad = max_l - len(x["input_ids"])
        ids.append(x["input_ids"] + [pad_token_id] * pad)
        masks.append(x["attention_mask"] + [0] * pad)
        lbls.append(x["labels"] + [-100] * pad)
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
        "labels": torch.tensor(lbls, dtype=torch.long),
    }


def build_trainable_optimizer(model: Any, *, lr: float, weight_decay: float = 0.01) -> tuple[Any, int, int]:
    """Build bitsandbytes PagedAdamW8bit optimizing ONLY trainable adapter parameters."""
    import bitsandbytes as bnb

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters found for optimizer.")
    trainable_count = sum(p.numel() for p in trainable_params)
    total_count = sum(p.numel() for p in model.parameters())
    opt = bnb.optim.PagedAdamW8bit(trainable_params, lr=lr, weight_decay=weight_decay)
    return opt, trainable_count, total_count


def list_competing_gpu_apps() -> list[dict[str, str]]:
    """Read-only report of processes holding GPU contexts (never terminates anything)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        apps: list[dict[str, str]] = []
        for ln in out.splitlines():
            if not ln.strip():
                continue
            parts = [p.strip() for p in ln.split(",", 1)]
            apps.append({"pid": parts[0], "process_name": parts[1] if len(parts) > 1 else "unknown"})
        return apps
    except Exception:
        return []


def audit_real_token_masks(ds_dir: Path = DS_DIR, max_length: int = 1024, skip_over_length: bool = True) -> dict[str, Any]:
    """Audit EVERY row in `train.jsonl` using the REAL pinned Qwen2.5 tokenizer on CPU."""
    tok = load_pinned_tokenizer(local_files_only=True)
    train_fp = ds_dir / "train.jsonl"
    rows = [json.loads(ln) for ln in train_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]

    raw_lens: list[int] = []
    truncated_rows = 0
    skipped_over_length: list[dict[str, Any]] = []
    empty_sup_rows = 0
    decoded_examples: list[dict[str, Any]] = []
    non_asst_supervised = 0

    for i, r in enumerate(rows):
        msgs = r.get("messages") or []
        enc = tokenize_and_mask_row(tok, msgs, max_length=max_length)
        raw_lens.append(enc["raw_token_len"])
        if enc["raw_token_len"] > max_length:
            skipped_over_length.append({
                "row_index": i,
                "raw_token_len": enc["raw_token_len"],
                "category": str(r.get("category") or ""),
                "group_id": str(r.get("group_id") or ""),
                "turns": len(msgs),
                "has_tool_turns": any(m.get("role") == "tool" for m in msgs),
            })
            if skip_over_length:
                # Preserved intact on disk, excluded from training batch so ZERO unsafe truncation occurs!
                continue
            truncated_rows += 1
        if enc["supervised_token_count"] == 0:
            empty_sup_rows += 1

        # Independent boundary verification: re-verify supervised positions only cover assistant spans
        allowed_pos: set[int] = set()
        for s, e in enc["supervised_spans"]:
            for p in range(s, min(e, len(enc["labels"]))):
                allowed_pos.add(p)
        for p, y in enumerate(enc["labels"]):
            if y != -100 and p not in allowed_pos:
                non_asst_supervised += 1

        # Capture 3 decoded examples (1 chat, 1 multi-turn tool, 1 failed tool)
        cat = str(r.get("category") or "")
        want_cat = (
            (cat == "natural_conversation" and not any(x["kind"] == "chat" for x in decoded_examples))
            or (cat == "laptop_tool_trajectory" and not any(x["kind"] == "tool_traj" for x in decoded_examples))
            or (cat == "failure_recovery" and any(m.get("role") == "tool" for m in msgs) and not any(x["kind"] == "failed_tool" for x in decoded_examples))
        )
        if want_cat:
            sup_tok_ids = [t for t, y in zip(enc["input_ids"], enc["labels"]) if y != -100]
            masked_tok_ids = [t for t, y in zip(enc["input_ids"], enc["labels"]) if y == -100]
            decoded_examples.append({
                "kind": "failed_tool" if cat == "failure_recovery" else ("tool_traj" if cat == "laptop_tool_trajectory" else "chat"),
                "row_index": i,
                "category": cat,
                "roles": [m.get("role") for m in msgs],
                "raw_token_len": enc["raw_token_len"],
                "supervised_token_count": enc["supervised_token_count"],
                "masked_token_count": len(masked_tok_ids),
                "decoded_supervised_preview": tok.decode(sup_tok_ids)[:360],
                "decoded_masked_head_preview": tok.decode(masked_tok_ids[:60])[:220],
            })

    rs = sorted(raw_lens)
    n = len(rs)
    return {
        "tokenizer": BASE_MODEL,
        "tokenizer_revision": PINNED_TOKENIZER_REV,
        "dataset_dir": str(ds_dir),
        "rows_audited": n,
        "rows_eligible_without_truncation": n - len(skipped_over_length) if skip_over_length else n,
        "max_length": max_length,
        "skip_over_length_policy": skip_over_length,
        "tokens_p50": rs[n // 2] if n else 0,
        "tokens_p95": rs[min(n - 1, int(n * 0.95))] if n else 0,
        "tokens_p99": rs[min(n - 1, int(n * 0.99))] if n else 0,
        "tokens_max": rs[-1] if n else 0,
        "truncated_rows": truncated_rows,
        "skipped_over_length_count": len(skipped_over_length),
        "skipped_over_length_rows": skipped_over_length,
        "empty_supervision_rows": empty_sup_rows,
        "non_assistant_supervised_tokens": non_asst_supervised,
        "real_mask_audit_passed": (empty_sup_rows == 0 and non_asst_supervised == 0 and truncated_rows == 0),
        "decoded_examples": decoded_examples,
    }


# ---------------------------------------------------------------------------
# Immutable Proposal, Separate Owner Approval & Runtime Watchdogs (R8.3)
# ---------------------------------------------------------------------------

def compute_masked_lm_loss(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    labels: Any,
    *,
    use_bf16_autocast: bool = False,
) -> tuple[Any, int]:
    """Mathematically exact supervised-token-only Cross-Entropy loss (zero full-vocab logits spike!).

    Instead of projecting all `S` tokens through Qwen2.5's 151,936-vocab `lm_head` (~622 MB FP32
    logits + ~622 MB grad), computes `hidden_states` [B, S, H] (~3 MB BF16), selects ONLY shifted
    positions where `labels != -100`, runs `lm_head` strictly on those supervised assistant tokens,
    and computes `F.cross_entropy` in FP32 for exact numerical stability.
    """
    import contextlib
    import torch
    import torch.nn.functional as F

    # Resolve CausalLM backbone + lm_head through PEFT wrapper safely.
    causal = model.base_model.model if hasattr(model, "base_model") and hasattr(model.base_model, "model") else model
    backbone = causal.model if hasattr(causal, "model") else causal
    lm_head = causal.lm_head

    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_bf16_autocast and input_ids.is_cuda) else contextlib.nullcontext()
    with ctx:
        out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden = out.last_hidden_state[:, :-1, :]  # [B, S-1, H]
        shift_labels = labels[:, 1:]  # [B, S-1]
        valid_mask = shift_labels != -100
        n_sup = int(valid_mask.sum().item())
        if n_sup == 0:
            zero = (hidden.sum() * 0.0).float()
            return zero, 0
        sel_hidden = hidden[valid_mask]  # [N_sup, H]
        sel_targets = shift_labels[valid_mask]  # [N_sup]
        sel_logits = lm_head(sel_hidden)  # [N_sup, V] — ~8-12x smaller than [B, S, V]!
    # Compute CE loss strictly in FP32 outside autocast for maximum numerical stability.
    loss = F.cross_entropy(sel_logits.float(), sel_targets, reduction="mean")
    return loss, n_sup


def build_immutable_canary_proposal(
    *,
    ds_dir: Path = DS_DIR,
    max_length: int = 768,
    canary_steps: int = 8,
    lr: float = 4e-5,
    candidate_tag: str = "korusuke-companion-v4_4-canary:3b",
    max_gpu_temp_c: float = 82.0,
    cooldown_trigger_c: float | None = None,
    cooldown_resume_c: float = 70.0,
) -> dict[str, Any]:
    if max_gpu_temp_c > 85.0:
        raise ValueError(f"max_gpu_temp_c capped at 85.0C (2C below NVIDIA 87C target); got {max_gpu_temp_c}.")
    if cooldown_trigger_c is not None and not (cooldown_resume_c < cooldown_trigger_c < max_gpu_temp_c):
        raise ValueError(
            f"Invalid thermal pacing bounds: require resume ({cooldown_resume_c}) < trigger ({cooldown_trigger_c}) < max ({max_gpu_temp_c})."
        )
    man = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    resource_budget: dict[str, Any] = {
        "min_free_ram_gb": 5.5,
        "min_free_vram_mb": 6800,
        "max_gpu_temp_c": float(max_gpu_temp_c),
        "max_wall_minutes": 15.0,
        "est_peak_vram_gb": 5.5,
        "est_peak_ram_gb": 10.6,
        "est_duration_minutes": "2-6",
    }
    if cooldown_trigger_c is not None:
        resource_budget["cooldown_trigger_c"] = float(cooldown_trigger_c)
        resource_budget["cooldown_resume_c"] = float(cooldown_resume_c)
    code_sha = _lf_sha256(Path(__file__))
    proposal = {
        "schema": "korusuke_v4_4_immutable_canary_proposal",
        "authorized_operation": "canary_gpu_8_steps",
        "code_version": CODE_VERSION_TAG,
        "code_sha256": code_sha,
        "dataset_version": man["dataset_version"],
        "dataset_dir": "data/training_v4/v4_4",
        "dataset_sha256": man["sha256_lf"],
        "holdout_sha256": man["holdout_sha256_lf"],
        "base_model": BASE_MODEL,
        "base_model_revision": PINNED_MODEL_REV,
        "tokenizer_revision": PINNED_TOKENIZER_REV,
        "candidate_model_tag": candidate_tag,
        "output_run_dir": "data/training_v4/runs/v4_4_canary_pending",
        "objective": "completion_only_sft_masked_only_fp32_ce_no_truncation",
        "quantization": "nf4_double_quant_bf16",
        "loss_precision": "masked_supervised_tokens_only_fp32_cross_entropy_with_bf16_autocast_forward",
        "expandable_segments_windows": False,
        "expandable_segments_note": "Verified unsupported on Windows PyTorch 2.11.0+cu128 (UserWarning); disabled explicitly.",
        "optimizer": "bitsandbytes.optim.PagedAdamW8bit (trainable adapter params only)",
        "hyperparameters": {
            "canary_steps": canary_steps,
            "lr": lr,
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "batch_size": 1,
            "grad_accum": 16,
            "grad_clip_max_norm": 1.0,
            "max_length": max_length,
            "skip_over_length_without_truncation": True,
            "include_longest_sequences_in_canary": True,
            "gradient_checkpointing": True,
            "use_cache": False,
            "seed": 20270801,
        },
        "resource_budget": resource_budget,
        "stopping_conditions": [
            "non_finite_loss_or_grad_norm",
            "cuda_oom",
            "free_ram_below_1.0gb",
            "free_vram_below_400mb",
            f"gpu_temp_above_{int(max_gpu_temp_c)}c",
            "val_loss_deterioration_2_consecutive_evals",
            "wall_time_exceeds_15_minutes",
            "user_cancellation",
        ],
    }
    proposal["proposal_digest"] = _canonical_digest(proposal)
    return proposal


def build_immutable_pilot_proposal(
    *,
    ds_dir: Path = DS_DIR,
    max_length: int = 768,
    pilot_steps: int = 100,
    lr: float = 4e-5,
    eval_every_steps: int = 10,
    checkpoint_every_steps: int = 20,
    candidate_tag: str = "korusuke-companion-v4_4-pilot:3b",
    max_gpu_temp_c: float = 85.0,
    cooldown_trigger_c: float = 78.0,
    cooldown_resume_c: float = 70.0,
    max_wall_minutes: float = 60.0,
) -> dict[str, Any]:
    """Build immutable digest-bound proposal for the 100-step V4.4 full pilot (fresh LoRA from base model)."""
    if pilot_steps != 100:
        raise ValueError(f"Approved R11 pilot scope is 100 optimizer steps (got {pilot_steps}).")
    if max_gpu_temp_c > 85.0:
        raise ValueError(f"max_gpu_temp_c capped at 85.0C (2C below NVIDIA 87C target); got {max_gpu_temp_c}.")
    if not (cooldown_resume_c < cooldown_trigger_c < max_gpu_temp_c):
        raise ValueError("Invalid thermal pacing bounds: require resume < trigger < max.")
    man = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    code_sha = _lf_sha256(Path(__file__))
    proposal = {
        "schema": "korusuke_v4_4_immutable_pilot_proposal",
        "authorized_operation": "pilot_gpu_100_steps",
        "code_version": CODE_VERSION_TAG,
        "code_sha256": code_sha,
        "dataset_version": man["dataset_version"],
        "dataset_dir": "data/training_v4/v4_4",
        "dataset_sha256": man["sha256_lf"],
        "holdout_sha256": man["holdout_sha256_lf"],
        "base_model": BASE_MODEL,
        "base_model_revision": PINNED_MODEL_REV,
        "tokenizer_revision": PINNED_TOKENIZER_REV,
        "init_from_base_fresh_adapter": True,
        "canary_adapter_reused": False,
        "candidate_model_tag": candidate_tag,
        "output_run_dir": "data/training_v4/runs/v4_4_pilot_pending",
        "objective": "completion_only_sft_masked_only_fp32_ce_no_truncation",
        "quantization": "nf4_double_quant_bf16",
        "loss_precision": "masked_supervised_tokens_only_fp32_cross_entropy_with_bf16_autocast_forward",
        "expandable_segments_windows": False,
        "optimizer": "bitsandbytes.optim.PagedAdamW8bit (trainable adapter params only)",
        "hyperparameters": {
            "pilot_steps": pilot_steps,
            "lr": lr,
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "batch_size": 1,
            "grad_accum": 16,
            "grad_clip_max_norm": 1.0,
            "max_length": max_length,
            "skip_over_length_without_truncation": True,
            "shuffle_train_reproducibly": True,
            "measure_baseline_val_loss_before_training": True,
            "eval_every_steps": eval_every_steps,
            "val_eval_limit": None,
            "checkpoint_every_steps": checkpoint_every_steps,
            "save_best_val_checkpoint": True,
            "gradient_checkpointing": True,
            "use_cache": False,
            "seed": 20270801,
        },
        "resource_budget": {
            "min_free_ram_gb": 5.5,
            "min_free_vram_mb": 6800,
            "max_gpu_temp_c": float(max_gpu_temp_c),
            "cooldown_trigger_c": float(cooldown_trigger_c),
            "cooldown_resume_c": float(cooldown_resume_c),
            "max_wall_minutes": float(max_wall_minutes),
            "est_peak_vram_gb": 5.8,
            "est_peak_ram_gb": 10.6,
            "est_duration_minutes": "22-35 (worst-case 45-52)",
        },
        "base_canary_reference": {
            "run_dir": "data/training_v4/runs/v4_2_canary_20270101_154119",
            "canary_proposal_digest": "330701f80ee34159e6b3abce907c79d55a600b10933ab806844650fd0a67c29d",
            "canary_steps": 8,
            "canary_val_loss_start": 2.48496,
            "canary_val_loss_end": 2.13787,
            "canary_peak_vram_mb": 5780,
            "canary_peak_ram_gb": 10.22,
            "canary_peak_gpu_temp_c": 79.09,
            "canary_elapsed_seconds": 221.69,
            "canary_cooldown_events": 25,
            "canary_cooldown_seconds": 51.22,
            "canary_s_per_step_worst_case": 27.71,
        },
        "stopping_conditions": [
            "non_finite_loss_or_grad_norm",
            "cuda_oom",
            "free_ram_below_1.0gb",
            "free_vram_below_400mb",
            f"gpu_temp_above_{int(max_gpu_temp_c)}c",
            f"thermal_cooldown_pause_{int(cooldown_trigger_c)}c_to_{int(cooldown_resume_c)}c",
            "val_loss_deterioration_2_consecutive_evals",
            f"wall_time_exceeds_{int(max_wall_minutes)}_minutes",
            "user_cancellation",
        ],
    }
    proposal["proposal_digest"] = _canonical_digest(proposal)
    return proposal


@dataclass
class WatchdogLimits:
    min_free_ram_gb: float = 1.0
    min_free_vram_mb: int = 400
    max_gpu_temp_c: float = 82.0
    max_wall_seconds: float = 900.0
    max_val_deteriorations: int = 2


class RuntimeWatchdog:
    """Enforces non-finite, thermal, RAM, VRAM, validation-regression, runtime & cancel stops."""

    def __init__(self, limits: WatchdogLimits, cancel_event: threading.Event | None = None) -> None:
        self.limits = limits
        self.cancel_event = cancel_event or threading.Event()
        self.started_at = time.monotonic()
        self.best_val_loss: float | None = None
        self.val_worse_streak = 0

    def check_step(
        self,
        *,
        loss: float,
        grad_norm: float | None = None,
        free_ram_gb: float,
        free_vram_mb: int | None,
        gpu_temp_c: float | None,
        require_gpu_telemetry: bool = True,
    ) -> tuple[bool, str]:
        if self.cancel_event.is_set():
            return False, "user_cancelled"
        if not math.isfinite(loss):
            return False, f"non_finite_loss:{loss}"
        if grad_norm is not None and not math.isfinite(grad_norm):
            return False, f"non_finite_grad_norm:{grad_norm}"
        if require_gpu_telemetry and (free_vram_mb is None or gpu_temp_c is None):
            return False, "gpu_telemetry_missing"
        if free_ram_gb < self.limits.min_free_ram_gb:
            return False, f"ram_exhausted:{free_ram_gb:.2f}GB<{self.limits.min_free_ram_gb:.2f}GB"
        if free_vram_mb is not None and free_vram_mb < self.limits.min_free_vram_mb:
            return False, f"vram_exhausted:{free_vram_mb}MiB<{self.limits.min_free_vram_mb}MiB"
        if gpu_temp_c is not None and gpu_temp_c > self.limits.max_gpu_temp_c:
            return False, f"thermal_limit:{gpu_temp_c:.1f}C>{self.limits.max_gpu_temp_c:.1f}C"
        if (time.monotonic() - self.started_at) > self.limits.max_wall_seconds:
            return False, f"wall_time_exceeded:{self.limits.max_wall_seconds:.0f}s"
        return True, ""

    def check_resources_only(
        self,
        *,
        free_ram_gb: float,
        free_vram_mb: int | None,
        gpu_temp_c: float | None,
        require_gpu_telemetry: bool = True,
    ) -> tuple[bool, str]:
        return self.check_step(
            loss=0.0,
            grad_norm=0.0,
            free_ram_gb=free_ram_gb,
            free_vram_mb=free_vram_mb,
            gpu_temp_c=gpu_temp_c,
            require_gpu_telemetry=require_gpu_telemetry,
        )

    def record_val_loss(self, val_loss: float) -> tuple[bool, str]:
        if not math.isfinite(val_loss):
            return False, f"non_finite_val_loss:{val_loss}"
        if self.best_val_loss is None or val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.val_worse_streak = 0
            return True, ""
        self.val_worse_streak += 1
        if self.val_worse_streak >= self.limits.max_val_deteriorations:
            return False, f"val_loss_deteriorated:{self.val_worse_streak}_evals"
        return True, ""


def detect_concurrent_gpu_models() -> list[str]:
    try:
        data = json.loads(urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=2).read())
        return [str(m.get("name")) for m in data.get("models", []) if m.get("name")]
    except Exception:
        return []


def hardware_preflight(*, min_free_ram_gb: float = 5.5, min_free_vram_mb: int = 6800) -> tuple[bool, dict[str, Any], list[str]]:
    import psutil

    vm = psutil.virtual_memory()
    free_ram_gb = round(vm.available / (1024 ** 3), 2)
    total_ram_gb = round(vm.total / (1024 ** 3), 2)
    free_vram_mb = total_vram_mb = 0
    gpu_temp = None
    issues: list[str] = []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        total_vram_mb, free_vram_mb, gpu_temp = int(float(out.split(",")[0])), int(float(out.split(",")[1])), float(out.split(",")[2])
    except Exception as exc:
        issues.append(f"gpu_telemetry_unavailable:{exc}")

    active_ollama = detect_concurrent_gpu_models()
    if active_ollama:
        issues.append(f"concurrent_ollama_models_loaded:{active_ollama}")
    if free_ram_gb < min_free_ram_gb:
        issues.append(f"free_ram_low:{free_ram_gb}GB<{min_free_ram_gb}GB")
    if free_vram_mb < min_free_vram_mb:
        issues.append(f"free_vram_low:{free_vram_mb}MiB<{min_free_vram_mb}MiB")
    if gpu_temp is not None and gpu_temp > 82.0:
        issues.append(f"gpu_temp_high:{gpu_temp}C>82C")

    return len(issues) == 0, {
        "total_ram_gb": total_ram_gb,
        "free_ram_gb": free_ram_gb,
        "total_vram_mb": total_vram_mb,
        "free_vram_mb": free_vram_mb,
        "gpu_temp_c": gpu_temp,
        "active_ollama_models": active_ollama,
    }, issues


def verify_all_gates(
    *,
    ds_dir: Path = DS_DIR,
    proposal_path: Path = PROPOSAL_PATH,
    approval_path: Path = APPROVAL_PATH,
    expected_operation: str = "canary_gpu_8_steps",
    require_owner_approval: bool = True,
) -> tuple[bool, list[str], dict[str, Any]]:
    reasons: list[str] = []
    if not proposal_path.is_file():
        return False, ["missing_proposal_file"], {}
    prop = json.loads(proposal_path.read_text(encoding="utf-8"))
    actual_digest = _canonical_digest(prop)
    if actual_digest != prop.get("proposal_digest"):
        reasons.append("proposal_digest_tampered_or_stale")
    if prop.get("candidate_model_tag") in PROTECTED_TAGS:
        reasons.append(f"protected_model_tag:{prop.get('candidate_model_tag')}")
    if prop.get("code_sha256") != _lf_sha256(Path(__file__)):
        reasons.append("training_code_sha_changed_since_proposal")
    if prop.get("base_model_revision") != PINNED_MODEL_REV or prop.get("tokenizer_revision") != PINNED_TOKENIZER_REV:
        reasons.append("base_or_tokenizer_revision_mismatch")

    man_p = ds_dir / "manifest.json"
    if not man_p.is_file():
        reasons.append("missing_dataset_manifest")
        return False, reasons, {"proposal_digest": actual_digest}
    man = json.loads(man_p.read_text(encoding="utf-8"))
    if man.get("status") != "PASS":
        reasons.append(f"dataset_status_not_PASS:{man.get('status')}")
    if man.get("shared_group_ids_across_splits", -1) != 0:
        reasons.append("shared_group_ids_detected")
    if man.get("frozen_eval_contamination", -1) != 0:
        reasons.append("holdout_contamination_detected")
    if man.get("premature_task_complete_count", -1) != 0:
        reasons.append("premature_task_complete_detected")

    for sp in ("train", "val", "test"):
        fp = ds_dir / f"{sp}.jsonl"
        if not fp.is_file():
            reasons.append(f"missing_split:{sp}")
        elif _lf_sha256(fp) != (prop.get("dataset_sha256") or {}).get(sp):
            reasons.append(f"dataset_hash_mismatch:{sp}")
    for label, hp in HOLDOUT_FILES.items():
        if not hp.is_file():
            reasons.append(f"missing_holdout:{label}")
        elif _lf_sha256(hp) != (prop.get("holdout_sha256") or {}).get(label):
            reasons.append(f"stale_holdout_hash:{label}")

    # Separate owner approval file check (never embedded inside immutable proposal!)
    if require_owner_approval:
        if man.get("owner_review_status") != "APPROVED":
            reasons.append(f"dataset_owner_review_not_approved:{man.get('owner_review_status')}")
        if not approval_path.is_file():
            reasons.append(f"missing_separate_owner_approval:{approval_path.name}")
        else:
            appr = json.loads(approval_path.read_text(encoding="utf-8"))
            if appr.get("proposal_digest") != actual_digest:
                reasons.append("approval_digest_mismatch")
            if appr.get("authorized_operation") != expected_operation:
                reasons.append(f"approval_operation_mismatch:{appr.get('authorized_operation')}")
            if appr.get("approved_by") in {None, "", "agent", "assistant"}:
                reasons.append("invalid_approver_identity")

    return len(reasons) == 0, reasons, {"proposal_digest": actual_digest}


# ---------------------------------------------------------------------------
# REAL QLoRA Training Loop (Strictly gated — NEVER runs unapproved!)
# ---------------------------------------------------------------------------

def run_training_loop_with_guards(
    *,
    model: Any,
    opt: Any,
    sched: Any,
    loader: Any,
    val_loader: Any,
    max_steps: int,
    grad_accum: int,
    grad_clip_max_norm: float,
    watchdog: RuntimeWatchdog,
    device: str,
    telemetry_fn: Any,
    require_gpu_telemetry: bool = True,
    authorized_operation: str = "canary_gpu_8_steps",
    cooldown_trigger_c: float | None = None,
    cooldown_resume_c: float = 70.0,
    cooldown_poll_s: float = 2.0,
    max_cooldown_wait_s: float = 120.0,
    eval_every_steps: int | None = None,
    measure_baseline_val: bool = False,
    checkpoint_dir: Path | None = None,
    checkpoint_every_steps: int = 0,
    save_best_dir: Path | None = None,
    metrics_log_path: Path | None = None,
    tok: Any = None,
) -> dict[str, Any]:
    """Testable production QLoRA optimization loop enforcing ALL R10.2/R11 guards strictly inline."""
    import torch

    if authorized_operation == "canary_gpu_8_steps" and max_steps > 8:
        raise ValueError(f"Canary operation strictly limited to 8 optimizer steps (requested {max_steps}).")
    if authorized_operation == "pilot_gpu_100_steps" and max_steps > 100:
        raise ValueError(f"Pilot operation strictly limited to 100 optimizer steps (requested {max_steps}).")

    t_start = time.perf_counter()
    peak_ram_gb = 0.0
    peak_vram_mb = 0
    peak_temp_c: float | None = None
    last_temp_c: float | None = None
    thermal_cooldown_events = 0
    thermal_cooldown_seconds = 0.0
    opt_steps = 0
    baseline_val_loss: float | None = None
    best_saved_val_loss: float | None = None
    best_step: int | None = None
    checkpoints_saved: list[str] = []
    history: list[dict[str, Any]] = []
    stop_reason = "completed"
    model.train()
    opt.zero_grad(set_to_none=True)
    it = iter(loader)
    eval_interval = eval_every_steps if eval_every_steps is not None else max(2, max_steps // 4)

    def _append_metric(row: dict[str, Any]) -> None:
        if metrics_log_path is None:
            return
        metrics_log_path.parent.mkdir(parents=True, exist_ok=True)
        with metrics_log_path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row) + "\n")

    def _save_adapter_if_supported(target_dir: Path) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(model, "save_pretrained"):
            model.save_pretrained(target_dir)
        if tok is not None and hasattr(tok, "save_pretrained"):
            tok.save_pretrained(target_dir)

    def _save_checkpoint(step_num: int) -> None:
        if checkpoint_dir is None:
            return
        cp_dir = checkpoint_dir / f"step_{step_num:03d}"
        _save_adapter_if_supported(cp_dir / "adapter")
        torch.save({
            "step": step_num,
            "optimizer_state_dict": opt.state_dict(),
            "scheduler_state_dict": sched.state_dict(),
            "best_val_loss": watchdog.best_val_loss,
            "best_step": best_step,
            "history": history,
        }, cp_dir / "trainer_state.pt")
        checkpoints_saved.append(str(cp_dir))

    def _sample_and_check_resources(
        loss_val: float = 0.0,
        gnorm_val: float | None = None,
        allow_cooldown: bool = True,
    ) -> tuple[bool, str]:
        nonlocal peak_ram_gb, peak_vram_mb, peak_temp_c, last_temp_c, thermal_cooldown_events, thermal_cooldown_seconds
        snap = telemetry_fn()
        used_ram = float(snap.get("used_ram_gb") or 0.0)
        used_vram = int(snap.get("used_vram_mb") or 0)
        temp_c = snap.get("gpu_temp_c")
        if temp_c is not None:
            last_temp_c = float(temp_c)
        if used_ram > peak_ram_gb:
            peak_ram_gb = used_ram
        if used_vram > peak_vram_mb:
            peak_vram_mb = used_vram
        if temp_c is not None and (peak_temp_c is None or float(temp_c) > peak_temp_c):
            peak_temp_c = float(temp_c)
        ok, why = watchdog.check_step(
            loss=loss_val,
            grad_norm=gnorm_val,
            free_ram_gb=float(snap.get("free_ram_gb", 0.0)),
            free_vram_mb=snap.get("free_vram_mb"),
            gpu_temp_c=temp_c,
            require_gpu_telemetry=require_gpu_telemetry,
        )
        if not ok:
            return False, why
        # Safe thermal pacing: pause between steps/microbatches when GPU nears hard limit (all guards stay active!)
        if allow_cooldown and cooldown_trigger_c is not None and temp_c is not None and float(temp_c) >= cooldown_trigger_c:
            thermal_cooldown_events += 1
            cd_start = time.monotonic()
            while float(temp_c) > cooldown_resume_c:
                if (time.monotonic() - cd_start) >= max_cooldown_wait_s:
                    thermal_cooldown_seconds += time.monotonic() - cd_start
                    return False, f"thermal_cooldown_timeout:{float(temp_c):.1f}C>{cooldown_resume_c:.1f}C"
                if watchdog.cancel_event.wait(cooldown_poll_s):
                    thermal_cooldown_seconds += time.monotonic() - cd_start
                    return False, "user_cancelled"
                snap = telemetry_fn()
                used_ram = float(snap.get("used_ram_gb") or 0.0)
                used_vram = int(snap.get("used_vram_mb") or 0)
                temp_c = snap.get("gpu_temp_c")
                if temp_c is not None:
                    last_temp_c = float(temp_c)
                if used_ram > peak_ram_gb:
                    peak_ram_gb = used_ram
                if used_vram > peak_vram_mb:
                    peak_vram_mb = used_vram
                if temp_c is not None and (peak_temp_c is None or float(temp_c) > peak_temp_c):
                    peak_temp_c = float(temp_c)
                ok_cd, why_cd = watchdog.check_step(
                    loss=loss_val,
                    grad_norm=gnorm_val,
                    free_ram_gb=float(snap.get("free_ram_gb", 0.0)),
                    free_vram_mb=snap.get("free_vram_mb"),
                    gpu_temp_c=temp_c,
                    require_gpu_telemetry=require_gpu_telemetry,
                )
                if not ok_cd:
                    thermal_cooldown_seconds += time.monotonic() - cd_start
                    return False, why_cd
                if temp_c is None:
                    break
            thermal_cooldown_seconds += time.monotonic() - cd_start
        return True, ""

    def _run_validation() -> tuple[bool, float | None, str]:
        model.eval()
        v_losses: list[float] = []
        with torch.no_grad():
            for vb in val_loader:
                ok_vr, why_vr = _sample_and_check_resources()
                if not ok_vr:
                    model.train()
                    return False, None, why_vr
                if device != "cpu":
                    vb = {k: v.to(device, non_blocking=True) for k, v in vb.items()}
                if use_masked_ce:
                    v_loss, _vn = compute_masked_lm_loss(
                        model, vb["input_ids"], vb["attention_mask"], vb["labels"], use_bf16_autocast=(device != "cpu")
                    )
                    vl = float(v_loss.detach().item())
                    del v_loss
                else:
                    vb_out = model(**vb)
                    vl = float(vb_out.loss.detach().item())
                    del vb_out
                _rec_mem("validation")
                if not math.isfinite(vl):
                    model.train()
                    return False, None, f"non_finite_val_loss:{vl}"
                v_losses.append(vl)
        model.train()
        if device != "cpu" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return True, sum(v_losses) / max(1, len(v_losses)), ""

    if device != "cpu" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    phase_vram_mb: dict[str, int] = {}

    def _rec_mem(tag: str) -> None:
        if device != "cpu" and torch.cuda.is_available():
            cur = int(torch.cuda.memory_allocated() / (1024 * 1024))
            if cur > phase_vram_mb.get(tag, 0):
                phase_vram_mb[tag] = cur

    use_masked_ce = hasattr(model, "lm_head") or (hasattr(model, "base_model") and hasattr(getattr(model.base_model, "model", None), "lm_head"))

    try:
        # 0. Optional baseline validation BEFORE optimization starts!
        if measure_baseline_val and val_loader is not None:
            ok_b, base_vl, why_b = _run_validation()
            if not ok_b or base_vl is None:
                stop_reason = why_b or "baseline_val_failed"
            else:
                baseline_val_loss = round(base_vl, 5)
                watchdog.best_val_loss = base_vl
                watchdog.val_worse_streak = 0
                best_saved_val_loss = base_vl
                best_step = 0
                base_row = {"step": 0, "val_loss": baseline_val_loss, "peak_vram_mb": peak_vram_mb, "peak_ram_gb": round(peak_ram_gb, 2), "gpu_temp_c": last_temp_c}
                history.append(base_row)
                _append_metric(base_row)
                if save_best_dir is not None:
                    _save_adapter_if_supported(save_best_dir)
                    (save_best_dir / "best_meta.json").write_text(json.dumps({"best_step": 0, "best_val_loss": baseline_val_loss}, indent=2), encoding="utf-8", newline="\n")

        while stop_reason == "completed" and opt_steps < max_steps:
            step_t0 = time.perf_counter()
            accum_loss = 0.0
            abort_now = False
            for _ in range(grad_accum):
                # 1. Check cancel/RAM/VRAM/thermal/runtime DURING gradient accumulation!
                ok_r, why_r = _sample_and_check_resources()
                if not ok_r:
                    stop_reason = why_r
                    abort_now = True
                    break
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(loader)
                    batch = next(it)
                if device != "cpu":
                    batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                if use_masked_ce:
                    raw_loss, _nsup = compute_masked_lm_loss(
                        model, batch["input_ids"], batch["attention_mask"], batch["labels"], use_bf16_autocast=(device != "cpu")
                    )
                    _rec_mem("forward_and_loss")
                    raw_loss_val = float(raw_loss.detach().item())
                    out = None
                else:
                    out = model(**batch)
                    _rec_mem("forward_and_loss")
                    raw_loss = out.loss
                    raw_loss_val = float(raw_loss.detach().item())
                # 2. Check loss finiteness strictly BEFORE backward propagation!
                if not math.isfinite(raw_loss_val):
                    stop_reason = f"non_finite_loss_before_backward:{raw_loss_val}"
                    abort_now = True
                    break
                loss = raw_loss / grad_accum
                loss.backward()
                _rec_mem("backward")
                accum_loss += raw_loss_val / grad_accum
                del out, raw_loss, loss

            if abort_now:
                opt.zero_grad(set_to_none=True)
                break

            # 3. Check EVERY trainable parameter gradient for finiteness BEFORE clipping / opt.step()!
            bad_grad = False
            for p in model.parameters():
                if p.requires_grad and p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                    bad_grad = True
                    break
            if bad_grad:
                opt.zero_grad(set_to_none=True)
                stop_reason = "non_finite_grad_before_step"
                break

            trainable = [p for p in model.parameters() if p.requires_grad]
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, grad_clip_max_norm).item())
            if not math.isfinite(gnorm):
                opt.zero_grad(set_to_none=True)
                stop_reason = f"non_finite_grad_norm_before_step:{gnorm}"
                break

            # 4. Final resource/cancel check before optimizer update
            ok_step, why_step = _sample_and_check_resources(loss_val=accum_loss, gnorm_val=gnorm, allow_cooldown=False)
            if not ok_step:
                opt.zero_grad(set_to_none=True)
                stop_reason = why_step
                break

            cur_lr = float(opt.param_groups[0]["lr"]) if getattr(opt, "param_groups", None) else 0.0
            opt.step()
            _rec_mem("opt_step")
            sched.step()
            opt.zero_grad(set_to_none=True)
            opt_steps += 1
            step_s = round(time.perf_counter() - step_t0, 2)
            row: dict[str, Any] = {
                "step": opt_steps,
                "loss": round(accum_loss, 5),
                "grad_norm": round(gnorm, 4),
                "lr": round(cur_lr, 8),
                "step_seconds": step_s,
                "steps_per_min": round(60.0 / max(step_s, 1e-3), 2),
                "peak_vram_mb": peak_vram_mb,
                "peak_ram_gb": round(peak_ram_gb, 2),
                "gpu_temp_c": last_temp_c,
                "thermal_cooldown_events": thermal_cooldown_events,
            }
            history.append(row)

            # 5. Validation loop with inline resource/cancel enforcement + BF16 autocast masked-only CE
            if val_loader is not None and (opt_steps % eval_interval == 0 or opt_steps == max_steps):
                ok_vrun, mean_vl, why_vrun = _run_validation()
                if not ok_vrun or mean_vl is None:
                    stop_reason = why_vrun or "validation_failed"
                    _append_metric(row)
                    break
                row["val_loss"] = round(mean_vl, 5)
                if best_saved_val_loss is None or mean_vl < best_saved_val_loss:
                    best_saved_val_loss = mean_vl
                    best_step = opt_steps
                    if save_best_dir is not None:
                        _save_adapter_if_supported(save_best_dir)
                        (save_best_dir / "best_meta.json").write_text(json.dumps({"best_step": opt_steps, "best_val_loss": round(mean_vl, 5)}, indent=2), encoding="utf-8", newline="\n")
                ok_v, v_why = watchdog.record_val_loss(mean_vl)
                if not ok_v:
                    stop_reason = v_why
                    _append_metric(row)
                    break

            _append_metric(row)
            if checkpoint_every_steps > 0 and (opt_steps % checkpoint_every_steps == 0 or opt_steps == max_steps):
                _save_checkpoint(opt_steps)
    except Exception as exc:
        if "OutOfMemoryError" in type(exc).__name__ or "out of memory" in str(exc).lower():
            stop_reason = "cuda_oom"
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            stop_reason = f"training_exception:{type(exc).__name__}:{str(exc)[:120]}"

    elapsed_s = round(time.perf_counter() - t_start, 2)
    status = "COMPLETED" if stop_reason == "completed" else ("INTERRUPTED" if stop_reason == "user_cancelled" else "FAILED")
    return {
        "status": status,
        "stop_reason": stop_reason,
        "optimizer_steps": opt_steps,
        "elapsed_seconds": elapsed_s,
        "peak_ram_gb": round(peak_ram_gb, 2),
        "peak_vram_mb": peak_vram_mb,
        "phase_vram_mb": phase_vram_mb,
        "peak_gpu_temp_c": peak_temp_c,
        "thermal_cooldown_events": thermal_cooldown_events,
        "thermal_cooldown_seconds": round(thermal_cooldown_seconds, 2),
        "baseline_val_loss": baseline_val_loss,
        "best_val_loss": watchdog.best_val_loss,
        "best_step": best_step,
        "checkpoints_saved": checkpoints_saved,
        "history": history,
    }


def _live_telemetry_snap() -> dict[str, Any]:
    import psutil

    vm = psutil.virtual_memory()
    free_vram = used_vram = None
    temp_c = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        used_vram, free_vram, temp_c = int(float(parts[0])), int(float(parts[1])), float(parts[2])
    except Exception:
        pass
    return {
        "used_ram_gb": (vm.total - vm.available) / (1024 ** 3),
        "free_ram_gb": vm.available / (1024 ** 3),
        "used_vram_mb": used_vram,
        "free_vram_mb": free_vram,
        "gpu_temp_c": temp_c,
    }


def execute_qlora_training(
    *,
    ds_dir: Path,
    proposal: dict[str, Any],
    max_steps: int,
    output_dir: Path,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Full real 4-bit NF4 QLoRA training engine with model-load monitoring & strict canary cap."""
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig, get_cosine_schedule_with_warmup

    auth_op = str(proposal.get("authorized_operation") or "")
    if auth_op == "canary_gpu_8_steps" and max_steps > 8:
        raise ValueError(f"Canary strictly capped at 8 optimizer steps (requested {max_steps}).")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise RuntimeError(f"Refusing to overwrite non-empty run directory: {output_dir}")
    if detect_concurrent_gpu_models():
        raise RuntimeError("Refusing to train while conflicting Ollama GPU model(s) are loaded.")
    output_dir.mkdir(parents=True, exist_ok=True)

    hp = proposal["hyperparameters"]
    rb = proposal["resource_budget"]
    watchdog = RuntimeWatchdog(
        WatchdogLimits(max_gpu_temp_c=float(rb["max_gpu_temp_c"]), max_wall_seconds=float(rb["max_wall_minutes"]) * 60.0),
        cancel_event=cancel_event,
    )

    try:
        load_snap = _live_telemetry_snap()
        ok_pre, why_pre = watchdog.check_resources_only(
            free_ram_gb=load_snap["free_ram_gb"],
            free_vram_mb=load_snap["free_vram_mb"],
            gpu_temp_c=load_snap["gpu_temp_c"],
        )
        if not ok_pre:
            raise RuntimeError(f"Pre-load resource check failed: {why_pre}")

        seed = int(hp["seed"])
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        tok = load_pinned_tokenizer(local_files_only=True)
        max_len = int(hp["max_length"])
        train_raw = [json.loads(ln) for ln in (ds_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        val_raw = [json.loads(ln) for ln in (ds_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        train_ds = [x for x in (tokenize_and_mask_row(tok, r["messages"], max_length=max_len) for r in train_raw) if x["supervised_token_count"] > 0 and not x["truncated"]]
        val_ds = [x for x in (tokenize_and_mask_row(tok, r["messages"], max_length=max_len) for r in val_raw) if x["supervised_token_count"] > 0 and not x["truncated"]]

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            revision=PINNED_MODEL_REV,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            local_files_only=True,
        )
        model.config.use_cache = False
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lora_cfg = LoraConfig(
            r=int(hp["lora_r"]),
            lora_alpha=int(hp["lora_alpha"]),
            lora_dropout=float(hp["lora_dropout"]),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        post_load = _live_telemetry_snap()
        ok_post, why_post = watchdog.check_resources_only(
            free_ram_gb=post_load["free_ram_gb"],
            free_vram_mb=post_load["free_vram_mb"],
            gpu_temp_c=post_load["gpu_temp_c"],
        )
        if not ok_post:
            raise RuntimeError(f"Post-load resource check failed: {why_post}")
    except Exception as exc:
        summary = {"proposal_digest": proposal["proposal_digest"], "status": "FAILED", "stop_reason": f"model_load_failed:{type(exc).__name__}:{str(exc)[:140]}", "optimizer_steps": 0}
        (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
        return summary

    # Include representative LONG sequences first for canary runs so memory profiling tests worst-case lengths!
    is_canary = auth_op == "canary_gpu_8_steps"
    is_pilot = auth_op == "pilot_gpu_100_steps"
    if is_canary:
        train_ordered = sorted(train_ds, key=lambda x: x["raw_token_len"], reverse=True)
    else:
        train_ordered = train_ds
    grad_accum = int(hp["grad_accum"])
    opt, trainable_params_n, total_params_n = build_trainable_optimizer(model, lr=float(hp["lr"]), weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(1, max_steps // 10), num_training_steps=max_steps)
    gen = torch.Generator().manual_seed(int(hp["seed"]))
    loader = DataLoader(
        train_ordered,
        batch_size=int(hp["batch_size"]),
        shuffle=(not is_canary),
        generator=(gen if not is_canary else None),
        collate_fn=lambda b: collate_masked_batch(b, tok.pad_token_id),
    )
    val_lim = hp.get("val_eval_limit", 64 if is_canary else None)
    val_subset = val_ds if val_lim is None else val_ds[: int(val_lim)]
    val_loader = DataLoader(val_subset, batch_size=1, shuffle=False, collate_fn=lambda b: collate_masked_batch(b, tok.pad_token_id))

    summary = run_training_loop_with_guards(
        model=model,
        opt=opt,
        sched=sched,
        loader=loader,
        val_loader=val_loader,
        max_steps=max_steps,
        grad_accum=grad_accum,
        grad_clip_max_norm=float(hp["grad_clip_max_norm"]),
        watchdog=watchdog,
        device="cuda",
        telemetry_fn=_live_telemetry_snap,
        require_gpu_telemetry=True,
        authorized_operation=auth_op,
        cooldown_trigger_c=float(rb["cooldown_trigger_c"]) if rb.get("cooldown_trigger_c") is not None else None,
        cooldown_resume_c=float(rb.get("cooldown_resume_c", 70.0)),
        eval_every_steps=(int(hp["eval_every_steps"]) if hp.get("eval_every_steps") else None),
        measure_baseline_val=bool(hp.get("measure_baseline_val_loss_before_training", is_pilot)),
        checkpoint_dir=(output_dir / "checkpoints" if is_pilot else None),
        checkpoint_every_steps=(int(hp.get("checkpoint_every_steps", 20)) if is_pilot else 0),
        save_best_dir=(output_dir / "best_adapter" if bool(hp.get("save_best_val_checkpoint", is_pilot)) else None),
        metrics_log_path=(output_dir / "metrics.jsonl"),
        tok=tok,
    )
    summary["proposal_digest"] = proposal["proposal_digest"]
    summary["optimizer"] = "PagedAdamW8bit"
    summary["trainable_params"] = trainable_params_n
    summary["total_params"] = total_params_n
    summary["train_examples_kept_untruncated"] = len(train_ds)
    summary["train_examples_skipped_over_max_len"] = len(train_raw) - len(train_ds)
    if summary["status"] == "COMPLETED":
        adapter_dir = output_dir / "adapter"
        model.save_pretrained(adapter_dir)
        tok.save_pretrained(adapter_dir)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="KORUSUKE V4.2 Real Gated QLoRA Trainer")
    ap.add_argument("--inspect-batches", action="store_true", help="CPU-only REAL Qwen tokenizer loss-mask audit")
    ap.add_argument("--write-proposal", action="store_true", help="Write immutable canary proposal JSON (no approval)")
    ap.add_argument("--verify-gates", action="store_true", help="Check all gates + hardware preflight (no training)")
    ap.add_argument("--run-canary", action="store_true", help="Run approved 8-step GPU canary (STRICTLY gated)")
    ap.add_argument("--write-pilot-proposal", action="store_true", help="Write immutable 100-step R11 pilot proposal JSON (no approval)")
    ap.add_argument("--verify-pilot-gates", action="store_true", help="Check all R11 pilot gates + hardware preflight (no training)")
    ap.add_argument("--run-pilot", action="store_true", help="Run approved 100-step V4.4 GPU pilot (STRICTLY gated)")
    ap.add_argument("--max-length", type=int, default=768)
    ap.add_argument("--max-gpu-temp-c", type=float, default=82.0, help="Hard GPU thermal cutoff (<= 85.0C) for --write-proposal")
    ap.add_argument("--cooldown-trigger-c", type=float, default=None, help="Optional thermal pause trigger (C) for --write-proposal")
    ap.add_argument("--cooldown-resume-c", type=float, default=70.0, help="Thermal cooldown resume threshold (C)")
    args = ap.parse_args()

    if args.inspect_batches:
        rep = audit_real_token_masks(DS_DIR, max_length=args.max_length, skip_over_length=True)
        out_p = ROOT / "docs" / "reports" / "v4_4_real_token_mask_audit_768.json"
        out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
        print(json.dumps({k: v for k, v in rep.items() if k not in {"decoded_examples", "skipped_over_length_rows"}}, indent=2))
        print(f"Skipped over {args.max_length} tokens (preserved intact on disk): {rep['skipped_over_length_count']}")
        print(f"Saved decoded mask proof -> {out_p} (passed={rep['real_mask_audit_passed']})")
        return 0 if rep["real_mask_audit_passed"] else 1

    if args.write_proposal:
        prop = build_immutable_canary_proposal(
            ds_dir=DS_DIR,
            max_length=args.max_length,
            max_gpu_temp_c=args.max_gpu_temp_c,
            cooldown_trigger_c=args.cooldown_trigger_c,
            cooldown_resume_c=args.cooldown_resume_c,
        )
        PROPOSAL_PATH.write_text(json.dumps(prop, indent=2), encoding="utf-8", newline="\n")
        print(f"Wrote immutable canary proposal -> {PROPOSAL_PATH}")
        print(f"Digest: {prop['proposal_digest']}")
        return 0

    if args.verify_gates:
        g_auto_ok, g_auto_reasons, g_det = verify_all_gates(require_owner_approval=False)
        g_strict_ok, g_strict_reasons, _ = verify_all_gates(require_owner_approval=True)
        hw_ok, hw_snap, hw_issues = hardware_preflight()
        print(json.dumps({
            "gate_auto_passed": g_auto_ok,
            "gate_auto_reasons": g_auto_reasons,
            "gate_strict_passed": g_strict_ok,
            "gate_strict_reasons": g_strict_reasons,
            "hardware_preflight_passed": hw_ok,
            "hardware": hw_snap,
            "hardware_issues": hw_issues,
            "competing_gpu_apps": list_competing_gpu_apps(),
            "details": g_det,
        }, indent=2))
        return 0

    if args.run_canary:
        g_ok, g_reasons, _ = verify_all_gates(require_owner_approval=True)
        if not g_ok:
            print(f"BLOCKED — Training gates failed: {g_reasons}", file=sys.stderr)
            return 2
        hw_ok, _snap, hw_issues = hardware_preflight()
        if not hw_ok:
            print(f"BLOCKED — Hardware preflight failed: {hw_issues}", file=sys.stderr)
            return 3
        prop = json.loads(PROPOSAL_PATH.read_text(encoding="utf-8"))
        run_dir = ROOT / "data" / "training_v4" / "runs" / f"v4_2_canary_{time.strftime('%Y%m%d_%H%M%S')}"
        res = execute_qlora_training(
            ds_dir=DS_DIR,
            proposal=prop,
            max_steps=int(prop["hyperparameters"]["canary_steps"]),
            output_dir=run_dir,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("status") == "COMPLETED" else 4

    if args.write_pilot_proposal:
        prop = build_immutable_pilot_proposal(ds_dir=DS_DIR, max_length=args.max_length)
        PILOT_PROPOSAL_PATH.write_text(json.dumps(prop, indent=2), encoding="utf-8", newline="\n")
        print(f"Wrote immutable pilot proposal -> {PILOT_PROPOSAL_PATH}")
        print(f"Digest: {prop['proposal_digest']}")
        return 0

    if args.verify_pilot_gates:
        g_auto_ok, g_auto_reasons, g_det = verify_all_gates(
            proposal_path=PILOT_PROPOSAL_PATH,
            approval_path=PILOT_APPROVAL_PATH,
            expected_operation="pilot_gpu_100_steps",
            require_owner_approval=False,
        )
        g_strict_ok, g_strict_reasons, _ = verify_all_gates(
            proposal_path=PILOT_PROPOSAL_PATH,
            approval_path=PILOT_APPROVAL_PATH,
            expected_operation="pilot_gpu_100_steps",
            require_owner_approval=True,
        )
        hw_ok, hw_snap, hw_issues = hardware_preflight()
        print(json.dumps({
            "gate_auto_passed": g_auto_ok,
            "gate_auto_reasons": g_auto_reasons,
            "gate_strict_passed": g_strict_ok,
            "gate_strict_reasons": g_strict_reasons,
            "hardware_preflight_passed": hw_ok,
            "hardware": hw_snap,
            "hardware_issues": hw_issues,
            "competing_gpu_apps": list_competing_gpu_apps(),
            "details": g_det,
        }, indent=2))
        return 0

    if args.run_pilot:
        g_ok, g_reasons, _ = verify_all_gates(
            proposal_path=PILOT_PROPOSAL_PATH,
            approval_path=PILOT_APPROVAL_PATH,
            expected_operation="pilot_gpu_100_steps",
            require_owner_approval=True,
        )
        if not g_ok:
            print(f"BLOCKED — Pilot gates failed: {g_reasons}", file=sys.stderr)
            return 2
        hw_ok, _snap, hw_issues = hardware_preflight()
        if not hw_ok:
            print(f"BLOCKED — Hardware preflight failed: {hw_issues}", file=sys.stderr)
            return 3
        prop = json.loads(PILOT_PROPOSAL_PATH.read_text(encoding="utf-8"))
        run_dir = ROOT / "data" / "training_v4" / "runs" / f"v4_4_pilot_{time.strftime('%Y%m%d_%H%M%S')}"
        res = execute_qlora_training(
            ds_dir=DS_DIR,
            proposal=prop,
            max_steps=int(prop["hyperparameters"]["pilot_steps"]),
            output_dir=run_dir,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("status") == "COMPLETED" else 4

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
