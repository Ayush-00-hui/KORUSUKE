"""Phase R17.3 — Real tokenizer & assistant-only loss-mask audit + immutable V4.5 8-step GPU canary proposal.

Reuses proven functions from `scripts/train_v4_2_qlora.py`.
Does NOT launch GPU training or create any approval file.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_v4_2_qlora as t42

V4_5_DIR = ROOT / "data" / "training_v4" / "v4_5"
V6_PATH = ROOT / "datasets" / "eval_v6_frozen.jsonl"
MASK_AUDIT_OUT = ROOT / "docs" / "reports" / "r17_3_v4_5_token_mask_audit.json"
CANARY_PROPOSAL_OUT = ROOT / "docs" / "reports" / "v4_5_canary_proposal.json"


def _lf_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _canonical_digest(obj: dict[str, Any]) -> str:
    clean = {k: v for k, v in obj.items() if k != "proposal_digest"}
    blob = json.dumps(clean, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def main() -> int:
    # 1. Real Qwen2.5 tokenizer & assistant-only loss-mask audit across ALL V4.5 splits
    audit = t42.audit_real_token_masks(ds_dir=V4_5_DIR, max_length=768, skip_over_length=True)
    MASK_AUDIT_OUT.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"Mask audit: status={audit.get('status')} leakage={audit.get('non_assistant_supervised_tokens', 0)} over_768={audit.get('skipped_over_length_count', audit.get('over_length_count', 0))}")

    # 2. Collect fresh hardware telemetry (read-only)
    vm = psutil.virtual_memory()
    gpu_info: dict[str, Any] = {}
    try:
        from korusuke.hardware import detect_gpu

        g = detect_gpu()
        gpu_info = {
            "available": g.available,
            "name": g.name,
            "vram_total_mb": g.vram_total_mb,
            "vram_free_mb": g.vram_free_mb,
        }
    except Exception as exc:
        gpu_info = {"error": str(exc)}

    # 3. Compute exact SHA-256 hashes of V4.5 splits, ALL 5 frozen holdouts (V2–V6), and trainer code
    ds_hashes = {sp: _lf_sha256(V4_5_DIR / f"{sp}.jsonl") for sp in ("train", "val", "test")}
    holdout_hashes = {
        hp.stem: _lf_sha256(hp)
        for hp in [
            ROOT / "datasets" / "eval_v2_frozen.jsonl",
            ROOT / "datasets" / "eval_v3_independent.jsonl",
            ROOT / "datasets" / "eval_v4_realistic.jsonl",
            ROOT / "datasets" / "eval_v5_acceptance.jsonl",
            V6_PATH,
        ]
        if hp.is_file()
    }
    trainer_sha = _lf_sha256(ROOT / "scripts" / "train_v4_2_qlora.py")

    # 4. Build immutable 8-step GPU canary proposal (NO approval file created, NO training launched!)
    proposal: dict[str, Any] = {
        "schema": "korusuke_v4_5_immutable_canary_proposal",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "authorized_operation": "canary_gpu_8_steps",
        "training_started": False,
        "dataset_version": "v4_5",
        "dataset_dir": "data/training_v4/v4_5",
        "dataset_sha256_lf": ds_hashes,
        "holdout_sha256_lf": holdout_hashes,
        "trainer_script": "scripts/train_v4_2_qlora.py",
        "trainer_sha256_lf": trainer_sha,
        "base_model_id": "Qwen/Qwen2.5-3B-Instruct",
        "adapter_strategy": "fresh_lora_adapter_on_pinned_base",
        "candidate_output_tag": "korusuke-companion-v4_5-canary:3b",
        "effective_config": {
            "quantization": "NF4_double_quant",
            "compute_dtype": "bfloat16_autocast",
            "masked_only_fp32_ce": True,
            "optimizer": "PagedAdamW8bit",
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "learning_rate": 3e-5,
            "max_length": 768,
            "batch_size": 1,
            "gradient_accumulation_steps": 16,
            "max_optimizer_steps": 8,
            "eval_every_steps": 4,
            "seed": 1703,
            "gradient_checkpointing": True,
        },
        "safety_gates": {
            "min_free_vram_mib": 6800,
            "min_free_ram_gb": 3.5,
            "thermal_pacing_start_c": 78.0,
            "thermal_resume_c": 70.0,
            "thermal_hard_cutoff_c": 85.0,
            "non_finite_loss_or_grad_abort": True,
            "refuse_competing_gpu_workloads": True,
        },
        "measured_preflight_snapshot": {
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "ram_free_gb": round(vm.available / (1024**3), 2),
            "ram_used_pct": vm.percent,
            "gpu": gpu_info,
        },
        "promotion_gates_defined_before_training": {
            "human_natural_hinglish_improved_over_v3_1": True,
            "semantic_correctness_improved": True,
            "repetition_count_le_1_on_30_turn": True,
            "zero_critical_tool_safety_regressions": True,
            "zero_increase_in_unauthorized_actions": True,
            "zero_increase_in_false_success_claims": True,
            "general_reasoning_preserved": True,
            "frozen_v2_to_v6_no_critical_regression": True,
            "validation_loss_alone_never_authorizes_promotion": True,
        },
        "token_mask_audit_summary": {
            "status": audit.get("status"),
            "checked_rows": audit.get("checked_rows"),
            "non_assistant_supervised_tokens": audit.get("non_assistant_supervised_tokens", 0),
            "over_length_rows": audit.get("skipped_over_length_count", audit.get("over_length_count", 0)),
        },
    }
    proposal["proposal_digest"] = _canonical_digest(proposal)
    CANARY_PROPOSAL_OUT.write_text(json.dumps(proposal, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"PROPOSAL_DIGEST={proposal['proposal_digest']}")
    print(f"Saved {MASK_AUDIT_OUT} and {CANARY_PROPOSAL_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
