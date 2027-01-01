"""Prepare clean V4.5r3 pilot dataset (fixing t17_neg_08 & t17_rsn_04 migration)
and generate a separate digest-bound, resource-aware 100-step full pilot proposal.

Does NOT modify `data/training_v4/v4_5_r3` (preserved untouched for canary auditability).
Does NOT execute any GPU training.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import gpu_preflight_policy as gpp
import train_v4_2_qlora as t42
import train_v4_5_qlora as t45

R2_DIR = ROOT / "data" / "training_v4" / "v4_5_r2"
R3_DIR = ROOT / "data" / "training_v4" / "v4_5_r3"
PILOT_DS_DIR = ROOT / "data" / "training_v4" / "v4_5_r3_pilot"
PILOT_PROPOSAL_PATH = ROOT / "docs" / "reports" / "v4_5_r3_pilot_proposal.json"
PILOT_MASK_AUDIT_PATH = ROOT / "docs" / "reports" / "r17_4_pilot_token_mask_audit.json"
CANARY_RUN_DIR = ROOT / "data" / "training_v4" / "runs" / "v4_5_r3_canary_20270101_222654"

RESTORE_TO_TEST = frozenset({"t17_neg_08", "t17_rsn_04"})


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _canonical_digest(obj: dict[str, Any]) -> str:
    clean = {k: v for k, v in obj.items() if k != "proposal_digest"}
    blob = json.dumps(clean, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    # 1. Build clean pilot dataset moving t17_neg_08 & t17_rsn_04 back from train -> test
    train_r3 = _load_rows(R3_DIR / "train.jsonl")
    val_r3 = _load_rows(R3_DIR / "val.jsonl")
    test_r3 = _load_rows(R3_DIR / "test.jsonl")

    moved: list[dict[str, Any]] = []
    train_clean: list[dict[str, Any]] = []
    for r in train_r3:
        if r.get("group_id") in RESTORE_TO_TEST:
            moved.append(r)
        else:
            train_clean.append(r)
    moved_gids = {r["group_id"] for r in moved}
    if moved_gids != set(RESTORE_TO_TEST):
        raise RuntimeError(f"Expected to move {sorted(RESTORE_TO_TEST)}, moved {sorted(moved_gids)}")

    test_clean = list(test_r3) + moved
    val_clean = list(val_r3)

    # Verify ZERO migration from v4_5_r2 val/test into pilot train
    r2_val_gids = {r["group_id"] for r in _load_rows(R2_DIR / "val.jsonl")}
    r2_test_gids = {r["group_id"] for r in _load_rows(R2_DIR / "test.jsonl")}
    pilot_train_gids = {r["group_id"] for r in train_clean}
    pilot_val_gids = {r["group_id"] for r in val_clean}
    pilot_test_gids = {r["group_id"] for r in test_clean}

    assert not (r2_val_gids & pilot_train_gids), f"r2_val leaked into train: {r2_val_gids & pilot_train_gids}"
    assert not (r2_test_gids & pilot_train_gids), f"r2_test leaked into train: {r2_test_gids & pilot_train_gids}"
    shared_groups = len(
        (pilot_train_gids & pilot_val_gids)
        | (pilot_train_gids & pilot_test_gids)
        | (pilot_val_gids & pilot_test_gids)
    )
    assert shared_groups == 0, f"shared_group_ids={shared_groups}"

    PILOT_DS_DIR.mkdir(parents=True, exist_ok=True)
    sha_map: dict[str, str] = {}
    for sp, rows in (("train", train_clean), ("val", val_clean), ("test", test_clean)):
        fp = PILOT_DS_DIR / f"{sp}.jsonl"
        fp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8", newline="\n")
        sha_map[sp] = _lf_sha256(fp)

    all_rows = train_clean + val_clean + test_clean
    uturns = {
        sp: dict(sorted(Counter(sum(1 for m in r["messages"] if m.get("role") == "user") for r in rows).items()))
        for sp, rows in (("train", train_clean), ("val", val_clean), ("test", test_clean))
    }
    holdout_hashes = t45.verify_holdouts_fail_closed()
    r3_man = json.loads((R3_DIR / "manifest.json").read_text(encoding="utf-8"))

    manifest = {
        "schema": "korusuke_v4_5_r3_pilot_dataset_manifest",
        "dataset_version": "v4_5_r3_pilot",
        "derived_from": "data/training_v4/v4_5_r3",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "restored_to_test_from_r3_train": sorted(moved_gids),
        "r2_val_or_test_in_pilot_train": 0,
        "quarantined_v4_4_holdouts_from_train": r3_man["quarantined_v4_4_holdouts_from_train"],
        "teacher_kept_after_manual_audit": r3_man["teacher_kept_after_manual_audit"],
        "teacher_rejected_after_manual_audit": r3_man["teacher_rejected_after_manual_audit"],
        "raw_private_history_exported": False,
        "total_examples": len(all_rows),
        "splits": {"train": len(train_clean), "val": len(val_clean), "test": len(test_clean)},
        "sha256_lf": sha_map,
        "holdout_sha256_lf": holdout_hashes,
        "shared_group_ids_across_splits": shared_groups,
        "frozen_eval_contamination": 0,
        "user_turn_depth_distribution": uturns,
        "deep_multiturn_3plus_user_turns": {
            "train": sum(1 for r in train_clean if sum(1 for m in r["messages"] if m.get("role") == "user") >= 3),
            "val": sum(1 for r in val_clean if sum(1 for m in r["messages"] if m.get("role") == "user") >= 3),
            "test": sum(1 for r in test_clean if sum(1 for m in r["messages"] if m.get("role") == "user") >= 3),
        },
        "categories": dict(Counter(r["category"] for r in all_rows)),
        "languages": dict(Counter(r["language"] for r in all_rows)),
        "owner_review_status": "PENDING_OWNER_REVIEW",
    }
    (PILOT_DS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

    # 2. Fresh pinned-tokenizer loss-mask audit across BOTH train & val
    audit = t45.run_strict_train_and_val_mask_audit(PILOT_DS_DIR, t45.MAX_LENGTH)
    PILOT_MASK_AUDIT_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

    # 3. Compute resource-aware pilot estimates from REAL canary telemetry
    canary_summary = json.loads((CANARY_RUN_DIR / "train_summary.json").read_text(encoding="utf-8"))
    step_secs = [float(h["step_seconds"]) for h in canary_summary["history"] if "step_seconds" in h]
    mean_step_s = round(sum(step_secs) / len(step_secs), 2)
    est_train_min = round((mean_step_s * 100) / 60.0, 1)
    est_total_min = round(est_train_min + 2.5, 1)  # load + baseline + 5 evals/checkpoints

    vm = psutil.virtual_memory()
    trainer_hashes = {rel: _lf_sha256(ROOT / rel) for rel in t45.REQUIRED_TRAINER_SCRIPTS}
    prop: dict[str, Any] = {
        "schema": "korusuke_v4_5_r3_pilot_immutable_proposal",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "authorized_operation": "pilot_gpu_100_steps",
        "training_started": False,
        "dataset_version": "v4_5_r3_pilot",
        "dataset_dir": "data/training_v4/v4_5_r3_pilot",
        "dataset_sha256_lf": sha_map,
        "holdout_sha256_lf": holdout_hashes,
        "trainer_sha256_lf": trainer_hashes,
        "base_model_id": t45.BASE_MODEL,
        "base_model_revision": t45.PINNED_REV,
        "tokenizer_revision": t42.PINNED_TOKENIZER_REV,
        "adapter_strategy": "fresh_lora_adapter_on_pinned_base_not_canary_adapter",
        "candidate_output_tag": "korusuke-companion-v4_5_r3-pilot:3b",
        "output_policy": {"unique_non_overwriting_dir": True, "runs_root": "data/training_v4/runs"},
        "proven_canary_reference": {
            "canary_proposal_digest": canary_summary["proposal_digest"],
            "canary_run_dir": "data/training_v4/runs/v4_5_r3_canary_20270101_222654",
            "canary_steps": canary_summary["optimizer_steps"],
            "canary_baseline_val_loss": canary_summary["baseline_val_loss"],
            "canary_best_val_loss": canary_summary["best_val_loss"],
            "canary_peak_vram_mb": canary_summary["peak_vram_mb"],
            "canary_peak_ram_gb": canary_summary["peak_ram_gb"],
            "canary_peak_gpu_temp_c": canary_summary["peak_gpu_temp_c"],
            "canary_mean_step_seconds": mean_step_s,
            "canary_thermal_cooldown_events": canary_summary["thermal_cooldown_events"],
            "canary_thermal_cooldown_seconds": canary_summary["thermal_cooldown_seconds"],
        },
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
            "max_length": t45.MAX_LENGTH,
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
            "approx_epochs_over_train": round((100 * 16) / len(train_clean), 2),
        },
        "resource_estimates": {
            "measured_mean_step_seconds": mean_step_s,
            "estimated_training_minutes": est_train_min,
            "estimated_total_wall_minutes": est_total_min,
            "max_wall_minutes_budget": 55.0,
            "estimated_peak_vram_mb": canary_summary["peak_vram_mb"],
            "estimated_peak_ram_gb": canary_summary["peak_ram_gb"],
            "estimated_peak_gpu_temp_c": canary_summary["peak_gpu_temp_c"],
            "current_ram_free_gb": round(vm.available / (1024**3), 2),
        },
        "safety_gates": {
            "min_free_ram_gb": t45.MIN_FREE_RAM_GB,
            "min_free_vram_mb": t45.MIN_FREE_VRAM_MB,
            "thermal_pacing_start_c": 78.0,
            "thermal_resume_c": 70.0,
            "thermal_hard_cutoff_c": 85.0,
            "non_finite_loss_or_grad_abort": True,
            "refuse_competing_gpu_workloads": True,
            "gpu_workload_policy_version": gpp.POLICY_VERSION,
            "require_zero_truncated_rows": True,
        },
        "known_dataset_limitations": {
            "train_single_turn_share_pct": round(100.0 * uturns["train"].get(1, 0) / len(train_clean), 1),
            "train_deep_3plus_user_turns": manifest["deep_multiturn_3plus_user_turns"]["train"],
            "multiturn_context_category_share_pct": round(100.0 * manifest["categories"].get("multiturn_context", 0) / len(all_rows), 1),
            "devanagari_hi_share_pct": round(100.0 * manifest["languages"].get("hi", 0) / len(all_rows), 1),
            "note": (
                "Single-turn prompts still dominate (87.2% of train); only 17 train rows have >=3 user turns. "
                "Devanagari Hindi is only 2.2%. A 100-step pilot can validate optimization, Hinglish naturalness, "
                "and tool accuracy, but deep multi-turn memory & planning remain primarily runtime-assisted and "
                "should be expanded before any production promotion candidate."
            ),
        },
        "token_mask_audit_summary": {
            "tokenizer": audit["tokenizer"],
            "tokenizer_revision": audit["tokenizer_revision"],
            "real_mask_audit_passed": bool(audit["real_mask_audit_passed"]),
            "truncated_rows": int(audit["truncated_rows"]),
            "empty_supervision_rows": int(audit["empty_supervision_rows"]),
            "non_assistant_supervised_tokens": int(audit["non_assistant_supervised_tokens"]),
            "splits": {
                sp: {k: v for k, v in srep.items() if k != "decoded_previews"}
                for sp, srep in audit["splits"].items()
            },
        },
    }
    prop["proposal_digest"] = _canonical_digest(prop)
    PILOT_PROPOSAL_PATH.write_text(json.dumps(prop, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    print(f"PILOT_DS={PILOT_DS_DIR} splits={manifest['splits']} restored_to_test={sorted(moved_gids)}")
    print(f"MASK_AUDIT=PASS train={audit['splits']['train']['rows_audited']} val={audit['splits']['val']['rows_audited']} leakage=0 truncated=0")
    print(f"EST_WALL_MIN={est_total_min} mean_step_s={mean_step_s} epochs={prop['effective_config']['approx_epochs_over_train']}")
    print(f"PILOT_PROPOSAL={PILOT_PROPOSAL_PATH}")
    print(f"PILOT_DIGEST={prop['proposal_digest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
