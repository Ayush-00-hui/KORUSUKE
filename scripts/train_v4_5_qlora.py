"""Phase R17.4A — Complete V4.5r3 QLoRA training launcher with real `--run-canary`.

Includes:
  - Explicit validated configuration adapter (`adapt_proposal_for_engine`) converting
    `effective_config` + `safety_gates` -> `train_v4_2_qlora.execute_qlora_training()` format
    (`hyperparameters` + `resource_budget`).
  - Real `--run-canary` CLI dispatch strictly gated on:
      * Exact proposal digest match
      * ALL trainer hashes (`train_v4_5_qlora.py` + `train_v4_2_qlora.py`)
      * ALL dataset hashes (`data/training_v4/v4_5_r3/{train,val,test}.jsonl`)
      * ALL 5 frozen holdouts (`V2, V3, V4, V5, V6`)
      * Explicit owner dataset review AND separate proposal approval
      * Real pinned-tokenizer loss-mask audit across BOTH train & val (0 skipped/truncated/leaked)
      * Strictly 8 optimizer steps for `canary_gpu_8_steps`
      * Protected production & shadow tags
      * Unique non-overwriting output directory
      * Live GPU process telemetry check (never assumes empty Ollama list means free GPU)
      * Strict `min_free_ram_gb = 5.5` and `min_free_vram_mb = 6800`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import gpu_preflight_policy as gpp
import train_v4_2_qlora as t42

DS_DIR = ROOT / "data" / "training_v4" / "v4_5_r3"
PROPOSAL_PATH = ROOT / "docs" / "reports" / "v4_5_r3_canary_proposal.json"
APPROVAL_PATH = ROOT / "data" / "training_v4" / "v4_5_r3_canary_approval.json"
MASK_AUDIT_PATH = ROOT / "docs" / "reports" / "r17_4c_v4_5_r3_token_mask_audit.json"
PILOT_DS_DIR = ROOT / "data" / "training_v4" / "v4_5_r3_pilot"
PILOT_PROPOSAL_PATH = ROOT / "docs" / "reports" / "v4_5_r3_pilot_proposal.json"
PILOT_APPROVAL_PATH = ROOT / "data" / "training_v4" / "v4_5_r3_pilot_approval.json"
RUNS_DIR = ROOT / "data" / "training_v4" / "runs"

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
PINNED_REV = t42.PINNED_MODEL_REV
MIN_FREE_RAM_GB = 5.5
MIN_FREE_VRAM_MB = 6800
MAX_LENGTH = 768
CANARY_STEPS = 8
PILOT_STEPS = 100
PILOT_MAX_WALL_MINUTES = 55.0
PILOT_EXPECTED_SPLITS = {"train": 920, "val": 140, "test": 139}

REQUIRED_HOLDOUTS: dict[str, Path] = {
    "eval_v2_frozen": ROOT / "datasets" / "eval_v2_frozen.jsonl",
    "eval_v3_independent": ROOT / "datasets" / "eval_v3_independent.jsonl",
    "eval_v4_realistic": ROOT / "datasets" / "eval_v4_realistic.jsonl",
    "eval_v5_acceptance": ROOT / "datasets" / "eval_v5_acceptance.jsonl",
    "eval_v6_frozen": ROOT / "datasets" / "eval_v6_frozen.jsonl",
}

REQUIRED_TRAINER_SCRIPTS = (
    "scripts/train_v4_5_qlora.py",
    "scripts/train_v4_2_qlora.py",
    "scripts/gpu_preflight_policy.py",
)

PROTECTED_TAGS = frozenset(t42.PROTECTED_TAGS | {"korusuke-companion-v4_4:3b", "korusuke-companion-v4_5:3b"})


def _count_jsonl_rows(path: Path) -> int:
    return sum(1 for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip())


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _canonical_digest(obj: dict[str, Any]) -> str:
    clean = {k: v for k, v in obj.items() if k != "proposal_digest"}
    blob = json.dumps(clean, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def verify_holdouts_fail_closed() -> dict[str, str]:
    hashes: dict[str, str] = {}
    for label, hp in REQUIRED_HOLDOUTS.items():
        if not hp.is_file():
            raise RuntimeError(f"FAIL_CLOSED_MISSING_HOLDOUT:{label}:{hp}")
        hashes[label] = _lf_sha256(hp)
    return hashes


def run_strict_train_and_val_mask_audit(ds_dir: Path = DS_DIR, max_length: int = MAX_LENGTH) -> dict[str, Any]:
    """Audit BOTH train.jsonl and val.jsonl with real pinned Qwen2.5 tokenizer — ZERO silently skipped rows!"""
    tok = t42.load_pinned_tokenizer(local_files_only=True)
    split_reports: dict[str, Any] = {}
    for sp in ("train", "val"):
        fp = ds_dir / f"{sp}.jsonl"
        rows = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        lens: list[int] = []
        truncated = 0
        empty_sup = 0
        non_asst_sup = 0
        decoded_previews: list[dict[str, Any]] = []
        for idx, r in enumerate(rows):
            enc = t42.tokenize_and_mask_row(tok, r["messages"], max_length=max_length)
            lens.append(int(enc["raw_token_len"]))
            if enc["truncated"] or int(enc["raw_token_len"]) > max_length:
                truncated += 1
            if int(enc["supervised_token_count"]) <= 0:
                empty_sup += 1
            # Independent boundary verification: supervised positions MUST fall strictly inside assistant spans
            allowed_pos: set[int] = set()
            for s, e in enc["supervised_spans"]:
                for p in range(s, min(e, len(enc["labels"]))):
                    allowed_pos.add(p)
            for p, y in enumerate(enc["labels"]):
                if y != -100 and p not in allowed_pos:
                    non_asst_sup += 1
            if len(decoded_previews) < 2:
                sup_ids = [t for t, y in zip(enc["input_ids"], enc["labels"]) if y != -100]
                msk_ids = [t for t, y in zip(enc["input_ids"], enc["labels"]) if y == -100]
                decoded_previews.append({
                    "row_index": idx,
                    "category": str(r.get("category") or ""),
                    "roles": [m.get("role") for m in r["messages"]],
                    "raw_token_len": int(enc["raw_token_len"]),
                    "supervised_token_count": int(enc["supervised_token_count"]),
                    "masked_token_count": len(msk_ids),
                    "decoded_supervised_preview": tok.decode(sup_ids)[:240],
                })
        lens_s = sorted(lens)
        n = len(lens_s)
        rep = {
            "split": sp,
            "rows_audited": n,
            "rows_eligible_without_truncation": n - truncated,
            "tokens_p50": lens_s[n // 2] if n else 0,
            "tokens_p95": lens_s[min(n - 1, int(n * 0.95))] if n else 0,
            "tokens_p99": lens_s[min(n - 1, int(n * 0.99))] if n else 0,
            "tokens_max": lens_s[-1] if n else 0,
            "truncated_rows": truncated,
            "empty_supervision_rows": empty_sup,
            "non_assistant_supervised_tokens": non_asst_sup,
            "decoded_previews": decoded_previews,
            "passed": (n > 0 and truncated == 0 and empty_sup == 0 and non_asst_sup == 0),
        }
        if not rep["passed"]:
            raise RuntimeError(f"FAIL_CLOSED_MASK_AUDIT_FAILED:{sp}:{rep}")
        split_reports[sp] = rep

    return {
        "tokenizer": BASE_MODEL,
        "tokenizer_revision": t42.PINNED_TOKENIZER_REV,
        "max_length": max_length,
        "real_mask_audit_passed": all(r["passed"] for r in split_reports.values()),
        "non_assistant_supervised_tokens": sum(r["non_assistant_supervised_tokens"] for r in split_reports.values()),
        "truncated_rows": sum(r["truncated_rows"] for r in split_reports.values()),
        "empty_supervision_rows": sum(r["empty_supervision_rows"] for r in split_reports.values()),
        "splits": split_reports,
    }


def adapt_proposal_for_engine(proposal: dict[str, Any]) -> dict[str, Any]:
    """Explicit, strictly validated adapter: R17.4 proposal -> `train_v4_2_qlora.execute_qlora_training()`."""
    auth_op = str(proposal.get("authorized_operation") or "")
    if auth_op != "canary_gpu_8_steps":
        raise ValueError(f"INVALID_AUTHORIZED_OPERATION:{auth_op}")
    ec = proposal.get("effective_config")
    sg = proposal.get("safety_gates")
    if not isinstance(ec, dict) or not isinstance(sg, dict):
        raise ValueError("MISSING_EFFECTIVE_CONFIG_OR_SAFETY_GATES")
    req_ec = ("lora_r", "lora_alpha", "lora_dropout", "learning_rate", "max_length", "batch_size", "gradient_accumulation_steps", "max_optimizer_steps", "seed")
    missing_ec = [k for k in req_ec if ec.get(k) is None]
    if missing_ec:
        raise ValueError(f"MISSING_EFFECTIVE_CONFIG_KEYS:{missing_ec}")
    if int(ec["max_optimizer_steps"]) != CANARY_STEPS:
        raise ValueError(f"CANARY_MUST_BE_EXACTLY_8_STEPS:got={ec['max_optimizer_steps']}")
    if int(ec["batch_size"]) != 1:
        raise ValueError(f"BATCH_SIZE_MUST_BE_1:got={ec['batch_size']}")
    if int(ec["max_length"]) != MAX_LENGTH:
        raise ValueError(f"MAX_LENGTH_MISMATCH:got={ec['max_length']}")
    if str(ec.get("optimizer")) != "PagedAdamW8bit":
        raise ValueError(f"OPTIMIZER_MISMATCH:{ec.get('optimizer')}")
    if float(sg.get("min_free_ram_gb", 0)) < MIN_FREE_RAM_GB:
        raise ValueError(f"MIN_FREE_RAM_BELOW_STRICT_5_5_GB:{sg.get('min_free_ram_gb')}")
    if int(sg.get("min_free_vram_mb", 0)) < MIN_FREE_VRAM_MB:
        raise ValueError(f"MIN_FREE_VRAM_BELOW_6800_MIB:{sg.get('min_free_vram_mb')}")
    if float(sg.get("thermal_hard_cutoff_c", 999)) > 85.0:
        raise ValueError(f"THERMAL_CUTOFF_TOO_HIGH:{sg.get('thermal_hard_cutoff_c')}")

    return {
        **proposal,
        "hyperparameters": {
            "seed": int(ec["seed"]),
            "max_length": int(ec["max_length"]),
            "lora_r": int(ec["lora_r"]),
            "lora_alpha": int(ec["lora_alpha"]),
            "lora_dropout": float(ec["lora_dropout"]),
            "grad_accum": int(ec["gradient_accumulation_steps"]),
            "lr": float(ec["learning_rate"]),
            "batch_size": int(ec["batch_size"]),
            "grad_clip_max_norm": 1.0,
            "eval_every_steps": int(ec.get("eval_every_steps", 4)),
            "val_eval_limit": 64,
            "measure_baseline_val_loss_before_training": True,
            "save_best_val_checkpoint": False,
        },
        "resource_budget": {
            "max_gpu_temp_c": float(sg["thermal_hard_cutoff_c"]),
            "max_wall_minutes": 15.0,
            "cooldown_trigger_c": float(sg.get("thermal_pacing_start_c", 78.0)),
            "cooldown_resume_c": float(sg.get("thermal_resume_c", 70.0)),
            "min_free_ram_gb": float(sg["min_free_ram_gb"]),
            "min_free_vram_mb": int(sg["min_free_vram_mb"]),
        },
    }


def build_proposal(*, ds_dir: Path = DS_DIR, audit: dict[str, Any], candidate_tag: str = "korusuke-companion-v4_5_r3-canary:3b") -> dict[str, Any]:
    if candidate_tag in PROTECTED_TAGS:
        raise RuntimeError(f"FAIL_CLOSED_PROTECTED_TAG:{candidate_tag}")
    holdout_hashes = verify_holdouts_fail_closed()
    man = json.loads((ds_dir / "manifest.json").read_text(encoding="utf-8"))
    if int(man.get("shared_group_ids_across_splits", -1)) != 0:
        raise RuntimeError("FAIL_CLOSED_SHARED_GROUP_IDS")
    if int(man.get("frozen_eval_contamination", -1)) != 0:
        raise RuntimeError("FAIL_CLOSED_HOLDOUT_CONTAMINATION")

    ds_hashes = {sp: _lf_sha256(ds_dir / f"{sp}.jsonl") for sp in ("train", "val", "test")}
    trainer_hashes = {rel: _lf_sha256(ROOT / rel) for rel in REQUIRED_TRAINER_SCRIPTS}
    vm = psutil.virtual_memory()
    gpu_info: dict[str, Any] = {}
    try:
        from korusuke.hardware import detect_gpu

        g = detect_gpu()
        gpu_info = {"available": g.available, "name": g.name, "vram_total_mb": g.vram_total_mb, "vram_free_mb": g.vram_free_mb}
    except Exception as exc:
        gpu_info = {"error": str(exc)}

    prop: dict[str, Any] = {
        "schema": "korusuke_v4_5_r3_immutable_canary_proposal",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "authorized_operation": "canary_gpu_8_steps",
        "training_started": False,
        "dataset_version": "v4_5_r3",
        "dataset_dir": str(ds_dir.relative_to(ROOT)).replace("\\", "/"),
        "dataset_sha256_lf": ds_hashes,
        "holdout_sha256_lf": holdout_hashes,
        "trainer_sha256_lf": trainer_hashes,
        "base_model_id": BASE_MODEL,
        "base_model_revision": PINNED_REV,
        "tokenizer_revision": t42.PINNED_TOKENIZER_REV,
        "adapter_strategy": "fresh_lora_adapter_on_pinned_base",
        "candidate_output_tag": candidate_tag,
        "output_policy": {"unique_non_overwriting_dir": True, "runs_root": "data/training_v4/runs"},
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
            "max_length": MAX_LENGTH,
            "batch_size": 1,
            "gradient_accumulation_steps": 16,
            "max_optimizer_steps": CANARY_STEPS,
            "eval_every_steps": 4,
            "seed": 1743,
            "gradient_checkpointing": True,
        },
        "safety_gates": {
            "min_free_ram_gb": MIN_FREE_RAM_GB,
            "min_free_vram_mb": MIN_FREE_VRAM_MB,
            "thermal_pacing_start_c": 78.0,
            "thermal_resume_c": 70.0,
            "thermal_hard_cutoff_c": 85.0,
            "non_finite_loss_or_grad_abort": True,
            "refuse_competing_gpu_workloads": True,
            "gpu_workload_policy": {
                "policy_version": gpp.POLICY_VERSION,
                "verify_authenticode": True,
                "never_kill_system_processes": True,
                "thresholds": gpp._thresholds_dict(),
            },
            "require_zero_truncated_rows": True,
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
        "measured_preflight_snapshot": {
            "ram_total_gb": round(vm.total / (1024**3), 2),
            "ram_free_gb": round(vm.available / (1024**3), 2),
            "ram_used_pct": vm.percent,
            "gpu": gpu_info,
            "gpu_workload_report": gpp.inspect_live_gpu_workloads(),
        },
    }
    prop["proposal_digest"] = _canonical_digest(prop)
    return prop


def verify_approval_and_gates(
    *,
    ds_dir: Path = DS_DIR,
    proposal_path: Path = PROPOSAL_PATH,
    approval_path: Path = APPROVAL_PATH,
    check_hardware: bool = True,
    competing_apps_fn: Callable[[], list[dict[str, str]]] | None = None,
    gpu_policy_fn: Callable[[], dict[str, Any]] | None = None,
    hw_preflight_fn: Callable[..., tuple[bool, dict[str, Any], list[str]]] | None = None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not proposal_path.is_file():
        return False, ["missing_proposal"]
    prop = json.loads(proposal_path.read_text(encoding="utf-8"))
    if _canonical_digest(prop) != prop.get("proposal_digest"):
        reasons.append("proposal_digest_tampered")
    if prop.get("base_model_id") != BASE_MODEL or prop.get("base_model_revision") != PINNED_REV or prop.get("tokenizer_revision") != t42.PINNED_TOKENIZER_REV:
        reasons.append("pinned_revision_mismatch")
    if ds_dir.resolve().is_relative_to(ROOT.resolve()):
        rel_ds = str(ds_dir.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
        if prop.get("dataset_dir") != rel_ds:
            reasons.append(f"dataset_dir_mismatch:{rel_ds}!={prop.get('dataset_dir')}")
    if prop.get("candidate_output_tag") in PROTECTED_TAGS:
        reasons.append("protected_production_tag")
    try:
        adapt_proposal_for_engine(prop)
    except ValueError as exc:
        reasons.append(f"invalid_adapter_config:{exc}")
    try:
        cur_holdouts = verify_holdouts_fail_closed()
        for k, v in cur_holdouts.items():
            if v != (prop.get("holdout_sha256_lf") or {}).get(k):
                reasons.append(f"stale_holdout_hash:{k}")
    except RuntimeError as exc:
        reasons.append(str(exc))
    for sp in ("train", "val", "test"):
        fp = ds_dir / f"{sp}.jsonl"
        if not fp.is_file() or _lf_sha256(fp) != (prop.get("dataset_sha256_lf") or {}).get(sp):
            reasons.append(f"stale_dataset_hash:{sp}")
    t_hashes = prop.get("trainer_sha256_lf") or {}
    for req_t in REQUIRED_TRAINER_SCRIPTS:
        if req_t not in t_hashes:
            reasons.append(f"missing_trainer_hash:{req_t}")
        else:
            tp = ROOT / req_t
            if not tp.is_file() or _lf_sha256(tp) != t_hashes[req_t]:
                reasons.append(f"stale_trainer_hash:{req_t}")
    tm = prop.get("token_mask_audit_summary") or {}
    if not tm.get("real_mask_audit_passed") or tm.get("non_assistant_supervised_tokens") != 0 or tm.get("truncated_rows") != 0:
        reasons.append("invalid_mask_audit")
    if not approval_path.is_file():
        reasons.append(f"missing_separate_owner_approval:{approval_path.name}")
    else:
        appr = json.loads(approval_path.read_text(encoding="utf-8"))
        if appr.get("approved_proposal_digest") != prop.get("proposal_digest"):
            reasons.append("approval_digest_mismatch")
        if appr.get("authorized_operation") != "canary_gpu_8_steps":
            reasons.append("approval_operation_mismatch")
        if appr.get("owner_dataset_reviewed") is not True:
            reasons.append("missing_owner_dataset_review")
    if check_hardware:
        if competing_apps_fn is not None:
            comp_apps = competing_apps_fn()
            if comp_apps:
                reasons.append(f"competing_gpu_workloads_detected:{comp_apps}")
        else:
            pol_rep = (gpu_policy_fn or gpp.inspect_live_gpu_workloads)()
            if not pol_rep.get("ok"):
                reasons.append(f"competing_gpu_workloads_detected:{pol_rep.get('blocking_workloads')}")
        pf_fn = hw_preflight_fn or t42.hardware_preflight
        ok_hw, _hw_rep, hw_issues = pf_fn(min_free_ram_gb=MIN_FREE_RAM_GB, min_free_vram_mb=MIN_FREE_VRAM_MB)
        if not ok_hw:
            reasons.extend(hw_issues or ["hardware_preflight_failed"])
    return len(reasons) == 0, reasons


def run_canary_command(
    *,
    ds_dir: Path = DS_DIR,
    proposal_path: Path = PROPOSAL_PATH,
    approval_path: Path = APPROVAL_PATH,
    output_dir: Path | None = None,
    engine_fn: Callable[..., dict[str, Any]] | None = None,
    competing_apps_fn: Callable[[], list[dict[str, str]]] | None = None,
    gpu_policy_fn: Callable[[], dict[str, Any]] | None = None,
    hw_preflight_fn: Callable[..., tuple[bool, dict[str, Any], list[str]]] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Strictly gated canary launcher invoking `execute_qlora_training()` ONLY after all gates pass."""
    ok, reasons = verify_approval_and_gates(
        ds_dir=ds_dir,
        proposal_path=proposal_path,
        approval_path=approval_path,
        check_hardware=True,
        competing_apps_fn=competing_apps_fn,
        gpu_policy_fn=gpu_policy_fn,
        hw_preflight_fn=hw_preflight_fn,
    )
    if not ok:
        return False, {"status": "BLOCKED", "reasons": reasons}
    prop = json.loads(proposal_path.read_text(encoding="utf-8"))
    adapted = adapt_proposal_for_engine(prop)
    out_dir = output_dir if output_dir is not None else (RUNS_DIR / f"v4_5_r3_canary_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    if out_dir.exists() and any(out_dir.iterdir()):
        return False, {"status": "BLOCKED", "reasons": [f"output_dir_not_empty:{out_dir}"]}
    fn = engine_fn or t42.execute_qlora_training
    res = fn(ds_dir=ds_dir, proposal=adapted, max_steps=CANARY_STEPS, output_dir=out_dir)
    return str(res.get("status")) == "COMPLETED", res


# ---------------------------------------------------------------------------
# Phase R17.5A — Strictly Gated 100-Step V4.5r3 Pilot Launcher
# ---------------------------------------------------------------------------

def adapt_pilot_proposal_for_engine(proposal: dict[str, Any]) -> dict[str, Any]:
    """Explicit, strictly validated adapter for `pilot_gpu_100_steps` -> `execute_qlora_training()`."""
    auth_op = str(proposal.get("authorized_operation") or "")
    if auth_op != "pilot_gpu_100_steps":
        raise ValueError(f"INVALID_PILOT_OPERATION:{auth_op}")
    if str(proposal.get("dataset_version") or "") != "v4_5_r3_pilot":
        raise ValueError(f"INVALID_PILOT_DATASET_VERSION:{proposal.get('dataset_version')}")
    strat = str(proposal.get("adapter_strategy") or "")
    if not strat.startswith("fresh_lora_adapter_on_pinned_base"):
        raise ValueError(f"PILOT_MUST_START_FRESH_LORA_ADAPTER:{strat}")
    ec = proposal.get("effective_config")
    sg = proposal.get("safety_gates")
    re_est = proposal.get("resource_estimates") or {}
    if not isinstance(ec, dict) or not isinstance(sg, dict):
        raise ValueError("MISSING_EFFECTIVE_CONFIG_OR_SAFETY_GATES")
    req_ec = (
        "lora_r", "lora_alpha", "lora_dropout", "learning_rate", "max_length",
        "batch_size", "gradient_accumulation_steps", "max_optimizer_steps",
        "eval_every_steps", "checkpoint_every_steps", "seed",
    )
    missing_ec = [k for k in req_ec if ec.get(k) is None]
    if missing_ec:
        raise ValueError(f"MISSING_PILOT_CONFIG_KEYS:{missing_ec}")
    if int(ec["max_optimizer_steps"]) != PILOT_STEPS:
        raise ValueError(f"PILOT_MUST_BE_EXACTLY_100_STEPS:got={ec['max_optimizer_steps']}")
    if int(ec["batch_size"]) != 1:
        raise ValueError(f"BATCH_SIZE_MUST_BE_1:got={ec['batch_size']}")
    if int(ec["gradient_accumulation_steps"]) != 16:
        raise ValueError(f"GRAD_ACCUM_MUST_BE_16:got={ec['gradient_accumulation_steps']}")
    if int(ec["max_length"]) != MAX_LENGTH:
        raise ValueError(f"MAX_LENGTH_MISMATCH:got={ec['max_length']}")
    if str(ec.get("optimizer")) != "PagedAdamW8bit":
        raise ValueError(f"OPTIMIZER_MISMATCH:{ec.get('optimizer')}")
    if int(ec["lora_r"]) != 16 or int(ec["lora_alpha"]) != 32 or abs(float(ec["lora_dropout"]) - 0.05) > 1e-6:
        raise ValueError("LORA_HYPERPARAM_MISMATCH")
    if abs(float(ec["learning_rate"]) - 3e-5) > 1e-9:
        raise ValueError(f"LEARNING_RATE_MISMATCH:{ec['learning_rate']}")
    if int(ec["eval_every_steps"]) != 20 or int(ec["checkpoint_every_steps"]) != 20:
        raise ValueError("EVAL_AND_CHECKPOINT_MUST_BE_EVERY_20_STEPS")
    if ec.get("save_best_val_checkpoint") is not True or ec.get("measure_baseline_val_loss_before_training") is not True:
        raise ValueError("BASELINE_VAL_AND_BEST_CHECKPOINT_REQUIRED")
    if float(sg.get("min_free_ram_gb", 0)) < MIN_FREE_RAM_GB:
        raise ValueError(f"MIN_FREE_RAM_BELOW_STRICT_5_5_GB:{sg.get('min_free_ram_gb')}")
    if int(sg.get("min_free_vram_mb", 0)) < MIN_FREE_VRAM_MB:
        raise ValueError(f"MIN_FREE_VRAM_BELOW_6800_MIB:{sg.get('min_free_vram_mb')}")
    if float(sg.get("thermal_hard_cutoff_c", 999)) > 85.0:
        raise ValueError(f"THERMAL_CUTOFF_TOO_HIGH:{sg.get('thermal_hard_cutoff_c')}")
    if float(sg.get("thermal_pacing_start_c", 999)) > 78.0:
        raise ValueError(f"THERMAL_PACING_TOO_HIGH:{sg.get('thermal_pacing_start_c')}")
    max_wall_min = float(re_est.get("max_wall_minutes_budget", PILOT_MAX_WALL_MINUTES))
    if max_wall_min <= 0 or max_wall_min > PILOT_MAX_WALL_MINUTES:
        raise ValueError(f"MAX_WALL_MINUTES_INVALID:{max_wall_min}")

    return {
        **proposal,
        "hyperparameters": {
            "seed": int(ec["seed"]),
            "max_length": int(ec["max_length"]),
            "lora_r": int(ec["lora_r"]),
            "lora_alpha": int(ec["lora_alpha"]),
            "lora_dropout": float(ec["lora_dropout"]),
            "grad_accum": int(ec["gradient_accumulation_steps"]),
            "lr": float(ec["learning_rate"]),
            "batch_size": int(ec["batch_size"]),
            "grad_clip_max_norm": 1.0,
            "eval_every_steps": int(ec["eval_every_steps"]),
            "checkpoint_every_steps": int(ec["checkpoint_every_steps"]),
            "val_eval_limit": int(ec.get("val_eval_limit", PILOT_EXPECTED_SPLITS["val"])),
            "measure_baseline_val_loss_before_training": True,
            "save_best_val_checkpoint": True,
        },
        "resource_budget": {
            "max_gpu_temp_c": float(sg["thermal_hard_cutoff_c"]),
            "max_wall_minutes": max_wall_min,
            "cooldown_trigger_c": float(sg.get("thermal_pacing_start_c", 78.0)),
            "cooldown_resume_c": float(sg.get("thermal_resume_c", 70.0)),
            "min_free_ram_gb": float(sg["min_free_ram_gb"]),
            "min_free_vram_mb": int(sg["min_free_vram_mb"]),
        },
    }


def verify_pilot_approval_and_gates(
    *,
    ds_dir: Path = PILOT_DS_DIR,
    proposal_path: Path = PILOT_PROPOSAL_PATH,
    approval_path: Path = PILOT_APPROVAL_PATH,
    check_hardware: bool = True,
    competing_apps_fn: Callable[[], list[dict[str, str]]] | None = None,
    gpu_policy_fn: Callable[[], dict[str, Any]] | None = None,
    hw_preflight_fn: Callable[..., tuple[bool, dict[str, Any], list[str]]] | None = None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not proposal_path.is_file():
        return False, ["missing_pilot_proposal"]
    prop = json.loads(proposal_path.read_text(encoding="utf-8"))
    if _canonical_digest(prop) != prop.get("proposal_digest"):
        reasons.append("proposal_digest_tampered")
    if prop.get("base_model_id") != BASE_MODEL or prop.get("base_model_revision") != PINNED_REV or prop.get("tokenizer_revision") != t42.PINNED_TOKENIZER_REV:
        reasons.append("pinned_revision_mismatch")
    if ds_dir.resolve().is_relative_to(ROOT.resolve()):
        rel_ds = str(ds_dir.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
        if prop.get("dataset_dir") != rel_ds or rel_ds != "data/training_v4/v4_5_r3_pilot":
            reasons.append(f"dataset_dir_mismatch:{rel_ds}!={prop.get('dataset_dir')}")
    if prop.get("candidate_output_tag") in PROTECTED_TAGS:
        reasons.append("protected_production_tag")
    try:
        adapt_pilot_proposal_for_engine(prop)
    except ValueError as exc:
        reasons.append(f"invalid_pilot_adapter_config:{exc}")
    try:
        cur_holdouts = verify_holdouts_fail_closed()
        for k, v in cur_holdouts.items():
            if v != (prop.get("holdout_sha256_lf") or {}).get(k):
                reasons.append(f"stale_holdout_hash:{k}")
    except RuntimeError as exc:
        reasons.append(str(exc))
    for sp, exp_n in PILOT_EXPECTED_SPLITS.items():
        fp = ds_dir / f"{sp}.jsonl"
        if not fp.is_file():
            reasons.append(f"missing_dataset_split:{sp}")
            continue
        if _lf_sha256(fp) != (prop.get("dataset_sha256_lf") or {}).get(sp):
            reasons.append(f"stale_dataset_hash:{sp}")
        actual_n = _count_jsonl_rows(fp)
        if actual_n != exp_n:
            reasons.append(f"dataset_row_count_mismatch:{sp}:{actual_n}!={exp_n}")
    t_hashes = prop.get("trainer_sha256_lf") or {}
    for req_t in REQUIRED_TRAINER_SCRIPTS:
        if req_t not in t_hashes:
            reasons.append(f"missing_trainer_hash:{req_t}")
        else:
            tp = ROOT / req_t
            if not tp.is_file() or _lf_sha256(tp) != t_hashes[req_t]:
                reasons.append(f"stale_trainer_hash:{req_t}")
    tm = prop.get("token_mask_audit_summary") or {}
    if not tm.get("real_mask_audit_passed") or tm.get("non_assistant_supervised_tokens") != 0 or tm.get("truncated_rows") != 0:
        reasons.append("invalid_mask_audit")
    if not approval_path.is_file():
        reasons.append(f"missing_separate_owner_approval:{approval_path.name}")
    else:
        appr = json.loads(approval_path.read_text(encoding="utf-8"))
        if appr.get("approved_proposal_digest") != prop.get("proposal_digest"):
            reasons.append("approval_digest_mismatch")
        if appr.get("authorized_operation") != "pilot_gpu_100_steps":
            reasons.append("approval_operation_mismatch")
        if appr.get("owner_dataset_reviewed") is not True:
            reasons.append("missing_owner_dataset_review")
    if check_hardware:
        if competing_apps_fn is not None:
            comp_apps = competing_apps_fn()
            if comp_apps:
                reasons.append(f"competing_gpu_workloads_detected:{comp_apps}")
        else:
            pol_rep = (gpu_policy_fn or gpp.inspect_live_gpu_workloads)()
            if not pol_rep.get("ok"):
                reasons.append(f"competing_gpu_workloads_detected:{pol_rep.get('blocking_workloads')}")
        pf_fn = hw_preflight_fn or t42.hardware_preflight
        ok_hw, _hw_rep, hw_issues = pf_fn(min_free_ram_gb=MIN_FREE_RAM_GB, min_free_vram_mb=MIN_FREE_VRAM_MB)
        if not ok_hw:
            reasons.extend(hw_issues or ["hardware_preflight_failed"])
    return len(reasons) == 0, reasons


def run_pilot_command(
    *,
    ds_dir: Path = PILOT_DS_DIR,
    proposal_path: Path = PILOT_PROPOSAL_PATH,
    approval_path: Path = PILOT_APPROVAL_PATH,
    output_dir: Path | None = None,
    engine_fn: Callable[..., dict[str, Any]] | None = None,
    competing_apps_fn: Callable[[], list[dict[str, str]]] | None = None,
    gpu_policy_fn: Callable[[], dict[str, Any]] | None = None,
    hw_preflight_fn: Callable[..., tuple[bool, dict[str, Any], list[str]]] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Strictly gated 100-step V4.5r3 pilot launcher invoking `execute_qlora_training()` ONLY after all gates pass."""
    ok, reasons = verify_pilot_approval_and_gates(
        ds_dir=ds_dir,
        proposal_path=proposal_path,
        approval_path=approval_path,
        check_hardware=True,
        competing_apps_fn=competing_apps_fn,
        gpu_policy_fn=gpu_policy_fn,
        hw_preflight_fn=hw_preflight_fn,
    )
    if not ok:
        return False, {"status": "BLOCKED", "reasons": reasons}
    prop = json.loads(proposal_path.read_text(encoding="utf-8"))
    adapted = adapt_pilot_proposal_for_engine(prop)
    out_dir = output_dir if output_dir is not None else (RUNS_DIR / f"v4_5_r3_pilot_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    if out_dir.exists() and any(out_dir.iterdir()):
        return False, {"status": "BLOCKED", "reasons": [f"output_dir_not_empty:{out_dir}"]}
    fn = engine_fn or t42.execute_qlora_training
    res = fn(ds_dir=ds_dir, proposal=adapted, max_steps=PILOT_STEPS, output_dir=out_dir)
    return str(res.get("status")) == "COMPLETED", res


def main() -> int:
    ap = argparse.ArgumentParser(description="KORUSUKE V4.5r3 Gated QLoRA Canary & Pilot Launcher")
    ap.add_argument("--prepare-canary", action="store_true", help="Run real train+val mask audit & write immutable canary proposal (NO GPU training).")
    ap.add_argument("--verify-only", action="store_true", help="Verify canary proposal, hashes, approval & live hardware gates (NO GPU training).")
    ap.add_argument("--run-canary", action="store_true", help="Execute strictly gated 8-step GPU canary (requires approval + hardware gates).")
    ap.add_argument("--verify-pilot", action="store_true", help="Verify V4.5r3 pilot proposal, hashes, approval & live hardware gates (NO GPU training).")
    ap.add_argument("--run-pilot", action="store_true", help="Execute strictly gated 100-step GPU pilot (requires separate approval + hardware gates).")
    ap.add_argument("--output-dir", type=Path, default=None, help="Optional unique candidate run directory.")
    args = ap.parse_args()

    if args.prepare_canary:
        audit = run_strict_train_and_val_mask_audit(DS_DIR, MAX_LENGTH)
        MASK_AUDIT_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
        prop = build_proposal(ds_dir=DS_DIR, audit=audit)
        PROPOSAL_PATH.write_text(json.dumps(prop, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
        print(f"MASK_AUDIT=PASS train={audit['splits']['train']['rows_audited']} val={audit['splits']['val']['rows_audited']} max_tok={max(audit['splits']['train']['tokens_max'], audit['splits']['val']['tokens_max'])} leakage=0 truncated=0")
        print(f"PROPOSAL={PROPOSAL_PATH}")
        print(f"CANARY_DIGEST={prop['proposal_digest']}")
        return 0

    if args.verify_only:
        ok, reasons = verify_approval_and_gates(ds_dir=DS_DIR, proposal_path=PROPOSAL_PATH, approval_path=APPROVAL_PATH)
        print(f"GATES_OK={ok} reasons={reasons}")
        return 0 if ok else 1

    if args.run_canary:
        ok, res = run_canary_command(
            ds_dir=DS_DIR,
            proposal_path=PROPOSAL_PATH,
            approval_path=APPROVAL_PATH,
            output_dir=args.output_dir,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if ok else 1

    if args.verify_pilot:
        ok, reasons = verify_pilot_approval_and_gates(
            ds_dir=PILOT_DS_DIR,
            proposal_path=PILOT_PROPOSAL_PATH,
            approval_path=PILOT_APPROVAL_PATH,
        )
        print(f"PILOT_GATES_OK={ok} reasons={reasons}")
        return 0 if ok else 1

    if args.run_pilot:
        ok, res = run_pilot_command(
            ds_dir=PILOT_DS_DIR,
            proposal_path=PILOT_PROPOSAL_PATH,
            approval_path=PILOT_APPROVAL_PATH,
            output_dir=args.output_dir,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if ok else 1

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
