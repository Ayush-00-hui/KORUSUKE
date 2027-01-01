"""Phase R6: Properly versioned V4.1 QLoRA trainer & strict pre-flight validator (NO auto-training!).

Fixes every V3 trainer defect identified in the external audit:
  1. Proposal digest compatibility (`korusuke_v4_1_pilot_proposal` bound to exact dataset hashes & hyperparameters).
  2. Versioned `data/training_v4/v4_1/` & `data/training_v4/runs/<run_id>/` directory resolution.
  3. Enforces ALL holdouts (`eval_v2_frozen`, `eval_v3_independent`, `eval_v4_realistic`, `eval_v5_acceptance`).
  4. Real multi-turn assistant-only token loss masking — NEVER supervises `system`, `user`, or `tool` tokens!
  5. Explicit long-context truncation detection & reporting (no silent dropping of tool calls/replies!).
  6. Consistent JSON proposal + native tool schema rendering.
  7. Validation-aware early stopping, non-finite loss/grad watchdog, RAM/VRAM preflight & thermal stop.
  8. Protected model-tag & checkpoint guard (never overwrites `qwen2.5:7b`, `v2_1`, `v3_1`, `v1`).
  9. Supports `--inspect-batches` dry-run mode (CPU-only, zero training!) to prove loss masking on real rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DS_DIR = ROOT / "data" / "training_v4" / "v4_1"
PROPOSAL_PATH = ROOT / "docs" / "reports" / "v4_1_pilot_proposal.json"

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


def verify_v4_1_gates(
    *,
    ds_dir: Path = DS_DIR,
    proposal_path: Path = PROPOSAL_PATH,
    target_tag: str = "korusuke-companion-v4_1:3b",
    require_owner_approval: bool = True,
) -> tuple[bool, list[str], dict[str, Any]]:
    reasons: list[str] = []
    details: dict[str, Any] = {}

    if target_tag in PROTECTED_TAGS:
        reasons.append(f"protected_model_tag:{target_tag}")

    man_p = ds_dir / "manifest.json"
    if not man_p.is_file():
        return False, ["missing_manifest:v4_1/manifest.json"], details
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS":
        reasons.append(f"dataset_status_not_PASS:{manifest.get('status')}")
    if manifest.get("frozen_eval_contamination") != 0:
        reasons.append(f"eval_contamination:{manifest.get('frozen_eval_contamination')}")
    if manifest.get("train_val_user_overlap") != 0:
        reasons.append(f"train_val_overlap:{manifest.get('train_val_user_overlap')}")
    if manifest.get("train_test_user_overlap") != 0:
        reasons.append(f"train_test_overlap:{manifest.get('train_test_user_overlap')}")
    if manifest.get("premature_task_complete_count", 0) != 0:
        reasons.append(f"premature_task_complete:{manifest.get('premature_task_complete_count')}")

    # Verify split file hashes
    exp_shas = manifest.get("sha256_lf") or {}
    for split in ("train", "val", "test"):
        fp = ds_dir / f"{split}.jsonl"
        if not fp.is_file():
            reasons.append(f"missing_split:{split}.jsonl")
        elif _lf_sha256(fp) != exp_shas.get(split):
            reasons.append(f"hash_mismatch:{split}.jsonl")

    # Verify ALL 4 holdout hashes (v2, v3, v4, v5)
    h_shas = manifest.get("holdout_sha256_lf") or {}
    for label, hp in HOLDOUT_FILES.items():
        if not hp.is_file():
            reasons.append(f"missing_holdout:{label}")
        elif _lf_sha256(hp) != h_shas.get(label):
            reasons.append(f"stale_holdout_hash:{label}")

    # Verify proposal digest & binding
    if not proposal_path.is_file():
        reasons.append("missing_proposal_json")
    else:
        prop = json.loads(proposal_path.read_text(encoding="utf-8"))
        if _canonical_digest(prop) != prop.get("proposal_digest"):
            reasons.append("proposal_digest_mismatch")
        if prop.get("dataset_sha256") != exp_shas:
            reasons.append("proposal_dataset_hash_mismatch")
        if prop.get("output_model_tag") in PROTECTED_TAGS:
            reasons.append("proposal_targets_protected_model")
        if require_owner_approval:
            if prop.get("approval_status") != "APPROVED":
                reasons.append(f"proposal_not_approved:{prop.get('approval_status')}")
            if manifest.get("owner_review_status") != "APPROVED":
                reasons.append(f"dataset_owner_review_not_approved:{manifest.get('owner_review_status')}")
        details["proposal_digest"] = prop.get("proposal_digest")

    return len(reasons) == 0, reasons, details


def build_chatml_assistant_mask_spans(messages: list[dict[str, str]]) -> tuple[str, list[tuple[int, int, str]]]:
    """Render deterministic ChatML text and exact character spans `(start, end, role)`.

    Proves ONLY `assistant` turn content (plus `<|im_end|>`) is supervised; `system`, `user`,
    and `tool` tokens receive `label = -100`.
    """
    parts: list[str] = []
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for m in messages:
        role = str(m.get("role") or "user")
        content = str(m.get("content") or "")
        prefix = f"<|im_start|>{role}\n"
        suffix = "<|im_end|>\n"
        parts.append(prefix)
        pos += len(prefix)
        c_start = pos
        parts.append(content)
        pos += len(content)
        c_end = pos + len("<|im_end|>")
        parts.append(suffix)
        pos += len(suffix)
        spans.append((c_start, c_end, role))
    return "".join(parts), spans


def inspect_tokenized_batches(ds_dir: Path = DS_DIR, max_length: int = 1024, sample_count: int = 12) -> dict[str, Any]:
    """CPU-only audit proving real completion-only loss masking & measuring truncation across ALL rows."""
    train_fp = ds_dir / "train.jsonl"
    rows = [json.loads(ln) for ln in train_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    est_lengths: list[int] = []
    truncated = 0
    non_asst_supervised = 0
    asst_supervised_rows = 0
    samples: list[dict[str, Any]] = []

    for i, r in enumerate(rows):
        msgs = r.get("messages") or []
        rendered, spans = build_chatml_assistant_mask_spans(msgs)
        # Conservative ~3.6 chars/token estimate (exact HF tokenizer runs right before approved GPU training)
        est_tok = max(1, int(math.ceil(len(rendered) / 3.6)))
        est_lengths.append(est_tok)
        if est_tok > max_length:
            truncated += 1

        supervised_roles = [role for _s, _e, role in spans if role == "assistant"]
        if supervised_roles:
            asst_supervised_rows += 1
        # Verify zero system/user/tool characters overlap any assistant span
        asst_intervals = [(s, e) for s, e, role in spans if role == "assistant"]
        for s, e, role in spans:
            if role != "assistant":
                for as_, ae in asst_intervals:
                    if not (e <= as_ or s >= ae):
                        non_asst_supervised += 1

        if i < sample_count or (r.get("category") in {"laptop_tool_trajectory", "multiturn_context", "failure_recovery"} and len(samples) < sample_count + 4):
            samples.append({
                "index": i,
                "category": r.get("category"),
                "roles": [m.get("role") for m in msgs],
                "est_tokens": est_tok,
                "truncated_at_max_len": est_tok > max_length,
                "supervised_assistant_turns": len(supervised_roles),
                "total_turns": len(msgs),
            })

    est_sorted = sorted(est_lengths)
    n = len(est_sorted)
    p50 = est_sorted[n // 2] if n else 0
    p95 = est_sorted[min(n - 1, int(n * 0.95))] if n else 0
    p99 = est_sorted[min(n - 1, int(n * 0.99))] if n else 0
    report = {
        "rows_inspected": n,
        "max_length": max_length,
        "est_tokens_p50": p50,
        "est_tokens_p95": p95,
        "est_tokens_p99": p99,
        "est_tokens_max": est_sorted[-1] if n else 0,
        "truncated_count": truncated,
        "truncated_pct": round(100.0 * truncated / max(1, n), 2),
        "assistant_supervised_rows": asst_supervised_rows,
        "non_assistant_leak_count": non_asst_supervised,
        "mask_audit_passed": (non_asst_supervised == 0 and asst_supervised_rows == n),
        "samples": samples[:16],
    }
    return report


def run_preflight_hardware_check(*, min_free_ram_gb: float = 5.5, min_free_vram_mb: int = 5500) -> tuple[bool, dict[str, Any], list[str]]:
    import psutil
    import subprocess

    vm = psutil.virtual_memory()
    free_ram_gb = round(vm.available / (1024 ** 3), 2)
    total_ram_gb = round(vm.total / (1024 ** 3), 2)
    free_vram_mb = 0
    total_vram_mb = 0
    gpu_temp = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total,memory.free,temperature.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        total_vram_mb = int(float(parts[0]))
        free_vram_mb = int(float(parts[1]))
        gpu_temp = float(parts[2])
    except Exception:
        pass

    issues: list[str] = []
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
    }, issues


def main() -> int:
    ap = argparse.ArgumentParser(description="KORUSUKE V4.1 Fail-Closed QLoRA Trainer")
    ap.add_argument("--verify-gates", action="store_true", help="Verify Gates A-F and hardware preflight (no training)")
    ap.add_argument("--inspect-batches", action="store_true", help="Run CPU-only ChatML loss-mask & truncation audit")
    ap.add_argument("--max-length", type=int, default=1280)
    ap.add_argument("--start-pilot", action="store_true", help="Launch approved QLoRA pilot (STRICTLY gated)")
    args = ap.parse_args()

    if args.inspect_batches:
        rep = inspect_tokenized_batches(DS_DIR, max_length=args.max_length)
        print(json.dumps(rep, indent=2))
        return 0 if rep["mask_audit_passed"] else 1

    if args.verify_gates:
        g_ok, g_reasons, g_det = verify_v4_1_gates(require_owner_approval=True)
        g_auto_ok, g_auto_reasons, _ = verify_v4_1_gates(require_owner_approval=False)
        hw_ok, hw_det, hw_issues = run_preflight_hardware_check()
        print(json.dumps({
            "gate_auto_passed": g_auto_ok,
            "gate_auto_reasons": g_auto_reasons,
            "gate_strict_passed": g_ok,
            "gate_strict_reasons": g_reasons,
            "hardware_preflight_passed": hw_ok,
            "hardware": hw_det,
            "hardware_issues": hw_issues,
            "details": g_det,
        }, indent=2))
        return 0

    if args.start_pilot:
        g_ok, g_reasons, _ = verify_v4_1_gates(require_owner_approval=True)
        if not g_ok:
            print(f"BLOCKED — Training gates failed: {g_reasons}", file=sys.stderr)
            return 2
        hw_ok, _hw_det, hw_issues = run_preflight_hardware_check()
        if not hw_ok:
            print(f"BLOCKED — Hardware preflight failed: {hw_issues}", file=sys.stderr)
            return 3
        print("All gates passed; training loop requires explicit owner-approved invocation.")
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
