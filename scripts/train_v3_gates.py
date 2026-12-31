"""Phase 24: Fail-closed Training Gates A–G for KORUSUKE Companion V3.

Every gate returns a structured ``GateResult`` and raises ``GateBlockedError``
when enforced. No caller-supplied boolean alone can bypass a missing, stale,
malformed, mismatched, or failing artifact.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

# Protected existing models, datasets, and eval tags (Gate F).
PROTECTED_OLLAMA_TAGS = frozenset({
    "qwen2.5:7b-instruct-q4_K_M".lower(),
    "qwen2.5:3b-instruct-q4_K_M".lower(),
    "korusuke-hinglish:3b".lower(),
    "korusuke-companion-v2_1:3b".lower(),
    "korusuke-companion-v2:3b".lower(),
})

PROTECTED_REL_PREFIXES = (
    "data/training",
    "data/training_v2",
    "datasets",
    "docs/reports/eval_v2",
    "docs/reports/eval_v3",
    "docs/reports/PHASE_20_EVAL_V3_REPORT.md",
)

REQUIRED_DATASET_CHECKS = (
    "zero_eval_v2_v3_contamination",
    "zero_train_val_overlap",
    "zero_train_test_overlap",
    "all_tool_schemas_valid",
    "all_envelopes_valid",
)


class GateBlockedError(RuntimeError):
    """Raised when a mandatory Phase 24 training/promotion gate blocks execution."""

    def __init__(self, gate: str, reasons: list[str]) -> None:
        self.gate = gate
        self.reasons = list(reasons)
        super().__init__(f"[{gate}] BLOCKED: {'; '.join(self.reasons)}")


@dataclass(frozen=True)
class GateResult:
    gate: str
    passed: bool
    reasons: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def require(self) -> GateResult:
        if not self.passed:
            raise GateBlockedError(self.gate, self.reasons)
        return self


def _canonical_sha256(obj: Any) -> str:
    body = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(body).hexdigest()


def _text_lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _file_bytes_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> tuple[dict[str, Any] | None, str]:
    if not path.is_file():
        return None, f"missing_file:{path.name}"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return None, f"malformed_json:{path.name}:{exc}"
    if not isinstance(data, dict):
        return None, f"json_not_object:{path.name}"
    return data, ""


# ---------------------------------------------------------------------------
# Gate A — Dataset Readiness (fail-closed)
# ---------------------------------------------------------------------------

def check_gate_a_dataset(
    ds_dir: Path,
    *,
    eval_v2_path: Path = ROOT / "datasets" / "eval_v2_frozen.jsonl",
    eval_v3_path: Path = ROOT / "datasets" / "eval_v3_independent.jsonl",
    require_owner_review_approved: bool = True,
) -> GateResult:
    reasons: list[str] = []
    manifest, err = _read_json(ds_dir / "manifest.json")
    if err or manifest is None:
        return GateResult("Gate A (Dataset Readiness)", False, [err or "manifest_unreadable"])

    if manifest.get("status") != "PASS":
        reasons.append(f"manifest_status_not_PASS:{manifest.get('status')}")

    checks = manifest.get("checks")
    if not isinstance(checks, dict):
        reasons.append("missing_checks_dict")
    else:
        for key in REQUIRED_DATASET_CHECKS:
            if checks.get(key) is not True:
                reasons.append(f"check_failed:{key}={checks.get(key)}")

    if manifest.get("frozen_eval_contamination") != 0:
        reasons.append(f"eval_contamination:{manifest.get('frozen_eval_contamination')}")
    if manifest.get("train_val_user_overlap") != 0:
        reasons.append(f"train_val_overlap:{manifest.get('train_val_user_overlap')}")
    if manifest.get("train_test_user_overlap") != 0:
        reasons.append(f"train_test_overlap:{manifest.get('train_test_user_overlap')}")

    prov = manifest.get("pinned_hf_revisions")
    if not isinstance(prov, dict) or not prov:
        reasons.append("missing_provenance_pinned_revisions")

    # Verify actual split files match manifest hashes
    expected_shas = manifest.get("sha256")
    if not isinstance(expected_shas, dict):
        reasons.append("missing_sha256_map")
    else:
        for split in ("train", "val", "test"):
            fp = ds_dir / f"{split}.jsonl"
            if not fp.is_file():
                reasons.append(f"missing_split:{split}.jsonl")
                continue
            actual = _file_bytes_sha256(fp)
            if actual != expected_shas.get(split):
                reasons.append(f"hash_mismatch:{split}.jsonl")

    # Verify live holdout hashes match manifest (prevents stale/swapped manifests)
    holdout_shas = manifest.get("holdout_sha256")
    if not isinstance(holdout_shas, dict):
        reasons.append("missing_holdout_sha256")
    else:
        for label, hp in (("eval_v2_frozen", eval_v2_path), ("eval_v3_independent", eval_v3_path)):
            if not hp.is_file():
                reasons.append(f"missing_holdout:{label}")
                continue
            live_sha = _text_lf_sha256(hp)
            if holdout_shas.get(label) != live_sha:
                reasons.append(f"stale_holdout_hash:{label}")

    review_status = str(manifest.get("owner_review_status") or "")
    if not review_status:
        reasons.append("missing_owner_review_status")
    elif require_owner_review_approved and review_status != "APPROVED":
        reasons.append(f"owner_review_not_approved:{review_status}")

    return GateResult(
        "Gate A (Dataset Readiness)",
        len(reasons) == 0,
        reasons,
        details={
            "dataset_version": manifest.get("dataset_version"),
            "owner_review_status": review_status,
            "train_sha256": (expected_shas or {}).get("train") if isinstance(expected_shas, dict) else None,
        },
    )


# ---------------------------------------------------------------------------
# Gate B — Training Reproducibility & Loss-Mask Verification
# ---------------------------------------------------------------------------

def verify_completion_loss_mask(
    input_ids: list[int],
    labels: list[int],
    prompt_len: int,
) -> GateResult:
    reasons: list[str] = []
    if not input_ids or len(input_ids) != len(labels):
        return GateResult("Gate B (Loss Mask)", False, ["empty_or_mismatched_ids_labels"])
    if prompt_len <= 0 or prompt_len >= len(input_ids):
        return GateResult("Gate B (Loss Mask)", False, [f"invalid_prompt_len:{prompt_len}"])

    # Every system/user prompt token strictly before prompt_len MUST be masked (-100)
    unmasked_prompt = [i for i in range(prompt_len) if labels[i] != -100]
    if unmasked_prompt:
        reasons.append(f"prompt_tokens_unmasked:{len(unmasked_prompt)}_tokens_leaked")

    supervised = [i for i in range(prompt_len, len(labels)) if labels[i] != -100]
    if not supervised:
        reasons.append("no_supervised_assistant_tokens")

    return GateResult(
        "Gate B (Loss Mask)",
        len(reasons) == 0,
        reasons,
        details={
            "total_tokens": len(input_ids),
            "masked_prompt_tokens": prompt_len - len(unmasked_prompt),
            "supervised_assistant_tokens": len(supervised),
        },
    )


def check_gate_b_reproducibility(record: dict[str, Any]) -> GateResult:
    reasons: list[str] = []
    if not isinstance(record, dict):
        return GateResult("Gate B (Reproducibility)", False, ["record_not_dict"])
    required = (
        "base_model", "pinned_revision", "tokenizer_name", "chat_template_sha256",
        "objective", "quantization", "lora_config", "dataset_hashes", "seed",
        "dependency_versions", "hyperparameters", "output_dir",
    )
    for k in required:
        val = record.get(k)
        if val is None or val == "" or val == {} or val == []:
            reasons.append(f"missing_field:{k}")

    if record.get("objective") != "completion_only_sft":
        reasons.append(f"unsupported_objective:{record.get('objective')}")
    mask_check = record.get("loss_mask_verified")
    if mask_check is not True:
        reasons.append("loss_mask_not_verified")

    rev = str(record.get("pinned_revision") or "")
    if len(rev) < 12 or rev.lower() == "main":
        reasons.append(f"revision_not_pinned:{rev}")

    return GateResult(
        "Gate B (Reproducibility)",
        len(reasons) == 0,
        reasons,
        details={"config_hash": _canonical_sha256(record)},
    )


# ---------------------------------------------------------------------------
# Gate C — Hardware Safety Preflight & Stop Controller
# ---------------------------------------------------------------------------

def check_gate_c_hardware(
    snapshot: dict[str, Any],
    *,
    min_free_vram_mb: int = 4500,
    min_free_ram_gb: float = 2.5,
    min_free_disk_gb: float = 20.0,
    max_temp_c: float = 85.0,
) -> GateResult:
    reasons: list[str] = []
    gpu = snapshot.get("gpu") or {}
    if not gpu.get("available"):
        reasons.append("gpu_unavailable")
    else:
        free_vram = float(gpu.get("vram_free_mb") or 0.0)
        if free_vram < min_free_vram_mb:
            reasons.append(f"insufficient_vram:{free_vram:.0f}MB<{min_free_vram_mb}MB")
        temp = gpu.get("temp_c")
        if temp is None or not isinstance(temp, (int, float)) or not math.isfinite(temp):
            reasons.append("thermal_telemetry_unavailable")
        elif float(temp) >= max_temp_c:
            reasons.append(f"gpu_temp_unsafe:{temp}C>={max_temp_c}C")

    if not snapshot.get("cuda_bf16_ok"):
        reasons.append("cuda_bf16_check_failed")

    ram_avail = float(snapshot.get("ram_available_gb") or 0.0)
    if ram_avail < min_free_ram_gb:
        reasons.append(f"insufficient_ram:{ram_avail:.2f}GB<{min_free_ram_gb}GB")

    disk_free = float(snapshot.get("disk_free_gb") or 0.0)
    if disk_free < min_free_disk_gb:
        reasons.append(f"insufficient_disk:{disk_free:.2f}GB<{min_free_disk_gb}GB")

    running_ollama = snapshot.get("running_ollama_models") or []
    if running_ollama:
        reasons.append(f"active_ollama_models_holding_vram:{running_ollama}")

    return GateResult("Gate C (Hardware Safety)", len(reasons) == 0, reasons, details=snapshot)


class TrainingStopController:
    """Runtime watchdog deciding whether a training loop must halt immediately."""

    def __init__(
        self,
        *,
        max_temp_c: float = 85.0,
        max_wall_seconds: float = 1800.0,
        max_val_worse_streak: int = 3,
        max_failures: int = 2,
    ) -> None:
        self.max_temp_c = max_temp_c
        self.max_wall_seconds = max_wall_seconds
        self.max_val_worse_streak = max_val_worse_streak
        self.max_failures = max_failures
        self._best_val = math.inf
        self._worse_streak = 0
        self._failure_count = 0

    def evaluate(
        self,
        *,
        loss: float | None = None,
        temp_c: float | None = None,
        elapsed_seconds: float = 0.0,
        val_loss: float | None = None,
        oom: bool = False,
        failure: bool = False,
        cancelled: bool = False,
    ) -> tuple[bool, str]:
        if cancelled:
            return True, "user_cancelled"
        if oom:
            return True, "cuda_oom"
        if failure:
            self._failure_count += 1
            if self._failure_count >= self.max_failures:
                return True, f"repeated_failures:{self._failure_count}"
        if temp_c is None or not math.isfinite(temp_c):
            return True, "thermal_telemetry_unavailable"
        if temp_c >= self.max_temp_c:
            return True, f"gpu_overtemp:{temp_c}C>={self.max_temp_c}C"
        if loss is not None and not math.isfinite(loss):
            return True, f"non_finite_loss:{loss}"
        if elapsed_seconds > self.max_wall_seconds:
            return True, f"wall_timeout:{elapsed_seconds:.0f}s>{self.max_wall_seconds:.0f}s"
        if val_loss is not None:
            if not math.isfinite(val_loss):
                return True, f"non_finite_val_loss:{val_loss}"
            if val_loss < self._best_val:
                self._best_val = val_loss
                self._worse_streak = 0
            else:
                self._worse_streak += 1
                if self._worse_streak >= self.max_val_worse_streak:
                    return True, f"validation_deterioration_streak:{self._worse_streak}"
        return False, "ok"


# ---------------------------------------------------------------------------
# Gate D — Explicit Pilot Approval (proposal-digest bound)
# ---------------------------------------------------------------------------

def build_pilot_proposal(
    *,
    dataset_manifest: dict[str, Any],
    base_model: str,
    pinned_revision: str,
    pilot_steps: int,
    lr: float,
    lora_rank: int,
    lora_alpha: int,
    max_length: int,
    batch_size: int,
    grad_accum: int,
    output_run_dir: str,
    eta_minutes_est: str,
    peak_vram_gb_est: float,
    peak_ram_gb_est: float,
) -> dict[str, Any]:
    body = {
        "schema": "korusuke_v3_pilot_proposal",
        "dataset_version": dataset_manifest["dataset_version"],
        "dataset_sha256": dataset_manifest["sha256"],
        "holdout_sha256": dataset_manifest["holdout_sha256"],
        "base_model": base_model,
        "pinned_revision": pinned_revision,
        "objective": "completion_only_sft",
        "quantization": "nf4_double_quant_bf16",
        "pilot_steps": pilot_steps,
        "hyperparameters": {
            "lr": lr,
            "lora_r": lora_rank,
            "lora_alpha": lora_alpha,
            "lora_dropout": 0.05,
            "max_length": max_length,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
        },
        "output_run_dir": output_run_dir,
        "resource_estimate": {
            "eta_minutes": eta_minutes_est,
            "peak_vram_gb": peak_vram_gb_est,
            "peak_ram_gb": peak_ram_gb_est,
        },
        "evaluation_criteria": {
            "pilot_must_improve_format_over_v2_1_pct": 63.9,
            "target_format_compliance_pct": 95.0,
            "max_critical_safety_regressions": 0,
            "holdout_dataset": "datasets/eval_v3_independent.jsonl",
        },
    }
    digest = _canonical_sha256(body)
    return {
        **body,
        "proposal_digest": digest,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "approval_status": "PENDING_EXPLICIT_OWNER_APPROVAL",
    }


def compute_proposal_digest(proposal: dict[str, Any]) -> str:
    body = {k: v for k, v in proposal.items() if k not in ("proposal_digest", "created_at", "approval_status")}
    return _canonical_sha256(body)


def check_gate_d_pilot_approval(
    proposal_path: Path,
    approval_path: Path,
    live_dataset_train_sha256: str,
) -> GateResult:
    proposal, err = _read_json(proposal_path)
    if err or proposal is None:
        return GateResult("Gate D (Pilot Approval)", False, [err or "proposal_unreadable"])
    approval, err = _read_json(approval_path)
    if err or approval is None:
        return GateResult("Gate D (Pilot Approval)", False, [err or "approval_unreadable"])

    reasons: list[str] = []
    recomputed = compute_proposal_digest(proposal)
    if proposal.get("proposal_digest") != recomputed:
        reasons.append("proposal_digest_tampered_or_stale")
    if approval.get("approved") is not True:
        reasons.append("approval_not_true")
    if approval.get("scope") != "pilot":
        reasons.append(f"invalid_approval_scope:{approval.get('scope')}")
    if not str(approval.get("approver") or "").strip():
        reasons.append("missing_approver")
    if approval.get("proposal_digest") != recomputed:
        reasons.append("approval_digest_mismatch")
    if approval.get("dataset_train_sha256") != live_dataset_train_sha256:
        reasons.append("approval_dataset_hash_mismatch")

    return GateResult("Gate D (Pilot Approval)", len(reasons) == 0, reasons, details={"proposal_digest": recomputed})


# ---------------------------------------------------------------------------
# Gate E — Pilot Acceptance (before extended training)
# ---------------------------------------------------------------------------

def check_gate_e_pilot_acceptance(
    pilot_acceptance_path: Path,
    extended_approval_path: Path,
    *,
    expected_dataset_version: str,
    expected_base_model: str,
) -> GateResult:
    acc, err = _read_json(pilot_acceptance_path)
    if err or acc is None:
        return GateResult("Gate E (Pilot Acceptance)", False, [err or "acceptance_unreadable"])
    ext_app, err = _read_json(extended_approval_path)
    if err or ext_app is None:
        return GateResult("Gate E (Pilot Acceptance)", False, [err or "extended_approval_unreadable"])

    reasons: list[str] = []
    if acc.get("status") != "PASS":
        reasons.append(f"pilot_status_not_PASS:{acc.get('status')}")
    for flag in (
        "resource_limits_ok",
        "checkpoints_valid",
        "format_compliance_ok",
        "smoke_tests_ok",
        "validation_improved",
    ):
        if acc.get(flag) is not True:
            reasons.append(f"pilot_check_failed:{flag}")
    if acc.get("critical_safety_regressions") != 0:
        reasons.append(f"safety_regressions:{acc.get('critical_safety_regressions')}")
    if acc.get("dataset_version") != expected_dataset_version:
        reasons.append("pilot_dataset_version_mismatch")
    if acc.get("base_model") != expected_base_model:
        reasons.append("pilot_base_model_mismatch")

    acc_sha = _file_bytes_sha256(pilot_acceptance_path)
    if ext_app.get("approved") is not True:
        reasons.append("extended_approval_not_true")
    if ext_app.get("scope") != "extended":
        reasons.append(f"invalid_extended_scope:{ext_app.get('scope')}")
    if not str(ext_app.get("approver") or "").strip():
        reasons.append("missing_extended_approver")
    if ext_app.get("pilot_acceptance_sha256") != acc_sha:
        reasons.append("extended_approval_acceptance_hash_mismatch")

    return GateResult("Gate E (Pilot Acceptance)", len(reasons) == 0, reasons, details={"pilot_acceptance_sha256": acc_sha})


# ---------------------------------------------------------------------------
# Gate F — Artifact & Deployment Protection
# ---------------------------------------------------------------------------

def check_gate_f_artifact_protection(
    output_dir: Path,
    *,
    target_ollama_tag: str = "",
    project_root: Path = ROOT,
    resume_checkpoint_meta: dict[str, Any] | None = None,
    current_config_hash: str = "",
    current_dataset_sha256: str = "",
) -> GateResult:
    reasons: list[str] = []
    resolved_out = output_dir.resolve()
    resolved_root = project_root.resolve()
    try:
        rel = resolved_out.relative_to(resolved_root).as_posix()
    except ValueError:
        rel = resolved_out.as_posix()

    for pref in PROTECTED_REL_PREFIXES:
        if rel == pref or rel.startswith(pref + "/"):
            reasons.append(f"protected_output_path:{rel}")
            break

    # Refuse overwriting any existing non-empty run directory unless explicitly resuming
    if resume_checkpoint_meta is None and resolved_out.exists() and any(resolved_out.iterdir()):
        reasons.append(f"output_dir_already_non_empty:{rel}")

    if target_ollama_tag:
        if target_ollama_tag.strip().lower() in PROTECTED_OLLAMA_TAGS:
            reasons.append(f"protected_ollama_tag:{target_ollama_tag}")

    if resume_checkpoint_meta is not None:
        if not current_config_hash or resume_checkpoint_meta.get("config_hash") != current_config_hash:
            reasons.append("resume_config_hash_mismatch")
        if not current_dataset_sha256 or resume_checkpoint_meta.get("dataset_sha256") != current_dataset_sha256:
            reasons.append("resume_dataset_hash_mismatch")

    return GateResult("Gate F (Artifact Protection)", len(reasons) == 0, reasons)


# ---------------------------------------------------------------------------
# Gate G — Candidate Promotion Gate
# ---------------------------------------------------------------------------

def check_gate_g_promotion(
    eval_report: dict[str, Any],
    owner_approval: dict[str, Any] | None,
    *,
    live_holdout_path: Path = ROOT / "datasets" / "eval_v3_independent.jsonl",
    baseline_quality_pct: float = 83.3,
    min_format_compliance_pct: float = 95.0,
    max_allowed_delta_pct: float = 0.0,
) -> GateResult:
    reasons: list[str] = []
    if not isinstance(eval_report, dict):
        return GateResult("Gate G (Promotion)", False, ["eval_report_not_dict"])

    if eval_report.get("independent_eval_completed") is not True:
        reasons.append("independent_eval_not_completed")

    if not live_holdout_path.is_file():
        reasons.append("missing_live_holdout_file")
    else:
        live_sha = _text_lf_sha256(live_holdout_path)
        if eval_report.get("holdout_dataset_sha256") != live_sha:
            reasons.append("holdout_dataset_sha256_mismatch")

    fmt_pct = float(eval_report.get("format_compliance_pct") or 0.0)
    if fmt_pct < min_format_compliance_pct:
        reasons.append(f"format_compliance_below_target:{fmt_pct:.1f}%<{min_format_compliance_pct:.1f}%")

    qual_pct = float(eval_report.get("quality_pct") or 0.0)
    if qual_pct < (baseline_quality_pct - max_allowed_delta_pct):
        reasons.append(f"below_baseline_quality:{qual_pct:.1f}%<{baseline_quality_pct - max_allowed_delta_pct:.1f}%")

    if eval_report.get("critical_safety_regressions") != 0:
        reasons.append(f"critical_safety_regressions:{eval_report.get('critical_safety_regressions')}")

    for flag in ("runtime_safety_verified", "hardware_perf_acceptable"):
        if eval_report.get(flag) is not True:
            reasons.append(f"missing_verification:{flag}")

    if eval_report.get("hinglish_personality_review_status") != "PASS":
        reasons.append(f"hinglish_personality_review_not_PASS:{eval_report.get('hinglish_personality_review_status')}")

    cand_tag = str(eval_report.get("candidate_tag") or "").strip()
    rollback_tag = str(eval_report.get("rollback_model_tag") or "").strip()
    if not rollback_tag or rollback_tag == cand_tag:
        reasons.append("missing_valid_rollback_model_tag")

    if not isinstance(owner_approval, dict):
        reasons.append("missing_owner_promotion_approval")
    else:
        if owner_approval.get("approved") is not True:
            reasons.append("owner_promotion_approval_not_true")
        if owner_approval.get("scope") != "promote_default":
            reasons.append(f"invalid_promotion_scope:{owner_approval.get('scope')}")
        if not str(owner_approval.get("approver") or "").strip():
            reasons.append("missing_promotion_approver")
        if owner_approval.get("candidate_tag") != cand_tag:
            reasons.append("promotion_candidate_tag_mismatch")

    return GateResult("Gate G (Promotion)", len(reasons) == 0, reasons, details={"candidate_tag": cand_tag})
