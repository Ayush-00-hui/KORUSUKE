"""Regression tests for R17.3A–R17.3C dataset repair & fail-closed training gates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import train_v4_5_qlora as t45


@pytest.mark.skipif(not (ROOT / "data" / "training_v4" / "v4_5_r2" / "manifest.json").is_file(), reason="local git-ignored data/training_v4/v4_5_r2 not present in CI")
def test_r17_3a_all_7_reviewed_defects_removed_or_repaired() -> None:
    ds_dir = ROOT / "data" / "training_v4" / "v4_5_r2"
    all_gids: set[str] = set()
    for sp in ("train", "val", "test"):
        for ln in (ds_dir / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            all_gids.add(row["group_id"])
            assert row["language"] in {"en", "hi", "hinglish"}, f"Lazy/invalid lang label: {row['language']}"
            assert row["messages"][-1]["role"] == "assistant", f"Row does not end with assistant: {row['group_id']}"
    for bad in ("partial_1", "r7_reuse_security", "tl_4", "rec_4", "rec_5", "tl_8", "conf_doc_0"):
        assert bad not in all_gids, f"Old defective row still present: {bad}"
    for good in ("tl_4_repaired", "rec_4_repaired", "rec_5_repaired", "tl_8_repaired", "conf_doc_0_repaired"):
        assert good in all_gids, f"Missing repaired replacement: {good}"


@pytest.mark.skipif(not (ROOT / "data" / "training_v4" / "v4_5_r2" / "manifest.json").is_file(), reason="local git-ignored data/training_v4/v4_5_r2 not present in CI")
def test_r17_3c_manifest_and_strict_gates(tmp_path: Path) -> None:
    man = json.loads((ROOT / "data" / "training_v4" / "v4_5_r2" / "manifest.json").read_text(encoding="utf-8"))
    assert man["shared_group_ids_across_splits"] == 0
    assert man["frozen_eval_contamination"] == 0
    assert man["auto_language_labels_remaining"] == 0
    assert man["raw_private_history_exported"] is False
    for h in ("eval_v2_frozen", "eval_v3_independent", "eval_v4_realistic", "eval_v5_acceptance", "eval_v6_frozen"):
        assert h in man["holdout_sha256_lf"]

    # Strict 5.5 GB RAM threshold restored!
    assert t45.MIN_FREE_RAM_GB == 5.5
    assert t45.MIN_FREE_VRAM_MB == 6800

    # Protected tags cannot be targeted
    with pytest.raises(RuntimeError, match="FAIL_CLOSED_PROTECTED_TAG"):
        t45.build_proposal(audit={"real_mask_audit_passed": True}, candidate_tag="korusuke-companion-v3_1:3b")

    # Missing separate owner approval MUST fail closed (hermetic path)!
    ok, reasons = t45.verify_approval_and_gates(approval_path=tmp_path / "missing_approval.json")
    assert not ok
    assert any("missing_separate_owner_approval" in r for r in reasons)
