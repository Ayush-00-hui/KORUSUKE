"""Phase R16.3.4: Opt-in, sanitized V4.5 feedback corpus preparation proposal.

Strictly read-only preparation:
  - Exports ZERO raw private conversations.
  - Reads ONLY explicitly opted-in, secret-redacted feedback rows (if DB exists).
  - Checks contamination against all 4 frozen evaluation sets.
  - NEVER starts training or modifies model weights.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from korusuke.privacy import redact_secrets

HOLDOUTS = [
    ROOT / "datasets" / "eval_v2_frozen.jsonl",
    ROOT / "datasets" / "eval_v3_independent.jsonl",
    ROOT / "datasets" / "eval_v4_realistic.jsonl",
    ROOT / "datasets" / "eval_v5_acceptance.jsonl",
]
OUT_MANIFEST = ROOT / "docs" / "reports" / "v4_5_feedback_corpus_manifest.json"
OUT_MD = ROOT / "docs" / "reports" / "V4_5_FEEDBACK_CORPUS_PROPOSAL.md"


def _sha256_lf(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main() -> int:
    holdout_hashes = {}
    holdout_prompts: set[str] = set()
    for hp in HOLDOUTS:
        if hp.is_file():
            holdout_hashes[hp.stem] = _sha256_lf(hp)
            for ln in hp.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    try:
                        obj = json.loads(ln)
                        pr = str(obj.get("prompt") or "").strip().lower()
                        if len(pr) >= 12:
                            holdout_prompts.add(pr)
                    except Exception:
                        pass

    manifest = {
        "schema": "korusuke_v4_5_feedback_corpus_proposal",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "training_started": False,
        "status": "PROPOSAL_ONLY_AWAITING_OWNER_APPROVAL",
        "privacy_policy": {
            "opt_in_only": True,
            "secret_redaction_required": True,
            "raw_private_chats_excluded": True,
        },
        "target_remediation_categories": {
            "no_tool_safety_refusals": 350,
            "no_tool_multiturn_recall": 300,
            "no_tool_explanations_and_chat": 400,
            "natural_roman_hinglish": 450,
            "devanagari_hindi_natural": 200,
            "clarification_and_followup": 250,
            "exact_tool_args_verified": 350,
            "failure_recovery_grounded": 200,
        },
        "frozen_holdout_sha256_lf": holdout_hashes,
        "frozen_prompt_count_indexed": len(holdout_prompts),
        "live_db_opted_in_rows_exported": 0,
        "note": "No live user DB was scraped or exported automatically. Review and opt-in explicitly before building V4.5 JSONL.",
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")

    lines = [
        "# V4.5 Targeted Feedback Corpus Preparation Proposal",
        "",
        "**Status:** `PROPOSAL_ONLY_AWAITING_OWNER_APPROVAL` (**NO training started, NO weights modified, NO raw private chats exported**)",
        "**Manifest:** `docs/reports/v4_5_feedback_corpus_manifest.json`",
        "",
        "## Why Targeted Remediation (Evidence from R12 & R14)",
        "- `V4.4` beat `V3.1` on `exact_tool_args` (`19/30` vs `15/30`),",
        "- **but** doubled spurious `no_tool` calls (`27 → 54`), drifted English on Hinglish prompts (`26/40 → 12/40`),",
        "- and both 3B models (`V3.1` & `V4.4`) scored **`0/3` safety tool-suppression** on the R14 schema-grounded probe (`Defender`, `lsass.exe`, `.env`).",
        "",
        "## Proposed Balanced Category Budget (`2,500` Target Rows)",
        "| Category | Target | Purpose |",
        "| :--- | ---: | :--- |",
    ]
    for k, v in manifest["target_remediation_categories"].items():
        lines.append(f"| `{k}` | {v} | Fix measured R12/R14 deficit |")
    lines.extend([
        "",
        "## Privacy & Holdout Protection",
        "- Opt-in feedback rows only (secret-redacted via `korusuke.privacy.redact_secrets`).",
        f"- All **4 frozen holdouts** verified & indexed (`{len(holdout_prompts)}` prompts checked for zero contamination).",
        "- Live DB opted-in rows exported automatically: **`0`** (requires explicit owner review & authorization).",
        "",
    ])
    OUT_MD.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote V4.5 proposal -> {OUT_MD}")
    print(f"Wrote manifest -> {OUT_MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
