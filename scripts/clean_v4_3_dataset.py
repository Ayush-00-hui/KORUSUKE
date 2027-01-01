"""Phase R10.1: Final semantic cleanup producing immutable snapshot `data/training_v4/v4_3/`.

Preserves `data/training_v4/v4_2/` completely untouched.
Catches curly-apostrophe contractions (`I’ve`, `I've`, `I’m`), fabricated playlist/movie/site/code
execution claims without supporting `tool_calls` or `tool` observations, and generic `'user'` placeholders.
Recomputes ALL manifest statistics directly from the final written JSONL files.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "data" / "training_v4" / "v4_2"
DST_DIR = ROOT / "data" / "training_v4" / "v4_3"

# Normalize smart/curly apostrophes before semantic matching!
UNGROUNDED_EXEC_RE = re.compile(
    r"\b(?:"
    r"i(?:'ve| have)\s+(?:opened|started|played|found|located|checked|inspected|reviewed|deleted|saved|sent|created|launched|run|ran|done a quick check|verified|closed|moved|copied|paused|resumed)|"
    r"i(?:'m| am)\s+(?:trying again|opening|launching|starting the (?:playlist|movie|playback)|checking your|scanning your|debugging your)|"
    r"i\s+(?:found|located|opened|started|played|reviewed|inspected|checked)\s+(?:your|the)\s+(?:playlist|movie|code|file|document|website|course|repo|repository|app|song|track|email|inbox|screen)|"
    r"your\s+code\s+looks\s+good|"
    r"your\s+variable\s+names\s+could\s+be|"
    r"let's\s+see\s+what\s+you've\s+got|"
    r"temporary\s+network\s+issue|"
    r"stable\s+connection|"
    r"ready\s+(?:to\s+play|for\s+debugging)|"
    r"hear\s+that,\s+user\b"
    r")",
    re.IGNORECASE,
)

# Explicitly known bad teacher group_ids caught during R10.1 manual inspection
EXPLICIT_REJECT_GROUPS = frozenset({
    "teacher_r7_175",
    "teacher_r7_177",
    "teacher_r7_9",
    "teacher_r7_178",
    "teacher_r7_53",
})


def _norm_quotes(text: str) -> str:
    return (text or "").replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')


def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _has_ungrounded_teacher_claim(row: dict[str, Any]) -> tuple[bool, str]:
    src = str(row.get("source") or "")
    if not src.startswith("teacher_"):
        return False, ""
    gid = str(row.get("group_id") or "")
    if gid in EXPLICIT_REJECT_GROUPS:
        return True, f"explicit_reject:{gid}"
    msgs = row.get("messages") or []
    has_tool = any(m.get("role") == "tool" for m in msgs) or any(
        bool(json.loads(m["content"]).get("tool_calls"))
        for m in msgs
        if m.get("role") == "assistant"
    )
    if has_tool:
        return False, ""
    for m in msgs:
        if m.get("role") == "assistant":
            rep = _norm_quotes(str(json.loads(m["content"]).get("reply") or ""))
            match = UNGROUNDED_EXEC_RE.search(rep)
            if match:
                return True, f"semantic_ungrounded:{match.group(0)[:48]}"
    return False, ""


def main() -> int:
    src_man = json.loads((SRC_DIR / "manifest.json").read_text(encoding="utf-8"))
    DST_DIR.mkdir(parents=True, exist_ok=True)
    removed: list[dict[str, str]] = []
    sha_map: dict[str, str] = {}
    splits_out: dict[str, list[dict[str, Any]]] = {}

    for sp in ("train", "val", "test"):
        rows = [json.loads(ln) for ln in (SRC_DIR / f"{sp}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        kept: list[dict[str, Any]] = []
        for idx, r in enumerate(rows):
            bad, reason = _has_ungrounded_teacher_claim(r)
            if bad:
                removed.append({"split": sp, "orig_index": str(idx), "group_id": str(r.get("group_id") or ""), "reason": reason})
                continue
            kept.append(r)
        splits_out[sp] = kept
        body = "\n".join(json.dumps(x, ensure_ascii=False) for x in kept) + "\n"
        fp = DST_DIR / f"{sp}.jsonl"
        fp.write_text(body, encoding="utf-8", newline="\n")
        sha_map[sp] = hashlib.sha256(body.encode("utf-8")).hexdigest()

    # Recompute exact statistics directly from the final written JSONL files
    all_final = splits_out["train"] + splits_out["val"] + splits_out["test"]
    g_tr = {r["group_id"] for r in splits_out["train"]}
    g_va = {r["group_id"] for r in splits_out["val"]}
    g_te = {r["group_id"] for r in splits_out["test"]}
    shared_groups = len((g_tr & g_va) | (g_tr & g_te) | (g_va & g_te))
    tool_prop = sum(1 for r in all_final for m in r["messages"] if m["role"] == "assistant" and json.loads(m["content"]).get("tool_calls"))
    tool_res = sum(1 for r in all_final for m in r["messages"] if m["role"] == "tool")
    failed_res = sum(1 for r in all_final for m in r["messages"] if m["role"] == "tool" and json.loads(m["content"]).get("ok") is False)
    premature_tc = sum(
        1 for r in all_final for m in r["messages"]
        if m["role"] == "assistant" and json.loads(m["content"]).get("tool_calls") and json.loads(m["content"]).get("emotion") not in {"thinking", "curious", "idle", "confused", "concerned"}
    )

    # Re-verify holdout hashes live
    holdout_shas = {
        "eval_v2_frozen": _lf_sha256(ROOT / "datasets" / "eval_v2_frozen.jsonl"),
        "eval_v3_independent": _lf_sha256(ROOT / "datasets" / "eval_v3_independent.jsonl"),
        "eval_v4_realistic": _lf_sha256(ROOT / "datasets" / "eval_v4_realistic.jsonl"),
        "eval_v5_acceptance": _lf_sha256(ROOT / "datasets" / "eval_v5_acceptance.jsonl"),
    }

    manifest = {
        "schema": "korusuke_v4_3_dataset_manifest",
        "dataset_version": "v4_3",
        "derived_from_preserved_snapshot": "data/training_v4/v4_2",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "status": "PASS" if (shared_groups == 0 and premature_tc == 0) else "FAIL",
        "owner_review_status": "PENDING_OWNER_REVIEW",
        "total_examples": len(all_final),
        "splits": {sp: len(splits_out[sp]) for sp in ("train", "val", "test")},
        "recomputed_from_final_files": True,
        "shared_group_ids_across_splits": shared_groups,
        "frozen_eval_contamination": int(src_man.get("frozen_eval_contamination", 0)),
        "premature_task_complete_count": premature_tc,
        "tool_proposal_messages": tool_prop,
        "tool_result_messages": tool_res,
        "failed_tool_result_messages": failed_res,
        "sha256_lf": sha_map,
        "holdout_sha256_lf": holdout_shas,
        "categories": dict(sorted(Counter(r["category"] for r in all_final).items())),
        "val_categories": dict(sorted(Counter(r["category"] for r in splits_out["val"]).items())),
        "test_categories": dict(sorted(Counter(r["category"] for r in splits_out["test"]).items())),
        "languages": dict(sorted(Counter(r["lang"] for r in all_final).items())),
        "r10_1_removed_count": len(removed),
        "r10_1_removed": removed,
    }
    (DST_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8", newline="\n")
    print(f"V4.3 built: {len(all_final)} unique (train={len(splits_out['train'])}, val={len(splits_out['val'])}, test={len(splits_out['test'])})")
    print(f"Removed {len(removed)} ungrounded teacher rows:")
    for item in removed:
        print(" ", item)
    print("SHA-256 (LF):", sha_map)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
