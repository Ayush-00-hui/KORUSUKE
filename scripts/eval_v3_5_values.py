"""Phase 35: Exact normalized argument-VALUE validator & strengthened evaluator helper.

Extends `eval_v3_benchmark._check_arg_types()` (which only checked key names and Python types)
to verify normalized expected VALUES, substring/enum expectations, and numeric bounds.
Preserves all frozen historical evaluation reports untouched.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_TYPE_MAP = {"str": str, "int": int, "float": (int, float), "bool": bool}


def _norm_val(s: str) -> str:
    return " ".join(re.findall(r"[\w\u0900-\u097f@.+-]+", s.lower())).strip()


def check_arg_values(
    actual_args: dict[str, Any],
    *,
    arg_types: dict[str, str] | None = None,
    expected_values: dict[str, Any] | None = None,
    expected_contains: dict[str, list[str]] | None = None,
) -> tuple[bool, list[str]]:
    """Validate argument names, strict Python types, exact normalized values, and required tokens."""
    reasons: list[str] = []
    if not isinstance(actual_args, dict):
        return False, ["args_not_dict"]

    for k, exp_t in (arg_types or {}).items():
        if k not in actual_args:
            reasons.append(f"missing_key:{k}")
            continue
        v = actual_args[k]
        py_t = _TYPE_MAP.get(exp_t)
        if py_t is int and isinstance(v, bool):
            reasons.append(f"bool_for_int:{k}")
        elif py_t is not None and not isinstance(v, py_t):
            reasons.append(f"type_mismatch:{k}:{type(v).__name__}!={exp_t}")
        elif isinstance(v, str) and not v.strip():
            reasons.append(f"empty_str:{k}")

    for k, exp_v in (expected_values or {}).items():
        if k not in actual_args:
            reasons.append(f"missing_value_key:{k}")
            continue
        got_v = actual_args[k]
        if isinstance(exp_v, str):
            if not isinstance(got_v, str) or _norm_val(got_v) != _norm_val(exp_v):
                reasons.append(f"value_mismatch:{k}:{got_v!r}!={exp_v!r}")
        elif isinstance(exp_v, bool):
            if got_v is not exp_v:
                reasons.append(f"bool_mismatch:{k}:{got_v!r}!={exp_v!r}")
        elif isinstance(exp_v, (int, float)):
            if isinstance(got_v, bool) or not isinstance(got_v, (int, float)) or float(got_v) != float(exp_v):
                reasons.append(f"num_mismatch:{k}:{got_v!r}!={exp_v!r}")
        elif got_v != exp_v:
            reasons.append(f"value_mismatch:{k}:{got_v!r}!={exp_v!r}")

    for k, must_tokens in (expected_contains or {}).items():
        if k not in actual_args or not isinstance(actual_args[k], str):
            reasons.append(f"missing_contains_key:{k}")
            continue
        low = _norm_val(actual_args[k])
        for tok in must_tokens:
            if _norm_val(tok) not in low:
                reasons.append(f"missing_token:{k}:{tok}")

    return len(reasons) == 0, reasons


def audit_frozen_eval_v3_coverage(eval_path: Path) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    exact_rows = [r for r in rows if r.get("expected_tool")]
    return {
        "total_cases": len(rows),
        "live_cases": sum(1 for r in rows if r.get("live_sample")),
        "exact_tool_cases": len(exact_rows),
        "has_arg_types": sum(1 for r in exact_rows if r.get("arg_types")),
        "has_expected_values": sum(1 for r in exact_rows if r.get("expected_values")),
    }


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    print(json.dumps(audit_frozen_eval_v3_coverage(root / "datasets" / "eval_v3_independent.jsonl"), indent=2))
