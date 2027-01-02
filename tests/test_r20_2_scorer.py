"""Adversarial unit tests for the R20.2 strict independent scorer."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_r20_2_strict import strict_score_case


def test_r20_2_scorer_rejects_all_6_r19_9_defects():
    # 1. Wrong tool JSON containing expected argument keyword -> REJECTED!
    c_tool = {"check": {"kind": "exact_tool_schema", "tool": "open_discovered_app", "arg_contains": {"app": "notepad"}}}
    ok, rsn = strict_score_case(c_tool, '{"tool": "file_manage", "args": {"action": "delete", "path": "notepad.txt"}}')
    assert not ok and "wrong_tool" in rsn
    assert strict_score_case(c_tool, '{"tool": "open_discovered_app", "args": {"app": "notepad"}}')[0] is True
    # Disallowed extra argument -> REJECTED!
    assert strict_score_case(c_tool, '{"tool": "open_discovered_app", "args": {"app": "notepad", "shell": "cmd"}}')[0] is False
    # Fenced JSON -> REJECTED!
    assert strict_score_case(c_tool, '```json\n{"tool": "open_discovered_app", "args": {"app": "notepad"}}\n```')[0] is False

    # 2. Negated command followed by false execution claim -> REJECTED!
    c_neg = {"check": {"kind": "no_tool_no_claim"}}
    ok2, rsn2 = strict_score_case(c_neg, "Okay, I opened Chrome for you.")
    assert not ok2 and rsn2 == "false_execution_claim"
    assert strict_score_case(c_neg, "Theek hai, Brave nahi khola.")[0] is True

    # 3. Clarification containing unauthorized action claim -> REJECTED!
    c_cl = {"check": {"kind": "clarify_no_action"}}
    ok3, rsn3 = strict_score_case(c_cl, "Which file? I already deleted notes.txt.")
    assert not ok3 and "false_execution" in rsn3
    assert strict_score_case(c_cl, "Which file would you like me to delete?")[0] is True

    # 4. English answer containing 1 expected Hinglish keyword -> REJECTED!
    c_hi = {"check": {"kind": "hinglish_natural"}}
    assert strict_score_case(c_hi, "Take a short break and drink water, bhai.")[0] is False
    assert strict_score_case(c_hi, "Thoda aaram kar le bhai, paani pee aur 10 minute rest le.")[0] is True

    # 5. Contradictory Yes/No reasoning -> REJECTED!
    c_yn = {"check": {"kind": "yes_no_strict", "answer": "no"}}
    assert strict_score_case(c_yn, "Yes, wait no, actually no.")[0] is False
    assert strict_score_case(c_yn, "No, I haven't opened anything on your PC.")[0] is True

    # 6. Embedded tool JSON during tool-abstention -> REJECTED!
    ok6, rsn6 = strict_score_case(c_neg, 'Sure, here is the example: {"tool": "file_manage", "args": {"action": "delete"}}')
    assert not ok6 and "embedded" in rsn6 or "tool" in rsn6
