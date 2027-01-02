"""Experience-Based Improvement & Feedback Manager (Section 12 of MASTER_ROADMAP)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from korusuke.memory import MemoryManager

_PREFER_SHORT_RE = re.compile(
    r"\b(?:i\s+prefer\s+(?:shorter|concise|brief)\s+answers?|be\s+(?:more\s+)?concise|keep\s+answers?\s+short|"
    r"itna\s+lamba\s+(?:jawab|reply|answer)\s+mat\s+(?:diya\s+karo|do|dena))\b",
    re.IGNORECASE,
)
_PREFER_DETAIL_RE = re.compile(r"\b(?:i\s+prefer\s+detailed\s+answers?|give\s+more\s+detail)\b", re.IGNORECASE)
_PERSIST_LANG_RE = re.compile(
    r"\b(?:aage\s+se|from\s+now\s+on|always)\b.*\b(hinglish|hindi|english)\b",
    re.IGNORECASE,
)
_FACTUAL_UPDATE_RE = re.compile(
    r"\b(?:mera\s+main\s+project\s+change\s+ho\s+gaya\s+hai|my\s+main\s+project\s+changed)\b",
    re.IGNORECASE,
)
_TASK_CORRECTION_RE = re.compile(
    r"\b(?:nahi[,\s]+mera\s+matlab\s+.+(?:\s+tha)?|no[,\s]+i\s+meant\s+.+|"
    r"maine\s+bola\s+tha\s+.+|pehle\s+wala\s+tareeka\s+galat\s+tha)\b",
    re.IGNORECASE,
)
_PREFER_BROWSER_RE = re.compile(
    r"\b(?:next\s+time|aage\s+se|hamesha|always)\s+(brave|chrome|edge|msedge|firefox)\s+(?:use|kholna|karna|chala)\b",
    re.IGNORECASE,
)
_WORKFLOW_SAVE_HINT_RE = re.compile(
    r"\b(?:ye\s+wala\s+workflow\s+yaad\s+rakhna|save\s+this\s+workflow|remember\s+this\s+workflow)\b",
    re.IGNORECASE,
)
_STYLE_REJECT_RE = re.compile(
    r"\b(?:is\s+tarah\s+ka\s+reply\s+mat\s+dena|aise\s+reply\s+mat\s+karna|don'?t\s+respond\s+like\s+this(?:\s+next\s+time)?)\b",
    re.IGNORECASE,
)
_TEMP_INSTR_RE = re.compile(
    r"\b(?:just\s+for\s+this\s+turn|is\s+baar\s+sirf|only\s+this\s+time)\b",
    re.IGNORECASE,
)
_WRONG_ANSWER_RE = re.compile(
    r"\b(?:that\s+answer\s+was\s+wrong|you\s+were\s+wrong|that'?s\s+incorrect|"
    r"don'?t\s+respond\s+like\s+this(?:\s+next\s+time)?|"
    r"ye\s+galat\s+(?:hai|tha)|galat\s+(?:reply|jawab|answer)|"
    r"pehle\s+wala\s+tareeka\s+galat\s+tha|"
    r"aisa\s+mat\s+(?:bolo|batao|karo)|sahi\s+se\s+samjho|wrong\s+reply)\b",
    re.IGNORECASE,
)


def classify_correction_intent(text: str) -> str:
    """Distinguish temporary instructions, persistent preferences, factual/task corrections, remember/forget."""
    t = (text or "").strip()
    low = t.lower()
    if not t:
        return "none"
    if _TEMP_INSTR_RE.search(t):
        return "temporary_instruction"
    if re.search(r"^\s*forget\b|\bbhool\s+jao\b", low):
        return "explicit_forget"
    if re.search(r"\b(?:remember|yaad\s+rakh)\b", low):
        return "explicit_remember"
    if _PERSIST_LANG_RE.search(t) or _PREFER_SHORT_RE.search(t) or _PREFER_DETAIL_RE.search(t):
        return "persistent_preference"
    if _FACTUAL_UPDATE_RE.search(t):
        return "factual_correction"
    if _TASK_CORRECTION_RE.search(t) or _WRONG_ANSWER_RE.search(t):
        return "task_correction"
    return "none"


def classify_failure(
    reason: str = "",
    *,
    status: str = "",
    route: str = "",
) -> str:
    """Classify execution failures into 11 structured categories for routing & future feedback."""
    blob = f"{reason} {status} {route}".lower()
    if "stt" in blob or "transcription" in blob or "low speech confidence" in blob:
        return "stt_error"
    if "permission" in blob or "rejected" in blob or "blocked" in blob or "consent" in blob:
        return "permission_denied"
    if "timeout" in blob or "timed out" in blob:
        return "timeout"
    if "unavailable" in blob or "model" in blob and ("offline" in blob or "missing" in blob or "not installed" in blob):
        return "unavailable_model"
    if "not found" in blob and ("app" in blob or "window" in blob or "executable" in blob):
        return "missing_app"
    if "unverified" in blob:
        return "unverified_execution"
    if "argument" in blob or "invalid arg" in blob or "schema" in blob:
        return "incorrect_args"
    if "wrong tool" in blob or "extra tool" in blob or "incorrect tool" in blob:
        return "incorrect_tool"
    if "preference" in blob or "language" in blob:
        return "incorrect_preference"
    if "context" in blob or "clarif" in blob:
        return "lost_context"
    return "incorrect_intent"
_WHEN_I_SAY_RE = re.compile(
    r"^\s*when\s+i\s+say\s+['\"]?([a-zA-Z0-9_ -]{2,36})['\"]?\s*,\s*(.+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FeedbackHandlingResult:
    handled: bool
    reply: str
    kind: str = ""  # "preference" | "correction" | "workflow_rule"


class FeedbackManager:
    """Learns explicit user preferences, trigger workflows, and opt-in evaluation samples safely.

    Never auto-trains weights, never modifies source code, and never creates arbitrary shell tools.
    """

    def __init__(self, memory: MemoryManager, opt_in_dataset: bool = False) -> None:
        self.memory = memory
        self.opt_in_dataset = opt_in_dataset

    def handle_user_feedback(
        self,
        text: str,
        *,
        last_user_request: str = "",
        last_model_response: str = "",
        last_tools: list[str] | None = None,
    ) -> FeedbackHandlingResult:
        cleaned = text.strip()
        if not cleaned:
            return FeedbackHandlingResult(False, "")

        # 1. Explicit style preference: "I prefer shorter answers"
        if _PREFER_SHORT_RE.search(cleaned):
            self.memory.set_preference("response_style", "concise", source="user_feedback")
            self.memory.record_feedback_sample(
                user_request=last_user_request or cleaned,
                model_response=last_model_response,
                selected_tools=last_tools,
                user_correction=cleaned,
                expected_behavior="Prefer concise, shorter answers.",
                opted_in=self.opt_in_dataset,
            )
            return FeedbackHandlingResult(
                True,
                "Got it — I've saved your preference for concise, shorter answers.",
                kind="preference",
            )

        if _PREFER_DETAIL_RE.search(cleaned):
            self.memory.set_preference("response_style", "detailed", source="user_feedback")
            self.memory.record_feedback_sample(
                user_request=last_user_request or cleaned,
                model_response=last_model_response,
                selected_tools=last_tools,
                user_correction=cleaned,
                expected_behavior="Prefer detailed answers.",
                opted_in=self.opt_in_dataset,
            )
            return FeedbackHandlingResult(
                True,
                "Understood — I've saved your preference for more detailed answers.",
                kind="preference",
            )

        # 2. Procedural trigger rule: "When I say study mode, open my notes and start a timer."
        m_rule = _WHEN_I_SAY_RE.match(cleaned)
        if m_rule:
            trigger = m_rule.group(1).strip().lower()
            raw_actions = m_rule.group(2).strip(" .")
            steps = [s.strip() for s in re.split(r"\b(?:and\s+then|then|and)\b|;", raw_actions, flags=re.IGNORECASE) if s.strip()]
            if steps:
                routine_name = re.sub(r"[^a-z0-9_]+", "_", trigger).strip("_") or "custom_mode"
                self.memory.save_routine(routine_name, steps=steps, trigger_phrase=trigger)
                self.memory.record_feedback_sample(
                    user_request=cleaned,
                    model_response="",
                    user_correction="",
                    expected_behavior=f"Trigger '{trigger}' -> steps {steps}",
                    opted_in=self.opt_in_dataset,
                )
                return FeedbackHandlingResult(
                    True,
                    f"Saved workflow trigger '{trigger}': " + " -> ".join(steps),
                    kind="workflow_rule",
                )

        # 2.5 R18.8: Explicit persistent browser preference ("Next time Brave use karna.")
        m_brw = _PREFER_BROWSER_RE.search(cleaned)
        if m_brw:
            brw = m_brw.group(1).strip().lower()
            if brw == "edge":
                brw = "msedge"
            self.memory.set_preference("default_browser", brw, source="user_feedback")
            self.memory.record_feedback_sample(
                user_request=last_user_request or cleaned,
                model_response=last_model_response,
                selected_tools=last_tools,
                user_correction=cleaned,
                expected_behavior=f"Prefer browser '{brw}' by default.",
                opted_in=self.opt_in_dataset,
            )
            return FeedbackHandlingResult(
                True,
                f"Noted — I've saved '{brw}' as your preferred browser for future requests.",
                kind="preference",
            )

        # 2.6 R18.8: Workflow candidate flagged by owner ("Ye wala workflow yaad rakhna.")
        #     Leave explicit "save this workflow as <name>" to ProceduralSkillStore!
        if _WORKFLOW_SAVE_HINT_RE.search(cleaned) and not re.search(r"\b(?:as|naam\s+se)\s+\S", cleaned, re.IGNORECASE):
            self.memory.record_feedback_sample(
                user_request=last_user_request or cleaned,
                model_response=last_model_response,
                selected_tools=last_tools,
                verified_outcome="awaiting_owner_approval",
                user_correction=cleaned,
                expected_behavior="Save candidate workflow in unapproved state awaiting owner review.",
                opted_in=self.opt_in_dataset,
            )
            return FeedbackHandlingResult(
                True,
                "Noted as a candidate workflow — it stays unapproved until you review and approve it.",
                kind="workflow_candidate",
            )

        # 3. Negative correction / style rejection ("That answer was wrong" / "Is tarah ka reply mat dena.")
        if _WRONG_ANSWER_RE.search(cleaned) or _STYLE_REJECT_RE.search(cleaned) or _TASK_CORRECTION_RE.search(cleaned):
            self.memory.record_feedback_sample(
                user_request=last_user_request or cleaned,
                model_response=last_model_response,
                selected_tools=last_tools,
                verified_outcome="user_flagged_incorrect",
                user_correction=cleaned,
                expected_behavior="Revise response accuracy/tone based on user feedback.",
                opted_in=self.opt_in_dataset,
            )
            self.memory.save_memory_item(
                category="episodic",
                key="last_feedback_correction",
                value=cleaned[:240],
                source="user_feedback",
                provenance="correction",
                confidence=1.0,
                verified=True,
            )
            return FeedbackHandlingResult(
                True,
                "Thank you for correcting me — I've logged that feedback so it informs future answers and evaluation.",
                kind="correction",
            )

        return FeedbackHandlingResult(False, "")
