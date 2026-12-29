"""Multi-Mode Cognitive Intelligence selector (Section 4 of MASTER_ROADMAP)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class CognitiveMode(str, Enum):
    """High-level cognitive operating modes selected per turn."""

    FAST = "fast"
    CONVERSATION = "conversation"
    REASONING = "reasoning"
    ACTION = "action"
    CLARIFICATION = "clarification"
    OFFLINE = "offline"


@dataclass(frozen=True)
class ModeDecision:
    """Result of evaluating which cognitive mode governs a user request."""

    mode: CognitiveMode
    reason: str
    is_informational_question: bool = False


_INFO_QUESTION_RE = re.compile(
    r"^\s*(?:"
    r"what\s+happens\s+if\b|"
    r"what\s+(?:does|do|is|are|was|were)\b|"
    r"why\s+(?:does|do|did|is|are|would|should)\b|"
    r"how\s+(?:does|do|did|would|could|can\s+i|to)\b|"
    r"explain\b|"
    r"compare\b|"
    r"difference\s+between\b|"
    r"pros\s+and\s+cons\b|"
    r"should\s+i\b|"
    r"is\s+it\s+(?:safe|good|better|bad|possible)\b|"
    r"kya\s+hota\s+hai\b|"
    r"samjhao\b|"
    r"batao\s+ki\b"
    r")|"
    r"(?:\b(?:difference\s+bata|farak\s+(?:kya|bata)|tips?\s+bata|kyun\s+\w+|kya\s+hota\b|samjha(?:\s+de|\s+do)?\b|kya\s+hai\b)\b)|"
    r"(?:क्या|क्यों|कैसे|अंतर|किसे|समझाओ|टिप\s*दो)",
    re.IGNORECASE,
)

# Informational factual lookups still answered deterministically offline when explicit
_ALLOWED_INFO_FAST_RE = re.compile(
    r"^\s*(?:what(?:'s| is)?\s+(?:the\s+)?(?:current\s+)?time(?:\s+(?:right\s+)?now)?|what\s+time\s+is\s+it(?:\s+(?:right\s+)?now)?|what\s+(?:is\s+)?(?:today'?s|the)\s+date|what\s+do\s+i\s+have\s+to\s+do\s+today)\s*\??\s*$",
    re.IGNORECASE,
)

_REASONING_HINT_RE = re.compile(
    r"\b(?:analyze|analyse|compare|trade-?off|architecture|design|pros\s+and\s+cons|step\s+by\s+step|"
    r"debug|why\s+does|how\s+does|explain\s+in\s+detail|summarize|difference\s+between|evaluate|plan)\b",
    re.IGNORECASE,
)

_COMPOUND_ACTION_RE = re.compile(
    r"\b(?:find|open|prepare|draft|summarize|remind|add|create|start|play|tile|search|check)\b",
    re.IGNORECASE,
)


def is_informational_question(text: str) -> bool:
    """Return True when the user is asking an explanatory/hypothetical question rather than issuing a command.

    Crucially ensures queries like 'What happens if I shut down my laptop?' NEVER trigger system shutdown.
    """
    cleaned = text.strip()
    if not cleaned:
        return False
    if _ALLOWED_INFO_FAST_RE.search(cleaned):
        return False
    return bool(_INFO_QUESTION_RE.search(cleaned))


def is_complex_goal_request(text: str) -> bool:
    """Heuristic detecting multi-step natural-language tasks best handled by stateful GoalPlanner."""
    low = text.strip().lower()
    if not low or is_informational_question(low):
        return False
    clauses = re.split(r"\b(?:and\s+then|then|after\s+that|and)\b|,", low)
    if len(clauses) < 2:
        return False
    action_hits = sum(1 for c in clauses if _COMPOUND_ACTION_RE.search(c))
    return action_hits >= 2


def select_cognitive_mode(
    text: str,
    *,
    is_routine: bool = False,
    is_memory_op: bool = False,
    has_deterministic_intent: bool = False,
    needs_clarification: bool = False,
    is_workflow: bool = False,
    is_web: bool = False,
    provider_available: bool = True,
) -> ModeDecision:
    """Select the optimal CognitiveMode for the current user input."""
    info_q = is_informational_question(text)

    if needs_clarification:
        return ModeDecision(CognitiveMode.CLARIFICATION, "Missing required information or ambiguous target.", info_q)

    if not provider_available and not (is_routine or is_memory_op or has_deterministic_intent or is_workflow):
        return ModeDecision(CognitiveMode.OFFLINE, "LLM provider unavailable; running offline capabilities.", info_q)

    if info_q and not is_web:
        mode = CognitiveMode.REASONING if _REASONING_HINT_RE.search(text) else CognitiveMode.CONVERSATION
        return ModeDecision(mode, "Informational/explanatory query guarded against accidental execution.", True)

    if is_workflow:
        return ModeDecision(CognitiveMode.ACTION, "Structured multi-step workflow execution.", info_q)

    if is_routine or has_deterministic_intent or is_memory_op:
        return ModeDecision(CognitiveMode.FAST, "Deterministic or fast-path local execution without LLM call.", info_q)

    if is_complex_goal_request(text) or _REASONING_HINT_RE.search(text) or is_web:
        return ModeDecision(CognitiveMode.REASONING, "Analytical reasoning, synthesis, or grounded web lookup.", info_q)

    return ModeDecision(CognitiveMode.CONVERSATION, "Natural conversational response or general Q&A.", info_q)
