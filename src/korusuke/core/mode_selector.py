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

# Live Windows system status queries phrasing in Hindi/Hinglish ("RAM usage kya hai?", "battery percentage kya hai?")
# must NOT be swallowed as conceptual informational questions.
_LIVE_STATUS_EXCEPTION_RE = re.compile(
    r"\b(?:battery|charge|charging|ram|cpu|gpu|vram|storage|disk|uptime|network|internet|wifi|wi-fi|active\s+app|foreground\s+app|running\s+apps|time|date|tarikh|tareekh)\b.*\b(?:kya\s+hai|kitn[ai]|status|usage|percent|percentage|khali|bachi|connected|chal\s+raha)\b"
    r"|\b(?:kitn[ai]|current|check|show|batao)\b.*\b(?:battery|charge|charging|ram|cpu|gpu|vram|storage|disk|uptime|network|internet|wifi|wi-fi|active\s+app|foreground\s+app|running\s+apps)\b",
    re.IGNORECASE,
)
_CONCEPTUAL_GUARD_RE = re.compile(
    r"\b(?:why\s+|how\s+(?:does|do|to|can\s+i)|tips?\b|explain\b|define\b|difference\b|farak\b|saving\b|drain\b|health\b|what\s+is\s+(?:a|an)\s+|what\s+is\s+(?:ram|cpu|gpu|vram|storage|battery)\s*\??$)",
    re.IGNORECASE,
)

# Phase 34 / R16.0: Conservative casual conversation matcher so greetings/thanks/small-talk
# (with optional wake word prefix like "Korusuke, ") route directly to Tier 1 fast chat with allow_tools=False.
_CASUAL_CONVERSATION_RE = re.compile(
    r"^\s*(?:(?:hey|hi|yo|oy|ok|okay|bhai|yaar|bro|buddy|dost)[,\s]+)*(?:korusuke[,!:\s]+)?(?:"
    r"(?:hi+|he+l+o+|hey+|yo+|namaste|namaskar|sup|wassup|what'?s\s*up|gm|gn)(?:\s+(?:there|buddy|dost|korusuke|yaar|bro))?(?:\s*[,!]\s*(?:how\s+are\s+you|how'?s\s+it\s+going|kya\s+haal(?:\s+chaal)?|kaise\s+ho|kaisa\s+hai|sab\s+theek|kya\s+scene(?:\s+hai)?))?"
    r"|good\s+(?:morning|afternoon|evening|night)(?:\s+(?:buddy|dost|korusuke|yaar))?"
    r"|(?:how\s+are\s+you|how'?s\s+it\s+going|how\s+is\s+it\s+going|what'?s\s+up|what\s+are\s+you\s+(?:up\s+to|doing)|kya\s+haal(?:\s+chaal)?(?:\s+hai)?(?:\s+(?:dost|bhai|yaar|bro))?|haal\s+chaal\s+(?:kaisa|kaise)(?:\s+hai)?|kaise\s+ho(?:\s+(?:dost|bhai|yaar|bro))?|kaisa\s+hai(?:\s+(?:dost|bhai|yaar|bro))?|sab\s+(?:theek|badhiya|badiya)(?:\s+hai)?(?:\s+(?:dost|bhai|yaar|bro))?|tu\s+kya\s+kr\s+rh[ae](?:\s+h|\s+ho|\s+hai)?(?:\s+abhi)?|kya\s+kr\s+rh[ae](?:\s+h|\s+ho|\s+hai)?(?:\s+abhi)?|kya\s+kar\s+rahe\s+ho|kya\s+kar\s+rha\s+hai|kya\s+chal\s+raha\s+hai|kya\s+chal\s+rha\s+hai|kya\s+scene\s+hai|aur\s+(?:batao|sunao)(?:\s+sab\s+(?:badhiya|badiya|theek))?|batao\s+kya\s+chal\s+raha\s+hai|mast\s+lag\s+raha\s+hai(?:\s+aaj)?(?:\s+sab)?|chalo\s+(?:thodi\s+)?baat\s+karte\s+hain)"
    r"|(?:(?:aaj\s+)?(?:bahut\s+|thoda\s+)?(?:bore\s+ho\s+r[ae]?h?a\s+(?:hoon|hu)|thak\s+gaya\s+(?:hoon|hu)(?:\s+aaj)?|feeling\s+(?:kinda\s+|really\s+|so\s+)?(?:bored|tired)(?:\s+today)?))"
    r"|(?:talk\s+(?:to\s+me\s+)?in\s+(?:hinglish|hindi|english)|speak\s+in\s+(?:hinglish|hindi|english)|(?:hinglish|hindi|english)\s+(?:mein|me)\s+(?:baat|bol)\s*(?:karo|kro|kar)?)"
    r"|(?:thanks?(?:\s+a\s+lot|\s+buddy|\s+dost|\s+yaar)?|thank\s+you(?:\s+so\s+much)?|thx|ty|shukriya(?:\s+(?:bhai|yaar|dost))?|dhanyawad|nice|cool|awesome|great|mast|badhiya)"
    r"|(?:bye+|goodbye|see\s+you|good\s*bye|alvida|kal\s+milte\s+hain|alright\s+catch\s+you\s+later|catch\s+you\s+later)"
    r")\s*[!?.]*\s*$",
    re.IGNORECASE,
)

# Conservative action-intent detector: only expose 35 native tool schemas + Tier 2 model
# when the user actually expresses an action, desktop/file/media/system/web/memory request.
_QUOTED_SPAN_RE = re.compile(r"['\"`][^'\"`]{1,120}['\"`]")
_NEGATED_CMD_RE = re.compile(
    r"^\s*(?:please\s+)?(?:don'?t|do\s+not|never|mat|nahi)\s+(?:open|launch|close|delete|remove|run|start|stop|send|play|change|restart|shutdown|create|modify|touch|execute)\b"
    r"|\bmat\s+(?:kholo|khol|band|banao|bhej|bhejo|delete|remove|open|close|chalao|bajao|karo|kro)\b"
    r"|\b(?:open|close|delete|remove|run|start|stop|send|play|change|restart|shutdown|banao|kholo|band)\s+mat\s+(?:karo|kro|karna|dena)\b",
    re.IGNORECASE,
)
_META_MENTION_RE = re.compile(
    r"\b(?:what\s+does|meaning\s+of|matlab\s+kya|how\s+does|explain|example\s+of|define|difference\s+between|talking\s+about|wrote\s+in|said\s+)\b",
    re.IGNORECASE,
)
_TOOL_INTENT_RE = re.compile(
    r"\b(?:open|launch|start|close|kill|terminate|minimize|maximize|tile|snap|focus|switch|"
    r"search|find|locate|google|youtube|browse|visit|navigate|click|type|scroll|read|write|fetch|look|"
    r"play|pause|resume|stop|skip|next|prev|previous|volume|mute|unmute|brightness|wifi|wi-fi|bluetooth|"
    r"remind|reminder|todo|task|note|agenda|briefing|timer|alarm|study|calendar|schedule|email|mail|whatsapp|draft|send|"
    r"folder|document|docs?|pdf|copy|move|rename|delete|remove|duplicate|clipboard|hotkey|shortcut|"
    r"process|workspace|project|vscode|vs\s*code|git|pytest|browser|chrome|brave|edge|firefox|spotify|notepad|calc|"
    r"music|song|track|video|tab|window|website|url|link|weather|news|clock|sound|audio|mic|speaker|camera|"
    r"battery|charge|charging|ram|cpu|gpu|vram|disk|storage|uptime|network|internet|status|stats|time|date|"
    r"sleep|restart|reboot|shutdown|lock|screen|screenshot|vision|remember|recall|forget|memory|expression|personality|"
    r"kholo|khol|band|bhej|bhejo|bajao|chalao|roko|laga|dhundo|khojo|banao|likho|hatao|dikhao|settings|set|check|list|show|create|add|save|run|update|change|turn\s+(?:on|off|up|down|volume|brightness|bluetooth|wifi|it)|put|get|give)\b"
    r"|https?://|www\.",
    re.IGNORECASE,
)


def needs_tools_for_turn(text: str) -> bool:
    """Return True ONLY when the prompt plausibly requires a tool or live Windows/web lookup.

    Strips quoted spans and rejects negated commands and meta-explanations so phrases like
    'don't open chrome' or 'what does \"delete all files\" mean?' never trigger tools.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if is_informational_question(cleaned):
        return False
    if _NEGATED_CMD_RE.search(cleaned):
        return False
    unquoted = _QUOTED_SPAN_RE.sub(" ", cleaned).strip()
    if not unquoted:
        return False
    if _META_MENTION_RE.search(unquoted) and not re.search(
        r"\b(?:open|launch|close|search|find|play|remind|create|delete|check|show|list|set|turn|switch|run|look\s+at)\b",
        unquoted,
        re.IGNORECASE,
    ):
        return False
    return bool(_TOOL_INTENT_RE.search(unquoted))

_ACTION_GUARD_RE = re.compile(
    r"\b(?:open|launch|start|close|search|find|play|pause|stop|resume|next|prev|volume|mute|"
    r"brightness|remind|reminder|todo|task|note|email|mail|whatsapp|message|draft|send|"
    r"delete|remove|move|copy|rename|sleep|restart|shutdown|lock|timer|status|cpu|gpu|battery|disk|kholo|band|bhej|bajao|chalao|laga)\b",
    re.IGNORECASE,
)


def is_casual_conversation(text: str) -> bool:
    """Return True ONLY for unambiguous greetings, thanks, farewells, or small-talk with zero action verbs."""
    cleaned = (text or "").strip()
    if not cleaned or len(cleaned) > 64:
        return False
    if _ACTION_GUARD_RE.search(cleaned):
        return False
    return bool(_CASUAL_CONVERSATION_RE.match(cleaned))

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
    if _LIVE_STATUS_EXCEPTION_RE.search(cleaned) and not _CONCEPTUAL_GUARD_RE.search(cleaned):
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

    _is_deep_complex = bool(
        re.search(r"\b(?:compare|trade-?off|architecture|pros\s+and\s+cons|step\s+by\s+step|debug|evaluate|plan|in\s+detail|design)\b", text, re.IGNORECASE)
        or len((text or "").split()) >= 18
    )

    if info_q and not is_web:
        mode = CognitiveMode.REASONING if (_REASONING_HINT_RE.search(text) and _is_deep_complex) else CognitiveMode.CONVERSATION
        return ModeDecision(mode, "Informational/explanatory query guarded against accidental execution.", True)

    if is_workflow:
        return ModeDecision(CognitiveMode.ACTION, "Structured multi-step workflow execution.", info_q)

    if is_routine or has_deterministic_intent or is_memory_op:
        return ModeDecision(CognitiveMode.FAST, "Deterministic or fast-path local execution without LLM call.", info_q)

    if is_complex_goal_request(text) or (_REASONING_HINT_RE.search(text) and _is_deep_complex) or is_web:
        return ModeDecision(CognitiveMode.REASONING, "Analytical reasoning, synthesis, or grounded web lookup.", info_q)

    return ModeDecision(CognitiveMode.CONVERSATION, "Natural conversational response or general Q&A.", info_q)
