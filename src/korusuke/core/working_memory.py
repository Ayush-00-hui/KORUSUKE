"""Structured conversation Working Memory & coreference resolution (Section 8 of MASTER_ROADMAP)."""

from __future__ import annotations

import json
from pathlib import Path
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from korusuke.models import TaskResult, TurnResult

_HINGLISH_MARKERS = frozenset(
    {
        "kya", "kr", "kar", "rhe", "rahe", "rha", "raha", "hai", "hain", "ho", "hoon", "hu",
        "bhai", "yaar", "dost", "mera", "meri", "mere", "tum", "aap", "mujhe", "mujhse", "hum",
        "nhi", "nahi", "nahin", "haan", "ha", "kholo", "khol", "band", "bata", "batao", "karo",
        "kro", "chalao", "bajao", "laga", "wala", "wali", "wahi", "usme", "isme", "aur", "phir",
        "abhi", "kal", "aaj", "kab", "kaise", "kaisa", "kaisi", "kyun", "kahan", "kitna", "kitni",
        "thoda", "zyada", "bahut", "theek", "accha", "acha", "chal", "chalta", "dekh", "dikha",
        "sun", "suno", "bhej", "dusra", "doosra", "jahan", "chhoda", "chhod", "rehne", "karna",
        "milega", "samajh", "samjhao", "galat", "sahi", "ab", "aage", "se", "mat", "dena",
        "bolna", "baat", "jawab", "bachi", "jagah", "khali", "khula", "khule", "kaunsa", "konsa",
        "kaunsi", "baja", "baje", "tarikh", "tareekh", "sirf", "baar", "iska", "isko",
        "kuch", "sab", "badhiya", "badiya", "mast", "thak", "bore", "neend", "bhook",
    }
)


def detect_language_hint(text: str) -> str:
    """Fast deterministic turn-language detector returning 'hi', 'hinglish', 'en', or 'auto'."""
    cleaned = (text or "").strip()
    if not cleaned:
        return "auto"
    if re.search(r"[\u0900-\u097F]", cleaned):
        return "hi"
    tokens = re.findall(r"[a-zA-Z]+", cleaned.lower())
    if not tokens:
        return "auto"
    hi_hits = sum(1 for t in tokens if t in _HINGLISH_MARKERS)
    if hi_hits >= 2 or (hi_hits == 1 and len(tokens) <= 5):
        return "hinglish"
    return "en"


_USME_SEARCH_RE = re.compile(
    r"^\s*(?:usme|isme|same\s+me(?:in)?|us\s+me(?:in)?)\s+(?:search(?:\s+karo|\s+kro)?\s+)?(.+?)(?:\s+(?:search|dhundo)(?:\s+karo|\s+kro)?)?\s*[.?!]*$",
    re.IGNORECASE,
)
_WAHI_WALA_RE = re.compile(r"\b(?:wahi\s+wala|woh\s+wala|wohi\s+wala|same\s+one)\b", re.IGNORECASE)
_CONTINUE_RE = re.compile(
    r"^\s*(?:jahan\s+se\s+(?:chhoda|choda)\s+tha\s+(?:wahi\s+se\s+)?continue(?:\s+karo|\s+kro)?|continue\s+from\s+where\s+(?:we|i)\s+left\s+off|continue(?:\s+the\s+last\s+task|\s+karo)?|wahi\s+se\s+continue(?:\s+karo)?)\s*[.?!]*$",
    re.IGNORECASE,
)
_BHAI_OPEN_RE = re.compile(r"^\s*(?:bhai|yaar|bro|buddy)\s+(?:ye|yeh|iska|isko)\s+kholo\s+(.+)$", re.IGNORECASE)
_ALT_CHOICE_RE = re.compile(r"^\s*(?:nahi|nope|no)\s*,?\s*(?:dusra|doosra|other|second|alag)\s+wala\s*[.?!]*$", re.IGNORECASE)

_BROWSER_NAMES = frozenset({"chrome", "msedge", "edge", "firefox", "brave", "browser", "google chrome"})

_SEARCH_IN_IT_RE = re.compile(
    r"^\s*(?:now\s+)?search\s+(?:for\s+)?(.+?)\s+in\s+(?:it|that|this)\s*[.?!]*$",
    re.IGNORECASE,
)
_WINDOW_IT_RE = re.compile(
    r"^\s*(close|minimize|maximize|switch\s+to)\s+(?:it|that|this(?:\s+app|\s+window)?)\s*[.?!]*$",
    re.IGNORECASE,
)
_FIRST_RESULT_RE = re.compile(
    r"^\s*open\s+(?:the\s+)?(?:first|1st)(?:\s+relevant)?\s+(?:result|link|page|site)\s*[.?!]*$",
    re.IGNORECASE,
)
_SUMMARIZE_IT_RE = re.compile(
    r"^\s*summarize\s+(?:that|it|this(?:\s+file|\s+document|\s+page|\s+info(?:rmation)?)?)\s*[.?!]*$",
    re.IGNORECASE,
)
_SAVE_THIS_RE = re.compile(
    r"^\s*save\s+(?:this|that)\s+(?:information|info|summary|fact|note)\s*(?:as\s+([a-zA-Z0-9_ -]{2,32}))?\s*[.?!]*$",
    re.IGNORECASE,
)
_PREVIOUS_TASK_RE = re.compile(r"\b(?:the\s+)?(?:previous|last)\s+task\b", re.IGNORECASE)

_NEXT_ONE_RE = re.compile(
    r"^\s*(?:play\s+(?:the\s+)?next\s+(?:one|song|track)|next\s+one|skip\s+(?:this|the)\s+(?:one|song|track))\s*[.?!]*$",
    re.IGNORECASE,
)
_PREV_ONE_RE = re.compile(
    r"^\s*(?:play\s+(?:the\s+)?(?:previous|last)\s+(?:one|song|track)|previous\s+one)\s*[.?!]*$",
    re.IGNORECASE,
)
_RECENT_BROWSER_WIN_RE = re.compile(
    r"^\s*(?:please\s+)?(close|minimize|maximize|focus|switch\s+to)\s+(?:the\s+)?browser(?:\s+window)?(?:\s+(?:you\s+(?:just\s+)?opened(?:\s+earlier)?|i\s+(?:just\s+)?opened(?:\s+earlier)?|that\s+is\s+open))?\s*[.?!]*$",
    re.IGNORECASE,
)
_SAME_TAB_SEARCH_RE = re.compile(
    r"^\s*(?:now\s+)?search(?:\s+for)?\s+(.+?)\s+in\s+(?:the\s+)?same\s+(?:tab|browser|window)\s*[.?!]*$",
    re.IGNORECASE,
)
_CORRECTION_PREFIX_RE = re.compile(
    r"^\s*(?:nahi|nope|no|actually|sorry|wait)\s*[,:]\s*(.+)$",
    re.IGNORECASE,
)
_VAGUE_SEARCH_TERMS = frozenset({"something else", "anything else", "something", "another topic", "something new", "kuch aur"})

_NEW_SUBJECT_CMD_RE = re.compile(
    r"^\s*(?:/|what(?:'s| is)\b|why\s|how\s|when\s|where\s|who\s|explain\s|open\s|launch\s|close\s|minimize\s|"
    r"maximize\s|play\s|stop\s|pause\s|remind\s|add\s|show\s|list\s|find\s|search\s|set\s|remember\s|forget\s)",
    re.IGNORECASE,
)


@dataclass
class OpenClarification:
    clarification_id: str
    kind: str
    question: str
    task_id: str | None = None
    slots: dict[str, str] = field(default_factory=dict)
    created_at: float = field(default_factory=time.monotonic)


@dataclass
class ActiveConversationState:
    """Persistent, session-scoped structured conversation state (Phase R1)."""

    current_goal: str = ""
    detected_intent: str = ""
    pending_clarification: dict[str, Any] | None = None
    collected_args: dict[str, Any] = field(default_factory=dict)
    referenced_apps: list[str] = field(default_factory=list)
    referenced_entities: dict[str, str] = field(default_factory=dict)
    completed_steps: list[str] = field(default_factory=list)
    remaining_steps: list[str] = field(default_factory=list)
    verified_results: list[dict[str, Any]] = field(default_factory=list)
    preferred_language: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_goal": self.current_goal,
            "detected_intent": self.detected_intent,
            "pending_clarification": self.pending_clarification,
            "collected_args": dict(self.collected_args),
            "referenced_apps": list(self.referenced_apps),
            "referenced_entities": dict(self.referenced_entities),
            "completed_steps": list(self.completed_steps),
            "remaining_steps": list(self.remaining_steps),
            "verified_results": list(self.verified_results),
            "preferred_language": self.preferred_language,
        }


@dataclass
class DesktopWorldState:
    """Short-lived, TTL-bounded desktop world model (Phase R16.6 / R18.7)."""

    foreground_app: str = ""
    foreground_title: str = ""
    window_hwnd: int = 0
    open_windows: list[str] = field(default_factory=list)
    recent_apps: list[str] = field(default_factory=list)
    active_browser_tab: dict[str, str] = field(default_factory=dict)
    active_document: dict[str, str] = field(default_factory=dict)
    active_control: dict[str, str] = field(default_factory=dict)
    last_action: str = ""
    pending_task: str = ""
    pending_clarification: str = ""
    expected_next_observation: str = ""
    observation_confidence: float = 0.0
    session_owner: str = "owner"
    permission_profile: str = "standard"
    observed_at: float = 0.0
    ttl_seconds: float = 30.0

    def is_stale(self, now: float | None = None) -> bool:
        if self.observed_at <= 0.0:
            return True
        cur = time.monotonic() if now is None else float(now)
        return (cur - self.observed_at) > max(1.0, self.ttl_seconds)

    def invalidate_on_focus_change(self, new_app: str, new_hwnd: int = 0, new_title: str = "") -> bool:
        """Invalidate dependent tab/control/document observations on app, HWND, or browser-title change."""
        na = (new_app or "").strip().lower()
        cur_app = self.foreground_app.strip().lower()
        app_changed = bool(na and cur_app and na != cur_app)
        hwnd_changed = bool(new_hwnd > 0 and self.window_hwnd > 0 and int(new_hwnd) != self.window_hwnd)
        title_changed = bool(new_title and self.foreground_title and new_title.strip() != self.foreground_title.strip())
        if app_changed or hwnd_changed:
            self.active_control.clear()
            self.active_document.clear()
            self.active_browser_tab.clear()
            self.observation_confidence = 0.0
            self.observed_at = 0.0
            return True
        if title_changed:
            # R19.4 fix: same HWND with changed browser title MUST invalidate stale active tab & control!
            self.active_control.clear()
            self.active_browser_tab.clear()
            return True
        return False

    def invalidate_on_restart(self, *, clear_owner_history: bool = False) -> None:
        self.foreground_app = ""
        self.foreground_title = ""
        self.window_hwnd = 0
        self.open_windows.clear()
        self.active_browser_tab.clear()
        self.active_document.clear()
        self.active_control.clear()
        self.expected_next_observation = ""
        self.observation_confidence = 0.0
        self.observed_at = 0.0
        if clear_owner_history:
            # R19.4 fix: wipe ALL owner desktop history & pending tasks on session switch!
            self.recent_apps.clear()
            self.pending_task = ""
            self.pending_clarification = ""
            self.last_action = ""

    def refresh(
        self,
        *,
        foreground_app: str = "",
        foreground_title: str = "",
        window_hwnd: int = 0,
        open_windows: list[str] | None = None,
        active_browser_tab: dict[str, str] | None = None,
        active_document: dict[str, str] | None = None,
        active_control: dict[str, str] | None = None,
        last_action: str = "",
        pending_task: str = "",
        pending_clarification: str = "",
        expected_next_observation: str = "",
        observation_confidence: float | None = None,
        session_owner: str = "",
        permission_profile: str = "",
    ) -> None:
        # 1. Session switch -> wipe ALL owner state including pending_task, pending_clarification, recent_apps!
        if session_owner and self.session_owner and session_owner.strip().lower() != self.session_owner.strip().lower():
            self.invalidate_on_restart(clear_owner_history=True)
            self.session_owner = session_owner.strip().lower()
        else:
            # 2. Focus / HWND / same-HWND title change -> invalidate dependent refs cleanly!
            self.invalidate_on_focus_change(foreground_app, window_hwnd, foreground_title)

        has_live_obs = False
        if foreground_app:
            self.foreground_app = foreground_app
            low_a = foreground_app.strip().lower()
            self.recent_apps = [low_a] + [a for a in self.recent_apps if a != low_a]
            self.recent_apps = self.recent_apps[:8]
            has_live_obs = True
        if foreground_title:
            self.foreground_title = foreground_title
            has_live_obs = True
        if window_hwnd > 0:
            self.window_hwnd = int(window_hwnd)
            has_live_obs = True
        if open_windows is not None:
            self.open_windows = list(open_windows[:16])
            has_live_obs = True
        if active_browser_tab is not None:
            self.active_browser_tab = dict(active_browser_tab)
            has_live_obs = True
        if active_document is not None:
            self.active_document = dict(active_document)
            has_live_obs = True
        if active_control is not None:
            self.active_control = dict(active_control)
            has_live_obs = True
        if last_action:
            self.last_action = last_action
        if pending_task:
            self.pending_task = pending_task
        if pending_clarification:
            self.pending_clarification = pending_clarification
        if expected_next_observation:
            self.expected_next_observation = expected_next_observation
        if observation_confidence is not None:
            self.observation_confidence = max(0.0, min(1.0, float(observation_confidence)))
        if session_owner:
            self.session_owner = session_owner.strip().lower()
        if permission_profile:
            self.permission_profile = permission_profile
        # R19.4 fix: ONLY advance observation timestamp when actual live observation fields arrived!
        if has_live_obs:
            self.observed_at = time.monotonic()

    def clear_if_stale(self) -> bool:
        if self.is_stale():
            self.invalidate_on_restart()
            return True
        return False

    def snapshot(self) -> dict[str, Any]:
        stale = self.is_stale()
        return {
            "stale": stale,
            "foreground_app": "" if stale else self.foreground_app,
            "foreground_title": "" if stale else self.foreground_title,
            "window_hwnd": 0 if stale else self.window_hwnd,
            "open_windows": [] if stale else list(self.open_windows),
            "recent_apps": list(self.recent_apps),
            "active_browser_tab": {} if stale else dict(self.active_browser_tab),
            "active_document": {} if stale else dict(self.active_document),
            "active_control": {} if stale else dict(self.active_control),
            "last_action": self.last_action,
            "pending_task": self.pending_task,
            "pending_clarification": self.pending_clarification,
            "expected_next_observation": "" if stale else self.expected_next_observation,
            "observation_confidence": 0.0 if stale else self.observation_confidence,
            "session_owner": self.session_owner,
            "permission_profile": self.permission_profile,
        }


class WorkingMemory:
    """Thread-safe short-term working memory tracking entities, references, and active task state."""

    def __init__(self, state_path: str | Path | None = None, session_id: str = "owner") -> None:
        self._lock = threading.RLock()
        self._base_state_dir: Path | None = Path(state_path).parent if state_path else None
        self._state_path: Path | None = Path(state_path) if state_path else None
        self.active_session_id: str = (session_id or "owner").strip().lower()
        self.world_state: DesktopWorldState = DesktopWorldState()
        self.current_topic: str = ""
        self.current_goal: str = ""
        self.detected_intent: str = ""
        self.collected_args: dict[str, Any] = {}
        self.referenced_apps: deque[str] = deque(maxlen=6)
        self.referenced_entities: dict[str, str] = {}
        self.referenced_documents: deque[dict[str, str]] = deque(maxlen=8)
        self.active_task_id: str | None = None
        self.completed_steps: list[str] = []
        self.remaining_steps: list[str] = []
        self.pending_plan_steps: list[dict[str, Any]] = []
        self.verified_results: deque[dict[str, Any]] = deque(maxlen=12)
        self.preferred_language: str = "auto"
        self.previous_tool_results: deque[dict[str, Any]] = deque(maxlen=12)
        self.last_web_hits: list[dict[str, str]] = []
        self.last_assistant_reply: str = ""
        self.last_summary: str = ""
        self.open_clarifications: dict[str, OpenClarification] = {}
        self.pending_confirmations: list[str] = []
        self.last_browser: str | None = None
        self.active_tabs: deque[dict[str, str]] = deque(maxlen=8)
        self.last_media_app: str | None = None
        self.last_completed_task: str = ""
        self.user_corrections: deque[dict[str, str]] = deque(maxlen=6)
        if self._state_path is not None:
            self.load_session_state(self._state_path)

    def clear(self) -> None:
        with self._lock:
            self.current_topic = ""
            self.current_goal = ""
            self.detected_intent = ""
            self.collected_args.clear()
            self.referenced_apps.clear()
            self.referenced_entities.clear()
            self.referenced_documents.clear()
            self.active_task_id = None
            self.world_state.invalidate_on_restart(clear_owner_history=True)
            self.world_state.session_owner = self.active_session_id
            self.completed_steps.clear()
            self.remaining_steps.clear()
            self.pending_plan_steps.clear()
            self.verified_results.clear()
            self.preferred_language = "auto"
            self.previous_tool_results.clear()
            self.last_web_hits.clear()
            self.last_assistant_reply = ""
            self.last_summary = ""
            self.open_clarifications.clear()
            self.pending_confirmations.clear()
            self.last_browser = None
            self.active_tabs.clear()
            self.last_media_app = None
            self.last_completed_task = ""
            self.user_corrections.clear()
            self.world_state = DesktopWorldState()
            if self._state_path is not None and self._state_path.is_file():
                try:
                    self._state_path.unlink()
                except OSError:
                    pass

    def switch_session(self, session_id: str) -> None:
        """Isolate working memory, pending clarifications, and language state per authenticated user."""
        new_sid = re.sub(r"[^a-z0-9_-]", "_", (session_id or "guest").strip().lower()) or "guest"
        with self._lock:
            if new_sid == self.active_session_id:
                return
            if self._state_path is not None:
                self._auto_persist()
            self.active_session_id = new_sid
            self.current_topic = ""
            self.current_goal = ""
            self.detected_intent = ""
            self.collected_args.clear()
            self.referenced_apps.clear()
            self.referenced_entities.clear()
            self.referenced_documents.clear()
            self.active_task_id = None
            self.world_state.invalidate_on_restart(clear_owner_history=True)
            self.world_state.session_owner = self.active_session_id
            self.completed_steps.clear()
            self.remaining_steps.clear()
            self.pending_plan_steps.clear()
            self.verified_results.clear()
            self.preferred_language = "auto"
            self.previous_tool_results.clear()
            self.last_web_hits.clear()
            self.last_assistant_reply = ""
            self.last_summary = ""
            self.open_clarifications.clear()
            self.pending_confirmations.clear()
            self.last_browser = None
            self.active_tabs.clear()
            self.last_media_app = None
            self.last_completed_task = ""
            self.user_corrections.clear()
            self.world_state = DesktopWorldState()
            if self._base_state_dir is not None:
                self._state_path = self._base_state_dir / f"session_state_{new_sid}.json"
                if self._state_path.is_file():
                    self.load_session_state(self._state_path)

    def set_preferred_language(self, lang: str) -> str:
        norm = (lang or "auto").strip().lower()
        if norm not in {"auto", "en", "hinglish", "hi"}:
            norm = "auto"
        with self._lock:
            self.preferred_language = norm
            self._auto_persist()
        return norm

    def set_intent(
        self,
        intent: str,
        *,
        goal: str = "",
        collected_args: dict[str, Any] | None = None,
        remaining_steps: list[str] | None = None,
    ) -> None:
        with self._lock:
            self.detected_intent = (intent or "").strip()
            if goal:
                self.current_goal = goal.strip()
            if collected_args is not None:
                self.collected_args.update(collected_args)
            if remaining_steps is not None:
                self.remaining_steps = [str(s) for s in remaining_steps[:12]]
            self._auto_persist()

    def record_step_outcome(self, step_id: str, tool: str, *, verified: bool, summary: str) -> None:
        with self._lock:
            label = f"{step_id}:{tool}"
            if verified and label not in self.completed_steps:
                self.completed_steps.append(label)
                if label in self.remaining_steps:
                    self.remaining_steps.remove(label)
                if step_id in self.remaining_steps:
                    self.remaining_steps.remove(step_id)
            self.verified_results.append(
                {"step_id": step_id, "tool": tool, "verified": bool(verified), "summary": summary[:220]}
            )
            self._auto_persist()

    def snapshot_state(self) -> ActiveConversationState:
        with self._lock:
            pending_dict: dict[str, Any] | None = None
            if self.open_clarifications:
                latest = next(reversed(self.open_clarifications.values()))
                pending_dict = {
                    "clarification_id": latest.clarification_id,
                    "kind": latest.kind,
                    "question": latest.question,
                    "task_id": latest.task_id,
                    "slots": dict(latest.slots),
                    "created_at": latest.created_at,
                }
            return ActiveConversationState(
                current_goal=self.current_goal,
                detected_intent=self.detected_intent,
                pending_clarification=pending_dict,
                collected_args=dict(self.collected_args),
                referenced_apps=list(self.referenced_apps),
                referenced_entities=dict(self.referenced_entities),
                completed_steps=list(self.completed_steps),
                remaining_steps=list(self.remaining_steps),
                verified_results=list(self.verified_results),
                preferred_language=self.preferred_language,
            )

    def _auto_persist(self) -> None:
        if self._state_path is not None:
            try:
                self.save_session_state(self._state_path)
            except Exception:
                pass

    def save_session_state(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = self.snapshot_state().to_dict()
            payload["last_browser"] = self.last_browser
            payload["last_media_app"] = self.last_media_app
            payload["current_topic"] = self.current_topic
            payload["pending_plan_steps"] = list(self.pending_plan_steps)
            payload["active_session_id"] = self.active_session_id
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)

    def load_session_state(self, path: str | Path) -> bool:
        p = Path(path)
        if not p.is_file():
            return False
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return False
        except Exception:
            return False
        with self._lock:
            self.current_goal = str(data.get("current_goal") or "")
            self.detected_intent = str(data.get("detected_intent") or "")
            self.current_topic = str(data.get("current_topic") or "")
            self.preferred_language = str(data.get("preferred_language") or "auto")
            self.collected_args = dict(data.get("collected_args") or {})
            self.referenced_entities = {str(k): str(v) for k, v in dict(data.get("referenced_entities") or {}).items()}
            self.completed_steps = [str(s) for s in list(data.get("completed_steps") or [])[-12:]]
            self.remaining_steps = [str(s) for s in list(data.get("remaining_steps") or [])[-12:]]
            self.pending_plan_steps = [dict(s) for s in list(data.get("pending_plan_steps") or [])[:8] if isinstance(s, dict)]
            self.referenced_apps = deque([str(a) for a in list(data.get("referenced_apps") or [])[-6:]], maxlen=6)
            self.last_browser = data.get("last_browser") or None
            self.last_media_app = data.get("last_media_app") or None
            self.verified_results = deque(list(data.get("verified_results") or [])[-12:], maxlen=12)
            pc = data.get("pending_clarification")
            if isinstance(pc, dict) and pc.get("clarification_id"):
                self.open_clarifications[str(pc["clarification_id"])] = OpenClarification(
                    clarification_id=str(pc["clarification_id"]),
                    kind=str(pc.get("kind") or ""),
                    question=str(pc.get("question") or ""),
                    task_id=pc.get("task_id"),
                    slots={str(k): str(v) for k, v in dict(pc.get("slots") or {}).items()},
                    created_at=float(pc.get("created_at") or time.monotonic()),
                )
        return True

    def touch_app(self, app_name: str) -> None:
        cleaned = (app_name or "").strip().lower()
        if not cleaned:
            return
        with self._lock:
            if cleaned in self.referenced_apps:
                self.referenced_apps.remove(cleaned)
            self.referenced_apps.append(cleaned)

    def touch_document(self, path_or_name: str, title: str = "", content_hint: str = "") -> None:
        cleaned = (path_or_name or "").strip()
        if not cleaned:
            return
        entry = {"path": cleaned, "title": title or cleaned, "hint": content_hint[:400]}
        with self._lock:
            self.referenced_documents = deque(
                [d for d in self.referenced_documents if d.get("path") != cleaned],
                maxlen=8,
            )
            self.referenced_documents.append(entry)

    def set_goal(self, goal: str, task_id: str | None = None) -> None:
        with self._lock:
            self.current_goal = goal.strip()
            if task_id:
                self.active_task_id = task_id

    def add_clarification(self, clar: OpenClarification) -> None:
        with self._lock:
            self.open_clarifications[clar.clarification_id] = clar

    def resolve_clarification(self, clarification_id: str) -> None:
        with self._lock:
            self.open_clarifications.pop(clarification_id, None)

    def record_turn(self, user_text: str, result: TurnResult) -> None:
        """Update working memory entities and recent tool outcomes from a completed turn."""
        with self._lock:
            if user_text and not user_text.startswith("["):
                self.current_topic = user_text.strip()[:120]
            if result.reply:
                self.last_assistant_reply = result.reply[:1500]
            self.pending_confirmations = list(result.pending_confirmations)
            if result.sources:
                self.last_web_hits = list(result.sources)

            for tr in result.task_results:
                self._record_task_result(tr, user_text)

    def _record_task_result(self, tr: TaskResult, user_text: str) -> None:
        summary = {"task": tr.task, "ok": tr.ok, "status": tr.status, "message": tr.message[:300]}
        self.previous_tool_results.append(summary)
        data = tr.data or {}

        app = str(data.get("app") or data.get("matched_app") or "").strip()
        if not app and tr.task in {"open_app", "launch_app", "open_discovered_app", "window_control", "switch_window"}:
            m_open = re.search(r"(?:open|launch|switch\s+to|focus|minimize|maximize)\s+([a-zA-Z0-9_ .-]+)", user_text, re.I)
            if m_open:
                app = m_open.group(1).strip(" .!?")
        if app:
            self.touch_app(app)
            low_app = app.lower()
            if any(b in low_app for b in ("brave", "chrome", "edge", "msedge", "firefox")):
                self.last_browser = low_app
            elif "spotify" in low_app:
                self.last_media_app = "spotify"

        if tr.task in {"open_url", "browser_action"}:
            self.touch_app(str(data.get("browser") or "browser"))
            b_name = str(data.get("browser") or "").strip().lower()
            if b_name:
                self.last_browser = b_name
            elif not self.last_browser:
                self.last_browser = "browser"
            if data.get("url") or data.get("query"):
                self.active_tabs.append(
                    {
                        "browser": self.last_browser or "browser",
                        "query": str(data.get("query") or ""),
                        "url": str(data.get("url") or ""),
                    }
                )

        if tr.task in {"spotify_control", "music_control"}:
            self.last_media_app = "spotify" if tr.task == "spotify_control" else (self.last_media_app or "music")

        if tr.ok and tr.status == "executed":
            self.last_completed_task = f"{tr.task}: {tr.message[:120]}"

        if data.get("path"):
            self.touch_document(str(data["path"]), title=str(data.get("name") or ""), content_hint=tr.message)
        files = data.get("files") or []
        if isinstance(files, list) and files:
            top = files[0]
            if isinstance(top, dict) and top.get("path"):
                self.touch_document(str(top["path"]), title=str(top.get("name") or ""), content_hint=tr.message)

        if tr.task == "web_search" and data.get("hits"):
            self.last_web_hits = list(data["hits"])
            self.last_summary = self.last_assistant_reply[:800]

    def last_app(self) -> str | None:
        with self._lock:
            return self.referenced_apps[-1] if self.referenced_apps else None

    def last_document(self) -> dict[str, str] | None:
        with self._lock:
            return self.referenced_documents[-1] if self.referenced_documents else None

    def is_subject_change(self, text: str, pending_kind: str) -> bool:
        """Detect when the user switches topics rather than answering an older pending dialogue."""
        low = text.strip().lower()
        if not low:
            return False
        if pending_kind == "email_review":
            # In review state, anything besides yes/no/cancel is likely a new command/topic.
            return True
        if _NEW_SUBJECT_CMD_RE.search(low) or "?" in low:
            return True
        if len(low.split()) >= 12 and pending_kind in {"email_topic", "whatsapp_body"}:
            # Long questions are usually topic changes, whereas short noun phrases are slot answers.
            if any(k in low for k in ("explain", "what is", "how does", "shut down", "compare")):
                return True
        return False

    def resolve_references(self, text: str, main_project: str = "") -> tuple[str, dict[str, str]]:
        """Resolve contextual references ('it', 'that', 'same tab', 'next one', 'browser you just opened', corrections)."""
        cleaned = text.strip()
        meta: dict[str, str] = {}
        with self._lock:
            last_app = self.referenced_apps[-1] if self.referenced_apps else None
            last_browser = self.last_browser
            if not last_browser:
                for cand in reversed(self.referenced_apps):
                    if any(b in cand for b in ("brave", "chrome", "edge", "msedge", "firefox", "browser")):
                        last_browser = cand
                        break
            last_media = self.last_media_app
            last_doc = self.referenced_documents[-1] if self.referenced_documents else None
            web_hits = list(self.last_web_hits)
            last_task = self.previous_tool_results[-1] if self.previous_tool_results else None
            last_reply = self.last_assistant_reply
            last_summary = self.last_summary
            active_tabs = list(self.active_tabs)

        # Conversational filler prefix: "bhai ye kholo <target>"
        m_bo = _BHAI_OPEN_RE.match(cleaned)
        if m_bo:
            cleaned = f"open {m_bo.group(1).strip()}"
            meta["reference"] = "hinglish_open"

        # Continue from where left off: "jahan se chhoda tha wahi se continue karo"
        if _CONTINUE_RE.match(cleaned):
            with self._lock:
                rem = list(self.remaining_steps)
                goal = self.current_goal
            if rem:
                meta["reference"] = "continue_remaining"
                meta["remaining_steps"] = ",".join(rem)
                return f"__continue__:{goal}", meta

        # Alternate choice: "nahi dusra wala"
        if _ALT_CHOICE_RE.match(cleaned):
            with self._lock:
                hits = list(self.last_web_hits)
            if len(hits) >= 2:
                alt = hits[1]
                meta["reference"] = "second_result"
                meta["resolved_url"] = str(alt.get("url") or "")
                meta["resolved_title"] = str(alt.get("title") or "")
                return "open the second result", meta
            meta["reference"] = "user_correction"
            return "__clarify__:Kaunsa dusra option kholna ya try karna hai? Naam bata do.", meta

        # Hinglish "usme search karo <query>" / "usme <query> search karo"
        m_usme = _USME_SEARCH_RE.match(cleaned)
        if m_usme and ("search" in cleaned.lower() or "dhundo" in cleaned.lower()):
            q = re.sub(r"\b(?:search|dhundo|karo|kro)\b", "", m_usme.group(1), flags=re.IGNORECASE).strip(" .!?")
            if q and (last_browser or last_app):
                target_b = last_browser or last_app or "brave"
                if target_b == "browser":
                    target_b = "brave"
                meta["reference"] = "usme_search"
                meta["resolved_browser"] = target_b
                meta["search_query"] = q
                meta["same_tab"] = "true"
                return f"search for {q} in {target_b} in the same tab", meta

        # R16.6: Contextual browser website opening ("Ab usmein YouTube kholo.", "usme wikipedia open karo", "open github in it")
        _m_open_in_ctx = re.match(
            r"^\s*(?:(?:ab|now|phir|aur|then|ok|okay|haan|please)[,\s]+)*"
            r"(?:usmein|usme|ismein|isme|wahi\s+browser\s+mein|same\s+browser\s+mein|same\s+app\s+mein|usi\s+mein|us\s+mein)\s+"
            r"([a-zA-Z0-9_.-]+(?:\s+[a-zA-Z0-9_.-]+)?)\s+(?:kholo|khol\s+do|open\s+karo|open\s+kro|chalao|open)\s*[.?!]*$"
            r"|^\s*(?:(?:ab|now|phir|aur|then|please)[,\s]+)*(?:open|launch|navigate\s+to)\s+([a-zA-Z0-9_.-]+)\s+(?:in\s+it|in\s+that|in\s+the\s+same\s+(?:browser|app|window)|in\s+same\s+(?:browser|app))\s*[.?!]*$",
            cleaned,
            re.IGNORECASE,
        )
        if _m_open_in_ctx:
            target_site = (_m_open_in_ctx.group(1) or _m_open_in_ctx.group(2) or "").strip(" .?!").lower()
            ws_snap = self.world_state.snapshot()
            ws_fg = (ws_snap.get("foreground_app") or "").lower().replace(".exe", "")
            browser_cand = last_browser or (ws_fg if ws_fg in _BROWSER_NAMES else "")
            if not browser_cand and last_app and last_app.lower().replace(".exe", "") in _BROWSER_NAMES:
                browser_cand = last_app.lower().replace(".exe", "")
            if not browser_cand:
                meta["reference"] = "missing_browser_ctx"
                return f"__clarify__:Kaunse browser mein '{target_site}' kholna hai? (e.g., Brave, Chrome, ya Edge)", meta
            if browser_cand == "browser":
                browser_cand = "brave"
            meta["reference"] = "browser_open_ctx"
            meta["resolved_browser"] = browser_cand
            meta["target_site"] = target_site
            return f"__browser_open_ctx__:{browser_cand}|{target_site}", meta

        # R16.6 / R17.1: Contextual tab navigation / close — NEVER silently default to Brave when browser is ambiguous!
        _low_tab = re.sub(r"^\s*(?:(?:ab|now|nahi|nope|no|actually|sorry|please)[,\s]+)+", "", cleaned.lower()).strip(" .?!")
        _ws_snap_tab = self.world_state.snapshot()
        _ws_fg_tab = (_ws_snap_tab.get("foreground_app") or "").lower().replace(".exe", "")
        _tab_browser = last_browser or (_ws_fg_tab if _ws_fg_tab in _BROWSER_NAMES else "")
        if _tab_browser == "browser":
            _tab_browser = ""
        if re.match(r"^(?:pichl[aei]\s+tab(?:\s+(?:par|pe)\s+(?:jao|chalo|switch\s+karo))?|previous\s+tab|prev\s+tab|go\s+(?:to\s+)?(?:the\s+)?previous\s+tab)$", _low_tab):
            if not _tab_browser:
                meta["reference"] = "missing_browser_ctx"
                return "__clarify__:Kaunse browser ka pichla tab kholna hai? (e.g., Brave, Chrome, ya Edge)", meta
            meta["reference"] = "tab_hotkey"
            meta["hotkey"] = "prev_tab"
            meta["resolved_browser"] = _tab_browser
            return f"__hotkey_ctx__:{_tab_browser}|prev_tab", meta
        if re.match(r"^(?:agl[aei]\s+tab(?:\s+(?:par|pe)\s+(?:jao|chalo|switch\s+karo))?|next\s+tab|go\s+(?:to\s+)?(?:the\s+)?next\s+tab)$", _low_tab):
            if not _tab_browser:
                meta["reference"] = "missing_browser_ctx"
                return "__clarify__:Kaunse browser ka agla tab kholna hai? (e.g., Brave, Chrome, ya Edge)", meta
            meta["reference"] = "tab_hotkey"
            meta["hotkey"] = "next_tab"
            meta["resolved_browser"] = _tab_browser
            return f"__hotkey_ctx__:{_tab_browser}|next_tab", meta
        if re.match(r"^(?:(?:current|this|ye|yeh|iss|is|active|same)\s+tab\s+(?:band|close)(?:\s+karo|\s+kro|\s+kar\s+do)?|close\s+(?:the\s+)?(?:current|this|active)\s+tab)$", _low_tab):
            if not _tab_browser:
                meta["reference"] = "missing_browser_ctx"
                return "__clarify__:Kaunse browser ka current tab band karna hai? (e.g., Brave, Chrome, ya Edge)", meta
            meta["reference"] = "tab_hotkey"
            meta["hotkey"] = "close_tab"
            meta["resolved_browser"] = _tab_browser
            return f"__hotkey_ctx__:{_tab_browser}|close_tab", meta

        # R16.6: Contextual window minimize/maximize/close ("Wahi window minimize karo.", "isko band karo", "same app close karo")
        _m_ctx_win = re.match(
            r"^\s*(?:(?:ab|now|please)[,\s]+)*(?:wahi|wohi|same|ye|yeh|us|iss|is|isko|usko)\s*(?:window|app)?\s+(minimize|maximize|band|close)(?:\s+(?:karo|kro|kar\s+do))?\s*[.?!]*$"
            r"|^\s*(?:please\s+)?(minimize|maximize|close)\s+(?:the\s+)?(?:same|that|this|last)\s+(?:window|app)\s*[.?!]*$",
            cleaned,
            re.IGNORECASE,
        )
        if _m_ctx_win:
            verb_raw = (_m_ctx_win.group(1) or _m_ctx_win.group(2) or "").strip().lower()
            verb = "close" if verb_raw == "band" else verb_raw
            ws_snap = self.world_state.snapshot()
            target_app = last_browser or last_app or (ws_snap.get("foreground_app") or "").replace(".exe", "")
            if target_app:
                meta["reference"] = "ctx_window"
                meta["resolved_app"] = target_app
                return f"{verb} {target_app}", meta
            meta["reference"] = "missing_window_ctx"
            return f"__clarify__:Kaunsi window {verb} karni hai?", meta

        # R16.6: Reopen / bring back app ("Brave wapas kholo.", "chrome dubara open karo", "wahi app wapas kholo")
        _m_reopen = re.match(
            r"^\s*(?:(?:ab|now|please)[,\s]+)*([a-zA-Z0-9_.-]+(?:\s+[a-zA-Z0-9_.-]+)?)\s+(?:wapas|vaapas|dobara|dubara|phir\s+se|again)\s+(?:kholo|khol\s+do|open(?:\s+karo|\s+kro)?)\s*[.?!]*$",
            cleaned,
            re.IGNORECASE,
        )
        if _m_reopen:
            raw_tgt = _m_reopen.group(1).strip().lower()
            if raw_tgt in {"wahi app", "same app", "wahi window", "same window", "woh", "wahi", "isko", "usko"}:
                raw_tgt = last_browser or last_app or ""
            if raw_tgt:
                meta["reference"] = "reopen_app"
                meta["resolved_app"] = raw_tgt
                return f"open {raw_tgt}", meta

        # R16.6: Standalone Hinglish website open ("Ab Wikipedia kholo.", "YouTube open karo.")
        _m_ab_site = re.match(
            r"^\s*(?:ab|now|phir|then|aur)[,\s]+([a-zA-Z0-9_.-]+)\s+(?:kholo|khol\s+do|open(?:\s+karo|\s+kro)?)\s*[.?!]*$",
            cleaned,
            re.IGNORECASE,
        )
        if _m_ab_site:
            stgt = _m_ab_site.group(1).strip().lower()
            from korusuke.intents import _KNOWN_WEBSITES

            if stgt in _KNOWN_WEBSITES:
                if not last_browser or last_browser == "browser":
                    meta["reference"] = "missing_browser_ctx"
                    return f"__clarify__:Kaunse browser mein '{stgt}' kholna hai? (e.g., Brave, Chrome, ya Edge)", meta
                meta["reference"] = "browser_open_ctx"
                meta["resolved_browser"] = last_browser
                meta["target_site"] = stgt
                return f"__browser_open_ctx__:{last_browser}|{stgt}", meta

        # Hinglish "wahi wala" -> resolve to last entity / document / app
        if _WAHI_WALA_RE.search(cleaned):
            entity_val = ""
            with self._lock:
                entity_val = self.referenced_entities.get("last_query") or self.referenced_entities.get("last_app") or ""
            resolved = entity_val or (last_doc["title"] if last_doc else "") or (last_app or "")
            if resolved:
                meta["reference"] = "wahi_wala"
                meta["resolved_entity"] = resolved
                cleaned = _WAHI_WALA_RE.sub(resolved, cleaned)

        # User corrections ("Nahi, Spotify band karke YouTube kholo")
        m_corr = _CORRECTION_PREFIX_RE.match(cleaned)
        if m_corr:
            corrected_cmd = m_corr.group(1).strip()
            with self._lock:
                self.user_corrections.append({"raw": cleaned, "corrected": corrected_cmd})
            meta["reference"] = "user_correction"
            meta["original_text"] = cleaned
            cleaned = corrected_cmd

        # "Play the next one." / "Previous one"
        if _NEXT_ONE_RE.match(cleaned):
            meta["reference"] = "media_next"
            meta["media_app"] = last_media or ("spotify" if last_app == "spotify" else "music")
            return "__plan_intent__:media_next", meta
        if _PREV_ONE_RE.match(cleaned):
            meta["reference"] = "media_prev"
            meta["media_app"] = last_media or ("spotify" if last_app == "spotify" else "music")
            return "__plan_intent__:media_prev", meta

        # "Close the browser you just opened."
        m_rb = _RECENT_BROWSER_WIN_RE.match(cleaned)
        if m_rb:
            verb = m_rb.group(1).strip().lower()
            if last_browser:
                target_b = "chrome" if last_browser == "browser" else last_browser
                meta["resolved_app"] = target_b
                meta["reference"] = "last_browser"
                return f"{verb} {target_b}", meta
            meta["reference"] = "missing_recent_browser"
            return "__clarify__:I don't see a recently opened browser in this session. Which browser window should I act on?", meta

        # "Search for something else in the same tab." / "Search Python in the same tab."
        m_same = _SAME_TAB_SEARCH_RE.match(cleaned)
        if m_same:
            q = m_same.group(1).strip(" .!?")
            if q.lower() in _VAGUE_SEARCH_TERMS or len(q) < 2:
                meta["reference"] = "clarify_search_query"
                return "__clarify__:What topic would you like me to search for in that tab?", meta
            target_b = last_browser or (active_tabs[-1]["browser"] if active_tabs else "brave")
            if target_b == "browser":
                target_b = "brave"
            meta["reference"] = "same_tab_search"
            meta["resolved_browser"] = target_b
            meta["search_query"] = q
            meta["same_tab"] = "true"
            return f"search for {q} in {target_b} in the same tab", meta

        # "Search robotics in it" -> after opening Chrome / browser
        m_search_it = _SEARCH_IN_IT_RE.match(cleaned)
        if m_search_it and last_app:
            query = m_search_it.group(1).strip(" .!?")
            meta["resolved_app"] = last_app
            meta["reference"] = "it"
            if last_app.lower() in _BROWSER_NAMES:
                return f"open google and search for {query}", meta
            return f"search {query} in {last_app}", meta

        # "Close it" / "Minimize it" / "Switch to it"
        m_win_it = _WINDOW_IT_RE.match(cleaned)
        if m_win_it and last_app:
            verb = m_win_it.group(1).strip()
            meta["resolved_app"] = last_app
            meta["reference"] = "it"
            return f"{verb} {last_app}", meta

        # "Open the first relevant result" -> opens top web search hit URL
        if _FIRST_RESULT_RE.match(cleaned) and web_hits:
            first_url = str(web_hits[0].get("url") or "").strip()
            first_title = str(web_hits[0].get("title") or "").strip()
            if first_url:
                meta["resolved_url"] = first_url
                meta["resolved_title"] = first_title
                meta["reference"] = "first_result"
                return cleaned, meta

        # "Summarize that" / "Summarize this file"
        if _SUMMARIZE_IT_RE.match(cleaned):
            if last_doc:
                meta["resolved_document"] = last_doc["path"]
                meta["resolved_title"] = last_doc.get("title", "")
                meta["reference"] = "document"
                return (
                    f"Summarize the document at '{last_doc['path']}' ({last_doc.get('title', '')}).",
                    meta,
                )
            if web_hits:
                top_title = web_hits[0].get("title", "")
                top_url = web_hits[0].get("url", "")
                meta["resolved_url"] = top_url
                meta["reference"] = "web_hit"
                return f"Summarize the topic from '{top_title}' ({top_url}): {last_reply[:400]}", meta
            if last_reply:
                meta["reference"] = "reply"
                return f"Concisely summarize this information:\n{last_reply[:800]}", meta

        # "Save this information"
        m_save = _SAVE_THIS_RE.match(cleaned)
        if m_save and (last_summary or last_reply):
            key = (m_save.group(1) or self.current_topic or "saved_note").strip().lower().replace(" ", "_")[:32]
            val = (last_summary or last_reply).strip().splitlines()[0][:240]
            meta["save_key"] = key
            meta["save_value"] = val
            meta["reference"] = "save_this"
            return f"remember my {key} is {val}", meta

        # "the previous task"
        if _PREVIOUS_TASK_RE.search(cleaned) and last_task:
            meta["previous_task"] = str(last_task.get("task", ""))
            return (
                f"{cleaned} (Context: previous task was '{last_task.get('task')}' "
                f"[{last_task.get('status')}]: {last_task.get('message', '')})",
                meta,
            )

        return cleaned, meta

    def format_for_prompt(self) -> str:
        """Render concise working memory state for LLM system/context injection."""
        with self._lock:
            parts: list[str] = []
            if self.preferred_language and self.preferred_language != "auto":
                parts.append(f"Preferred language: {self.preferred_language}")
            if self.detected_intent:
                parts.append(f"Detected intent: {self.detected_intent}")
            if self.current_topic:
                parts.append(f"Current topic: {self.current_topic}")
            if self.current_goal:
                parts.append(f"Active goal: {self.current_goal}")
            if self.open_clarifications:
                latest_c = next(reversed(self.open_clarifications.values()))
                parts.append(f"Pending clarification [{latest_c.kind}]: {latest_c.question}")
            if self.collected_args:
                parts.append("Collected args: " + ", ".join(f"{k}={v}" for k, v in list(self.collected_args.items())[:6]))
            if self.completed_steps:
                parts.append("Completed steps: " + ", ".join(self.completed_steps[-5:]))
            if self.remaining_steps:
                parts.append("Remaining steps: " + ", ".join(self.remaining_steps[:5]))
            if self.verified_results:
                vr = self.verified_results[-1]
                parts.append(f"Latest verified result: {vr.get('step_id')} ({'verified' if vr.get('verified') else 'unverified'}) -> {str(vr.get('summary',''))[:100]}")
            if self.referenced_entities:
                parts.append("Referenced entities: " + ", ".join(f"{k}={v}" for k, v in list(self.referenced_entities.items())[-5:]))
            if self.referenced_apps:
                parts.append("Referenced apps: " + ", ".join(list(self.referenced_apps)[-3:]))
            if self.referenced_documents:
                docs = [f"{d['title']} ({d['path']})" for d in list(self.referenced_documents)[-3:]]
                parts.append("Referenced files: " + "; ".join(docs))
            if self.last_browser:
                parts.append(f"Last browser: {self.last_browser}")
            if self.last_media_app:
                parts.append(f"Last media app: {self.last_media_app}")
            if self.active_tabs:
                tab = self.active_tabs[-1]
                parts.append(f"Active tab: {tab.get('browser', '')} -> {tab.get('query') or tab.get('url')}")
            if self.last_completed_task:
                parts.append(f"Last completed task: {self.last_completed_task}")
            if self.previous_tool_results:
                last = self.previous_tool_results[-1]
                parts.append(f"Last tool result: {last['task']} [{last['status']}] -> {last['message'][:140]}")
            if self.last_web_hits:
                top = self.last_web_hits[0]
                parts.append(f"Top recent search result: {top.get('title', '')} ({top.get('url', '')})")
            return "\n".join(parts)
