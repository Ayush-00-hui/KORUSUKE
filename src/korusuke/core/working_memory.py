"""Structured conversation Working Memory & coreference resolution (Section 8 of MASTER_ROADMAP)."""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from korusuke.models import TaskResult, TurnResult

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


class WorkingMemory:
    """Thread-safe short-term working memory tracking entities, references, and active task state."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.current_topic: str = ""
        self.current_goal: str = ""
        self.referenced_apps: deque[str] = deque(maxlen=6)
        self.referenced_documents: deque[dict[str, str]] = deque(maxlen=8)
        self.active_task_id: str | None = None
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

    def clear(self) -> None:
        with self._lock:
            self.current_topic = ""
            self.current_goal = ""
            self.referenced_apps.clear()
            self.referenced_documents.clear()
            self.active_task_id = None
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
            if self.current_topic:
                parts.append(f"Current topic: {self.current_topic}")
            if self.current_goal:
                parts.append(f"Active goal: {self.current_goal}")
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
