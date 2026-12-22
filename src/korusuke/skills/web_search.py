"""Configurable, prompt-injection-hardened web search & safe URL opener skill."""

from __future__ import annotations

import ipaddress
import logging
import re
import urllib.parse
import webbrowser
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable

from korusuke.models import PermissionLevel, TaskName, TaskResult
from korusuke.skills.base import Skill, SkillSpec

logger = logging.getLogger(__name__)

_INJECTION_PATTERNS = re.compile(
    r"(?i)(ignore\s+(?:all\s+)?previous\s+instructions|system\s*:\s*|assistant\s*:\s*|developer\s*:\s*|"
    r"execute\s+shell|run_shell|powershell|cmd\.exe|<\s*script\b|```json)",
)
_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_untrusted_web_text(text: str, max_len: int = 260) -> str:
    """Strip control characters and prompt-injection patterns from untrusted web snippets."""
    cleaned = _CTRL_CHARS_RE.sub(" ", text or "")
    cleaned = _INJECTION_PATTERNS.sub("[filtered]", cleaned)
    cleaned = " ".join(cleaned.split()).strip()
    return cleaned[:max_len]


def is_safe_public_url(url: str) -> tuple[bool, str]:
    """Allow only public http/https URLs; reject file:, javascript:, and private/loopback targets."""
    raw = (url or "").strip()
    if not raw or len(raw) > 1000:
        return False, "Invalid or overly long URL."
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return False, "Only http:// and https:// URLs are allowed."
    host = (parsed.hostname or "").strip().lower()
    if not host or host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".local"):
        return False, "Refusing to open local/private host URL."
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local:
            return False, "Refusing to open private/loopback IP URL."
    except ValueError:
        pass
    return True, raw


@dataclass(frozen=True)
class WebSearchHit:
    title: str
    url: str
    snippet: str


class WebSearchBackend(ABC):
    name: str = "base_web"

    @abstractmethod
    def is_available(self) -> bool: ...

    @abstractmethod
    def search(self, query: str, max_results: int = 5) -> list[WebSearchHit]: ...


class DuckDuckGoSearchBackend(WebSearchBackend):
    """Lightweight web search backend using `ddgs` (zero API key required)."""

    name = "duckduckgo"

    def __init__(self, timeout_seconds: float = 8.0) -> None:
        self.timeout_seconds = timeout_seconds

    def is_available(self) -> bool:
        try:
            import ddgs  # noqa: F401

            return True
        except Exception:
            return False

    def search(self, query: str, max_results: int = 5) -> list[WebSearchHit]:
        from ddgs import DDGS

        hits: list[WebSearchHit] = []
        with DDGS(timeout=self.timeout_seconds) as client:
            for item in client.text(query, max_results=max_results):
                title = sanitize_untrusted_web_text(str(item.get("title", "")), 140)
                url = str(item.get("href") or item.get("link") or "").strip()
                snippet = sanitize_untrusted_web_text(str(item.get("body") or item.get("snippet") or ""), 280)
                ok_url, clean_url = is_safe_public_url(url)
                if not ok_url:
                    clean_url = ""
                if title or snippet:
                    hits.append(WebSearchHit(title=title, url=clean_url, snippet=snippet))
        return hits


class WebSearchSkill(Skill):
    """Policy-gated live web search skill treating all web results as untrusted data."""

    _SPEC = SkillSpec(
        name="web_search",
        task_name=TaskName.WEB_SEARCH,
        description="Search the live web for current information with source attribution.",
        arguments={"query": "search query", "max_results": "1..8"},
        permission=PermissionLevel.READ_ONLY,
    )

    def __init__(
        self,
        backend: WebSearchBackend | None = None,
        enabled: bool = True,
        max_results: int = 5,
    ) -> None:
        self.backend: WebSearchBackend = backend or DuckDuckGoSearchBackend()
        self.enabled = enabled
        self.default_max_results = max(1, min(8, max_results))

    @property
    def spec(self) -> SkillSpec:
        return self._SPEC

    def validate_args(self, args: dict[str, Any]) -> tuple[bool, dict[str, Any] | str]:
        q = str(args.get("query", "")).strip()
        if not q:
            return False, "Search query is required."
        if len(q) > 220:
            return False, "Search query exceeds 220 characters."
        try:
            mr = int(args.get("max_results", self.default_max_results))
        except (TypeError, ValueError):
            mr = self.default_max_results
        return True, {"query": q, "max_results": max(1, min(8, mr))}

    def execute(self, args: dict[str, Any]) -> TaskResult:
        if not self.enabled:
            return TaskResult(ok=False, task=TaskName.WEB_SEARCH.value, status="rejected", message="Web search is disabled in settings.")
        if not self.backend.is_available():
            return TaskResult(ok=False, task=TaskName.WEB_SEARCH.value, status="failed", message="Web search provider is unavailable.")
        query = args["query"]
        try:
            hits = self.backend.search(query, max_results=args["max_results"])
        except Exception as exc:
            logger.warning("Web search failed for %r: %s", query, exc)
            return TaskResult(
                ok=False,
                task=TaskName.WEB_SEARCH.value,
                status="failed",
                message=f"Web search unavailable right now (offline or network error: {exc}).",
            )
        if not hits:
            return TaskResult(
                ok=True,
                task=TaskName.WEB_SEARCH.value,
                message=f"No live web results found for '{query}'.",
                data={"query": query, "hits": []},
            )
        lines = [f"Live web results for '{query}':"]
        sources = []
        for idx, h in enumerate(hits, 1):
            lines.append(f"  [{idx}] {h.title}: {h.snippet}" + (f" ({h.url})" if h.url else ""))
            sources.append({"title": h.title, "url": h.url, "snippet": h.snippet})
        return TaskResult(
            ok=True,
            task=TaskName.WEB_SEARCH.value,
            message="\n".join(lines),
            data={"query": query, "hits": sources},
        )


class OpenUrlSkill(Skill):
    """Policy-gated public URL opener (validates scheme & blocks private/local URLs)."""

    _SPEC = SkillSpec(
        name="open_url",
        task_name=TaskName.OPEN_URL,
        description="Open a validated public http/https URL in the user's browser.",
        arguments={"url": "https://..."},
        permission=PermissionLevel.LOW_RISK,
    )

    def __init__(self, opener: Callable[[str], bool] | None = None, enabled: bool = True) -> None:
        self._opener = opener or webbrowser.open
        self.enabled = enabled

    @property
    def spec(self) -> SkillSpec:
        return self._SPEC

    def validate_args(self, args: dict[str, Any]) -> tuple[bool, dict[str, Any] | str]:
        url = str(args.get("url", "")).strip()
        ok, clean_or_err = is_safe_public_url(url)
        if not ok:
            return False, clean_or_err
        return True, {"url": clean_or_err}

    def execute(self, args: dict[str, Any]) -> TaskResult:
        if not self.enabled:
            return TaskResult(ok=False, task=TaskName.OPEN_URL.value, status="rejected", message="Opening URLs is disabled in settings.")
        url = args["url"]
        try:
            opened = bool(self._opener(url))
            if opened:
                return TaskResult(ok=True, task=TaskName.OPEN_URL.value, message=f"Opened {url} in browser.", data={"url": url})
            return TaskResult(ok=False, task=TaskName.OPEN_URL.value, status="failed", message=f"Could not open browser for {url}.")
        except Exception as exc:
            return TaskResult(ok=False, task=TaskName.OPEN_URL.value, status="failed", message=f"Failed opening URL: {exc}")
