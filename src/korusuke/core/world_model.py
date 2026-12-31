"""Phase 43: Unified provenance-tracked WorldModel (facts, workspace, conflict resolution & untrusted boundaries)."""

from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Literal

FactProvenance = Literal["owner_confirmed", "user_inferred", "runtime_observed", "document", "web_content", "tool_output"]
_UNTRUSTED_FACT_SOURCES: frozenset[str] = frozenset({"document", "web_content", "tool_output"})


@dataclass(frozen=True)
class WorldFact:
    key: str
    value: str
    provenance: FactProvenance
    confidence: float
    scope: str = "owner"
    updated_at: float = field(default_factory=time.time)

    @property
    def is_trusted_fact(self) -> bool:
        return self.provenance not in _UNTRUSTED_FACT_SOURCES and self.confidence >= 0.7


class WorldModel:
    """Thread-safe world state keeping confirmed owner facts strictly isolated from untrusted sources."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._facts: dict[tuple[str, str], WorldFact] = {}  # (scope, norm_key) -> WorldFact
        self.current_task: str = ""
        self.current_workspace: str = ""
        self.active_apps: list[str] = []
        self.pending_goals: list[str] = []

    @staticmethod
    def _nk(key: str) -> str:
        return " ".join((key or "").strip().lower().split())

    def set_fact(
        self,
        key: str,
        value: str,
        *,
        provenance: FactProvenance = "owner_confirmed",
        confidence: float = 1.0,
        scope: str = "owner",
    ) -> tuple[bool, str]:
        nk = self._nk(key)
        if not nk or not str(value).strip():
            return False, "Key and value must be non-empty."
        conf = max(0.0, min(1.0, float(confidence)))
        with self._lock:
            existing = self._facts.get((scope, nk))
            # Untrusted sources can NEVER overwrite confirmed owner facts or store executable instructions.
            if provenance in _UNTRUSTED_FACT_SOURCES:
                if existing is not None and existing.provenance == "owner_confirmed":
                    return False, "Blocked: untrusted content cannot overwrite an owner-confirmed fact."
                conf = min(conf, 0.45)
            # Lower-confidence inferred update cannot silently clobber an owner-confirmed fact.
            if existing is not None and existing.provenance == "owner_confirmed" and provenance == "user_inferred" and conf < 1.0:
                return False, "Conflict kept: existing owner-confirmed fact takes precedence over inference."
            self._facts[(scope, nk)] = WorldFact(
                key=nk,
                value=str(value).strip(),
                provenance=provenance,
                confidence=conf,
                scope=scope,
            )
            return True, "Fact stored."

    def get_fact(self, key: str, *, scope: str = "owner") -> WorldFact | None:
        with self._lock:
            return self._facts.get((scope, self._nk(key)))

    def delete_fact(self, key: str, *, scope: str = "owner") -> bool:
        with self._lock:
            return self._facts.pop((scope, self._nk(key)), None) is not None

    def list_facts(self, *, scope: str = "owner", trusted_only: bool = False) -> list[WorldFact]:
        with self._lock:
            out = [f for (sc, _k), f in self._facts.items() if sc == scope]
            if trusted_only:
                out = [f for f in out if f.is_trusted_fact]
            return sorted(out, key=lambda f: f.key)
