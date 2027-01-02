"""Phase R18.8 — Controlled Experience-Based Learning Store (reuses existing MemoryManager SQLite DB).

Zero duplicate databases, zero silent weight modifications, strict owner/guest isolation.
Newly learned reusable workflows remain `approved=False` until explicitly reviewed by the owner.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from korusuke.core.procedural_skills import ProceduralSkill, ProceduralSkillStore
from korusuke.memory import MemoryManager, _now_iso

FEEDBACK_CATEGORIES = frozenset({"wrong_answer", "wrong_action", "incorrect_memory", "poor_voice"})


@dataclass(frozen=True)
class ExperienceRecord:
    experience_id: str
    session_owner: str
    user_intent: str
    context: dict[str, Any]
    action_sequence: list[dict[str, Any]]
    verified_outcome: str
    failure_reason: str
    user_correction: str
    feedback_label: str
    confidence: float
    effective_confidence: float
    source_provenance: str
    approved: bool
    created_at: str
    last_used_at: str


def compute_decayed_confidence(
    raw_confidence: float,
    created_at_iso: str,
    *,
    half_life_days: float = 90.0,
    now: datetime | None = None,
) -> float:
    """Apply smooth exponential confidence decay to aging experiences (never mutates DB)."""
    base = max(0.0, min(1.0, float(raw_confidence)))
    try:
        dt = datetime.fromisoformat(created_at_iso.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        cur = now or datetime.now(timezone.utc)
        if cur.tzinfo is None:
            cur = cur.replace(tzinfo=timezone.utc)
        age_days = max(0.0, (cur - dt).total_seconds() / 86400.0)
        return round(base * math.pow(0.5, age_days / max(1.0, half_life_days)), 4)
    except Exception:
        return round(base, 4)


def classify_feedback_scope(text: str) -> str:
    """Distinguish 'permanent_preference', 'one_time_correction', 'workflow_candidate', or 'none'."""
    low = (text or "").strip().lower()
    if not low:
        return "none"
    if re.search(r"\b(?:just\s+(?:this\s+time|for\s+this\s+turn)|sirf\s+(?:is\s+baar|abhi\s+ke\s+liye)|only\s+once)\b", low):
        return "one_time_correction"
    if re.search(r"\b(?:ye\s+wala\s+workflow\s+yaad\s+rakhna|save\s+this\s+workflow|remember\s+this\s+workflow)\b", low):
        return "workflow_candidate"
    if re.search(
        r"\b(?:next\s+time|aage\s+se|from\s+now(?:\s+on)?|always|hamesha|is\s+tarah\s+ka\s+reply\s+mat\s+dena|don'?t\s+respond\s+like\s+this)\b",
        low,
    ):
        return "permanent_preference"
    if re.search(
        r"\b(?:nahi[,\s]+mera\s+matlab|maine\s+bola\s+tha|no[,\s]+i\s+meant|that\s+(?:answer|action)\s+was\s+wrong|galat\s+(?:reply|jawab|action))\b",
        low,
    ):
        return "one_time_correction"
    return "none"


class ExperienceStore:
    """Structured SQLite experience store sharing `MemoryManager._conn` & `_lock`."""

    def __init__(self, memory: MemoryManager) -> None:
        self.memory = memory
        self._init_schema()

    def _init_schema(self) -> None:
        with self.memory._lock:
            self.memory._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experience_records (
                    experience_id TEXT PRIMARY KEY,
                    session_owner TEXT NOT NULL DEFAULT 'owner',
                    user_intent TEXT NOT NULL,
                    context_json TEXT NOT NULL DEFAULT '{}',
                    action_sequence_json TEXT NOT NULL DEFAULT '[]',
                    verified_outcome TEXT NOT NULL DEFAULT '',
                    failure_reason TEXT NOT NULL DEFAULT '',
                    user_correction TEXT NOT NULL DEFAULT '',
                    feedback_label TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.6,
                    source_provenance TEXT NOT NULL DEFAULT 'runtime',
                    approved INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    last_used_at TEXT NOT NULL DEFAULT ''
                )
                """
            )
            self.memory._conn.commit()

    def record_experience(
        self,
        *,
        user_intent: str,
        session_owner: str = "owner",
        context: dict[str, Any] | None = None,
        action_sequence: list[dict[str, Any]] | None = None,
        verified_outcome: str = "",
        failure_reason: str = "",
        user_correction: str = "",
        feedback_label: str = "",
        confidence: float = 0.6,
        source_provenance: str = "runtime",
        approved: bool = False,
        created_at: str | None = None,
    ) -> ExperienceRecord:
        owner = (session_owner or "guest").strip().lower()
        eid = f"exp_{uuid.uuid4().hex[:10]}"
        ts = created_at or _now_iso()
        ctx = dict(context or {})
        seq = list(action_sequence or [])
        conf = max(0.0, min(1.0, float(confidence)))
        # Never auto-approve unverified/guest experiences
        eff_approved = bool(approved and owner == "owner" and verified_outcome == "verified")
        with self.memory._lock:
            self.memory._conn.execute(
                """
                INSERT INTO experience_records (
                    experience_id, session_owner, user_intent, context_json, action_sequence_json,
                    verified_outcome, failure_reason, user_correction, feedback_label,
                    confidence, source_provenance, approved, created_at, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '')
                """,
                (
                    eid, owner, (user_intent or "")[:400],
                    json.dumps(ctx, ensure_ascii=False),
                    json.dumps(seq, ensure_ascii=False),
                    verified_outcome[:80], failure_reason[:300],
                    user_correction[:400], feedback_label[:60],
                    conf, source_provenance[:60],
                    1 if eff_approved else 0, ts,
                ),
            )
            self.memory._conn.commit()
        return ExperienceRecord(
            experience_id=eid, session_owner=owner, user_intent=user_intent, context=ctx,
            action_sequence=seq, verified_outcome=verified_outcome, failure_reason=failure_reason,
            user_correction=user_correction, feedback_label=feedback_label, confidence=conf,
            effective_confidence=compute_decayed_confidence(conf, ts),
            source_provenance=source_provenance, approved=eff_approved, created_at=ts, last_used_at="",
        )

    def _row_to_rec(self, r: Any) -> ExperienceRecord:
        conf = float(r["confidence"])
        ts = str(r["created_at"])
        return ExperienceRecord(
            experience_id=str(r["experience_id"]),
            session_owner=str(r["session_owner"]),
            user_intent=str(r["user_intent"]),
            context=json.loads(r["context_json"] or "{}"),
            action_sequence=json.loads(r["action_sequence_json"] or "[]"),
            verified_outcome=str(r["verified_outcome"]),
            failure_reason=str(r["failure_reason"]),
            user_correction=str(r["user_correction"]),
            feedback_label=str(r["feedback_label"]),
            confidence=conf,
            effective_confidence=compute_decayed_confidence(conf, ts),
            source_provenance=str(r["source_provenance"]),
            approved=bool(r["approved"]),
            created_at=ts,
            last_used_at=str(r["last_used_at"]),
        )

    def list_experiences(self, *, session_owner: str = "owner", include_unapproved: bool = True) -> list[ExperienceRecord]:
        owner = (session_owner or "guest").strip().lower()
        clause = "WHERE session_owner = ?" + ("" if include_unapproved else " AND approved = 1")
        with self.memory._lock:
            rows = self.memory._conn.execute(
                f"SELECT * FROM experience_records {clause} ORDER BY created_at DESC",
                (owner,),
            ).fetchall()
        return [self._row_to_rec(r) for r in rows]

    def retrieve_relevant_experiences(
        self,
        query: str,
        *,
        session_owner: str = "owner",
        limit: int = 5,
        approved_only: bool = True,
    ) -> list[ExperienceRecord]:
        q_toks = {t for t in re.findall(r"[a-z0-9\u0900-\u097F]+", (query or "").lower()) if len(t) >= 2}
        if not q_toks:
            return []
        candidates = self.list_experiences(session_owner=session_owner, include_unapproved=not approved_only)
        scored: list[tuple[float, ExperienceRecord]] = []
        for rec in candidates:
            blob = f"{rec.user_intent} {rec.user_correction} {rec.feedback_label}".lower()
            r_toks = {t for t in re.findall(r"[a-z0-9\u0900-\u097F]+", blob) if len(t) >= 2}
            inter = len(q_toks & r_toks)
            if inter > 0:
                overlap = inter / float(len(q_toks))
                scored.append((overlap * rec.effective_confidence, rec))
        scored.sort(key=lambda item: -item[0])
        return [rec for _, rec in scored[: max(1, limit)]]

    def set_approval(self, experience_id: str, *, approved: bool, session_owner: str = "owner") -> bool:
        owner = (session_owner or "guest").strip().lower()
        with self.memory._lock:
            cur = self.memory._conn.execute(
                "UPDATE experience_records SET approved = ? WHERE experience_id = ? AND session_owner = ?",
                (1 if approved else 0, experience_id, owner),
            )
            self.memory._conn.commit()
            return cur.rowcount > 0

    def delete_experience(self, experience_id: str, *, session_owner: str = "owner") -> bool:
        owner = (session_owner or "guest").strip().lower()
        with self.memory._lock:
            cur = self.memory._conn.execute(
                "DELETE FROM experience_records WHERE experience_id = ? AND session_owner = ?",
                (experience_id, owner),
            )
            self.memory._conn.commit()
            return cur.rowcount > 0

    def record_feedback_report(
        self,
        category: str,
        detail: str,
        *,
        user_intent: str = "",
        session_owner: str = "owner",
    ) -> ExperienceRecord:
        cat = (category or "").strip().lower()
        if cat not in FEEDBACK_CATEGORIES:
            raise ValueError(f"Feedback category must be one of {sorted(FEEDBACK_CATEGORIES)}")
        return self.record_experience(
            user_intent=user_intent or cat,
            session_owner=session_owner,
            verified_outcome="user_reported_issue",
            failure_reason=detail,
            user_correction=detail,
            feedback_label=cat,
            confidence=1.0,
            source_provenance="owner_feedback_ui",
            approved=False,
        )

    def propose_skill_from_experience(
        self,
        experience_id: str,
        skill_name: str,
        proc_store: ProceduralSkillStore,
        *,
        session_owner: str = "owner",
    ) -> ProceduralSkill:
        """Promote a verified owner experience into an UNAPPROVED (reviewable) procedural skill."""
        owner = (session_owner or "guest").strip().lower()
        if owner != "owner":
            raise PermissionError("Only the owner session can propose reusable skills.")
        recs = [r for r in self.list_experiences(session_owner="owner") if r.experience_id == experience_id]
        if not recs:
            raise ValueError(f"Experience '{experience_id}' not found for owner.")
        rec = recs[0]
        if not rec.action_sequence:
            raise ValueError("Experience has no action sequence to convert into a skill.")
        return proc_store.save_discovered_skill(skill_name, rec.action_sequence, trigger_phrases=[rec.user_intent])
