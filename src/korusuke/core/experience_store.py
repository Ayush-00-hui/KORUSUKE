"""Phase R18.8 / R19.2 — Controlled Experience-Based Learning Store.

Reuses existing `MemoryManager._conn` & `_lock` (zero duplicate databases).
Enforces:
  - Authenticated owner authorization (`is_owner_authorized=True` or `TurnContext.is_owner_authorized`)
    — NEVER trusts arbitrary `session_owner` caller strings for approvals or skill promotion!
  - Guests cannot approve records (not even their own failed records) or propose owner skills.
  - Only verified (`verified_outcome == "verified"`), owner-approved experiences can propose skills.
  - Newly proposed skills always remain `approved=False` until explicit owner review.
  - Pre-persistence secret/credential/OTP redaction & bounded payload sizes.
  - Indexed bounded retrieval (+ FTS5 pre-filter when available) scaling cleanly to 10,000+ rows.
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
from korusuke.core.turn_context import TurnContext
from korusuke.memory import MemoryManager, _now_iso

FEEDBACK_CATEGORIES = frozenset({"wrong_answer", "wrong_action", "incorrect_memory", "poor_voice"})

_SECRET_REDACT_RE = re.compile(
    r"(?:\b(?:sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{16,}|AIza[A-Za-z0-9_-]{20,})\b|"
    r"\b(?:password|passwd|pwd|otp|pin|api[_\s-]?key|token|secret)\s*[:=]\s*[^\s,;\"']{3,})",
    re.IGNORECASE,
)


def redact_sensitive_text(text: str, *, max_len: int = 400) -> str:
    cleaned = _SECRET_REDACT_RE.sub("[REDACTED_SECRET]", str(text or ""))
    return cleaned[:max_len]


_SENSITIVE_FIELD_KEYS = (
    "password", "passwd", "pwd", "pin", "passcode", "token", "secret",
    "api_key", "apikey", "otp", "auth_code", "authorization", "cookie",
    "session_token", "private_key", "clipboard", "card", "cvv",
)


def _redact_obj(obj: Any, *, _depth: int = 0) -> Any:
    if _depth > 4:
        return "[TRUNCATED_DEPTH]"
    if isinstance(obj, str):
        return redact_sensitive_text(obj, max_len=300)
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in list(obj.items())[:24]:
            kl = str(k).strip().lower()
            if any(tok == kl or tok in kl for tok in _SENSITIVE_FIELD_KEYS):
                out[str(k)] = "[REDACTED]"
            else:
                out[str(k)] = _redact_obj(v, _depth=_depth + 1)
        return out
    if isinstance(obj, list):
        return [_redact_obj(x, _depth=_depth + 1) for x in obj[:16]]
    return obj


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
    turn_id: str = ""


def compute_decayed_confidence(
    raw_confidence: float,
    created_at_iso: str,
    *,
    half_life_days: float = 90.0,
    now: datetime | None = None,
) -> float:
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
        r"\b(?:nahi[,\s]+mera\s+matlab|maine\s+bola\s+tha|maine\s+ye\s+nahi\s+bola|no[,\s]+i\s+meant|that\s+(?:answer|action)\s+was\s+wrong|galat\s+(?:reply|jawab|action))\b",
        low,
    ):
        return "one_time_correction"
    return "none"


def _require_owner_auth(turn_context: TurnContext | None, auth_is_owner: bool | None) -> None:
    if turn_context is not None:
        if not turn_context.is_owner_authorized:
            raise PermissionError("Authenticated owner authorization is required.")
        return
    if auth_is_owner is not True:
        raise PermissionError("Authenticated owner authorization is required.")


class ExperienceStore:
    """Authorized, redacted, indexed SQLite experience store sharing `MemoryManager._conn`."""

    def __init__(self, memory: MemoryManager) -> None:
        self.memory = memory
        self._fts_enabled = False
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
                    last_used_at TEXT NOT NULL DEFAULT '',
                    turn_id TEXT NOT NULL DEFAULT ''
                )
                """
            )
            # Lightweight migration if upgrading an R18.8 table lacking `turn_id`
            cols = {r[1] for r in self.memory._conn.execute("PRAGMA table_info(experience_records)").fetchall()}
            if "turn_id" not in cols:
                self.memory._conn.execute("ALTER TABLE experience_records ADD COLUMN turn_id TEXT NOT NULL DEFAULT ''")
            self.memory._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_exp_owner_approved_created ON experience_records(session_owner, approved, created_at DESC)"
            )
            try:
                self.memory._conn.execute(
                    "CREATE TABLE IF NOT EXISTS experience_meta (meta_key TEXT PRIMARY KEY, meta_val TEXT NOT NULL)"
                )
                self.memory._conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS experience_fts USING fts5(
                        experience_id UNINDEXED,
                        session_owner UNINDEXED,
                        search_text
                    )
                    """
                )
                self._fts_enabled = True
                # R19.6 transactional FTS5 backfill: index any pre-existing R18.8 rows missing from experience_fts!
                missing = self.memory._conn.execute(
                    """
                    SELECT e.experience_id, e.session_owner, e.user_intent, e.user_correction, e.feedback_label
                    FROM experience_records e
                    LEFT JOIN experience_fts f ON f.experience_id = e.experience_id
                    WHERE f.experience_id IS NULL
                    """
                ).fetchall()
                if missing:
                    self.memory._conn.executemany(
                        "INSERT INTO experience_fts(experience_id, session_owner, search_text) VALUES (?, ?, ?)",
                        [
                            (
                                str(r["experience_id"]),
                                str(r["session_owner"]),
                                f"{r['user_intent']} {r['user_correction']} {r['feedback_label']}".strip(),
                            )
                            for r in missing
                        ],
                    )
                self.memory._conn.execute(
                    "INSERT OR REPLACE INTO experience_meta(meta_key, meta_val) VALUES ('fts_schema_version', '2')"
                )
            except Exception:
                self._fts_enabled = False
            self.memory._conn.commit()

    def verify_fts_integrity(self) -> dict[str, Any]:
        """Confirm `experience_records` and `experience_fts` stay 1:1 in sync."""
        if not self._fts_enabled:
            return {"fts_enabled": False, "in_sync": True}
        with self.memory._lock:
            n_main = int(self.memory._conn.execute("SELECT COUNT(*) FROM experience_records").fetchone()[0])
            n_fts = int(self.memory._conn.execute("SELECT COUNT(*) FROM experience_fts").fetchone()[0])
        return {"fts_enabled": True, "main_count": n_main, "fts_count": n_fts, "in_sync": n_main == n_fts}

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
        turn_id: str = "",
        turn_context: TurnContext | None = None,
        auth_is_owner: bool = False,
    ) -> ExperienceRecord:
        owner = (turn_context.principal_id if turn_context is not None else (session_owner or "guest")).strip().lower()
        if owner not in {"owner", "guest"}:
            owner = "guest"
        eid = f"exp_{uuid.uuid4().hex[:10]}"
        ts = created_at or _now_iso()
        safe_intent = redact_sensitive_text(user_intent, max_len=400)
        safe_fail = redact_sensitive_text(failure_reason, max_len=300)
        safe_corr = redact_sensitive_text(user_correction, max_len=400)
        ctx = _redact_obj(context or {})
        seq = _redact_obj(action_sequence or [])
        conf = max(0.0, min(1.0, float(confidence)))

        is_auth_owner = (turn_context.is_owner_authorized if turn_context is not None else bool(auth_is_owner))
        eff_approved = bool(approved and is_auth_owner and owner == "owner" and verified_outcome == "verified")
        with self.memory._lock:
            self.memory._conn.execute(
                """
                INSERT INTO experience_records (
                    experience_id, session_owner, user_intent, context_json, action_sequence_json,
                    verified_outcome, failure_reason, user_correction, feedback_label,
                    confidence, source_provenance, approved, created_at, last_used_at, turn_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?)
                """,
                (
                    eid, owner, safe_intent,
                    json.dumps(ctx, ensure_ascii=False),
                    json.dumps(seq, ensure_ascii=False),
                    verified_outcome[:80], safe_fail, safe_corr,
                    feedback_label[:60], conf, source_provenance[:60],
                    1 if eff_approved else 0, ts, (turn_id or "")[:40],
                ),
            )
            if self._fts_enabled:
                stxt = f"{safe_intent} {safe_corr} {feedback_label}".strip()
                self.memory._conn.execute(
                    "INSERT INTO experience_fts(experience_id, session_owner, search_text) VALUES (?, ?, ?)",
                    (eid, owner, stxt),
                )
            self.memory._conn.commit()
        return ExperienceRecord(
            experience_id=eid, session_owner=owner, user_intent=safe_intent, context=ctx,
            action_sequence=seq, verified_outcome=verified_outcome, failure_reason=safe_fail,
            user_correction=safe_corr, feedback_label=feedback_label, confidence=conf,
            effective_confidence=compute_decayed_confidence(conf, ts),
            source_provenance=source_provenance, approved=eff_approved, created_at=ts, last_used_at="", turn_id=turn_id,
        )

    def _row_to_rec(self, r: Any) -> ExperienceRecord:
        conf = float(r["confidence"])
        ts = str(r["created_at"])
        keys = set(r.keys()) if hasattr(r, "keys") else set()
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
            turn_id=str(r["turn_id"]) if "turn_id" in keys else "",
        )

    def list_experiences(
        self,
        *,
        session_owner: str = "owner",
        include_unapproved: bool = True,
        limit: int = 200,
    ) -> list[ExperienceRecord]:
        owner = (session_owner or "guest").strip().lower()
        clause = "WHERE session_owner = ?" + ("" if include_unapproved else " AND approved = 1")
        with self.memory._lock:
            rows = self.memory._conn.execute(
                f"SELECT * FROM experience_records {clause} ORDER BY created_at DESC LIMIT ?",
                (owner, max(1, min(500, int(limit)))),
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
        q_toks = [t for t in re.findall(r"[a-z0-9\u0900-\u097F]+", (query or "").lower()) if len(t) >= 2]
        if not q_toks:
            return []
        owner = (session_owner or "guest").strip().lower()
        candidates: list[ExperienceRecord] = []

        # Fast FTS5 indexed pre-filter avoids full-table scans on 1,000–10,000+ records!
        if self._fts_enabled:
            fts_q = " OR ".join(f'"{t}"' for t in q_toks[:8])
            appr_clause = "AND e.approved = 1" if approved_only else ""
            try:
                with self.memory._lock:
                    rows = self.memory._conn.execute(
                        f"""
                        SELECT e.* FROM experience_fts f
                        JOIN experience_records e ON e.experience_id = f.experience_id
                        WHERE f.experience_fts MATCH ? AND e.session_owner = ? {appr_clause}
                        ORDER BY e.created_at DESC LIMIT 80
                        """,
                        (fts_q, owner),
                    ).fetchall()
                candidates = [self._row_to_rec(r) for r in rows]
            except Exception:
                candidates = []

        if not candidates:
            candidates = self.list_experiences(session_owner=owner, include_unapproved=not approved_only, limit=150)

        q_set = set(q_toks)
        scored: list[tuple[float, ExperienceRecord]] = []
        for rec in candidates:
            blob = f"{rec.user_intent} {rec.user_correction} {rec.feedback_label}".lower()
            r_toks = {t for t in re.findall(r"[a-z0-9\u0900-\u097F]+", blob) if len(t) >= 2}
            inter = len(q_set & r_toks)
            if inter > 0:
                overlap = inter / float(len(q_set))
                corr_boost = 1.25 if rec.user_correction else 1.0
                scored.append((overlap * rec.effective_confidence * corr_boost, rec))
        scored.sort(key=lambda item: -item[0])
        return [rec for _, rec in scored[: max(1, limit)]]

    def format_experiences_for_prompt(self, query: str, *, session_owner: str = "owner", token_budget: int = 200) -> str:
        """Bounded context formatter returning concise approved experiences within token budget."""
        recs = self.retrieve_relevant_experiences(query, session_owner=session_owner, limit=5, approved_only=True)
        if not recs:
            return ""
        max_chars = max(80, int(token_budget * 3.5))
        lines: list[str] = []
        used = 0
        for r in recs:
            line = f"- {r.user_intent}: {r.user_correction or r.verified_outcome}"
            if used + len(line) > max_chars:
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines)

    def set_approval(
        self,
        experience_id: str,
        *,
        approved: bool,
        turn_context: TurnContext | None = None,
        auth_is_owner: bool | None = None,
    ) -> bool:
        """Strictly owner-authenticated approval; REFUSES approving failed/unverified records!"""
        _require_owner_auth(turn_context, auth_is_owner)
        with self.memory._lock:
            row = self.memory._conn.execute(
                "SELECT session_owner, verified_outcome FROM experience_records WHERE experience_id = ?",
                (experience_id,),
            ).fetchone()
            if row is None:
                return False
            if str(row["session_owner"]) != "owner":
                raise PermissionError("Guest experiences cannot be approved for owner learning.")
            if approved and str(row["verified_outcome"]) != "verified":
                raise ValueError("Only verified experiences can be approved as positive workflows.")
            cur = self.memory._conn.execute(
                "UPDATE experience_records SET approved = ? WHERE experience_id = ? AND session_owner = 'owner'",
                (1 if approved else 0, experience_id),
            )
            self.memory._conn.commit()
            return cur.rowcount > 0

    def delete_experience(
        self,
        experience_id: str,
        *,
        turn_context: TurnContext | None = None,
        auth_is_owner: bool | None = None,
    ) -> bool:
        _require_owner_auth(turn_context, auth_is_owner)
        with self.memory._lock:
            cur = self.memory._conn.execute(
                "DELETE FROM experience_records WHERE experience_id = ? AND session_owner = 'owner'",
                (experience_id,),
            )
            if self._fts_enabled:
                self.memory._conn.execute("DELETE FROM experience_fts WHERE experience_id = ?", (experience_id,))
            self.memory._conn.commit()
            return cur.rowcount > 0

    def record_feedback_report(
        self,
        category: str,
        detail: str,
        *,
        user_intent: str = "",
        turn_id: str = "",
        context: dict[str, Any] | None = None,
        turn_context: TurnContext | None = None,
        session_owner: str = "owner",
    ) -> ExperienceRecord:
        cat = (category or "").strip().lower()
        if cat not in FEEDBACK_CATEGORIES:
            raise ValueError(f"Feedback category must be one of {sorted(FEEDBACK_CATEGORIES)}")
        return self.record_experience(
            user_intent=user_intent or cat,
            session_owner=session_owner,
            context=context,
            verified_outcome="user_reported_issue",
            failure_reason=detail,
            user_correction=detail,
            feedback_label=cat,
            confidence=1.0,
            source_provenance="owner_feedback_ui",
            approved=False,
            turn_id=turn_id,
            turn_context=turn_context,
        )

    def propose_skill_from_experience(
        self,
        experience_id: str,
        skill_name: str,
        proc_store: ProceduralSkillStore,
        *,
        turn_context: TurnContext | None = None,
        auth_is_owner: bool | None = None,
    ) -> ProceduralSkill:
        """Promote ONLY verified, owner-approved owner experiences into UNAPPROVED skill proposals."""
        _require_owner_auth(turn_context, auth_is_owner)
        with self.memory._lock:
            row = self.memory._conn.execute(
                "SELECT * FROM experience_records WHERE experience_id = ?",
                (experience_id,),
            ).fetchone()
        if row is None:
            raise ValueError(f"Experience '{experience_id}' not found.")
        rec = self._row_to_rec(row)
        if rec.session_owner != "owner":
            raise PermissionError("Guest experiences cannot authorize reusable owner skills.")
        if rec.verified_outcome != "verified":
            raise ValueError("Failed or unverified experiences cannot be converted into reusable skills.")
        if not rec.approved:
            raise ValueError("Experience must be owner-approved before proposing a reusable skill.")
        if not rec.action_sequence:
            raise ValueError("Experience has no action sequence to convert into a skill.")
        return proc_store.save_discovered_skill(skill_name, rec.action_sequence, trigger_phrases=[rec.user_intent])
