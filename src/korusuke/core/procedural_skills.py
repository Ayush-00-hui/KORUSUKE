"""Procedural Skill Memory: storing and replaying verified multi-step workflows (Phase 4.1 Group B)."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any

from korusuke.core.planner import ExecutionPlan, GoalPlanner, PlanStep
from korusuke.memory import MemoryManager, _now_iso
from korusuke.security import PROHIBITED_COMMAND_NAMES

_SAVE_WORKFLOW_RE = re.compile(
    r"^\s*(?:save|remember)\s+(?:this|the\s+last|that)\s+(?:workflow|plan|skill|sequence)\s+as\s+['\"]?([a-zA-Z0-9_ -]{2,40})['\"]?\s*[.?!]*$",
    re.IGNORECASE,
)
_RUN_SKILL_PREFIX_RE = re.compile(
    r"^\s*(?:run|execute|start|trigger)\s+(?:my\s+)?(?:saved\s+)?(?:(?:workflow|skill|macro)\s+)?['\"]?([a-zA-Z0-9_ -]{2,40})['\"]?\s*[.?!]*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ProceduralSkill:
    skill_id: str
    name: str
    trigger_phrases: list[str]
    steps: list[dict[str, Any]]
    success_count: int
    failure_count: int
    last_used_at: str
    confidence: float
    approved: bool
    created_at: str


class ProceduralSkillStore:
    """Stores verified multi-step plans in SQLite so KORUSUKE can replay successful routines deterministically."""

    def __init__(self, memory: MemoryManager) -> None:
        self.memory = memory

    @staticmethod
    def _validate_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
        clean: list[dict[str, Any]] = []
        for idx, st in enumerate(steps[: GoalPlanner.MAX_STEPS], start=1):
            if not isinstance(st, dict):
                continue
            tool = str(st.get("tool") or "").strip()
            if not tool or tool.lower() in PROHIBITED_COMMAND_NAMES or tool.lower() in {"shell", "powershell", "cmd", "exec"}:
                raise ValueError(f"Prohibited tool '{tool}' cannot be stored in procedural skill memory.")
            args = st.get("args") if isinstance(st.get("args"), dict) else {}
            clean.append(
                {
                    "id": str(st.get("id") or f"s{idx}"),
                    "name": str(st.get("name") or tool),
                    "tool": tool,
                    "args": dict(args),
                    "depends_on": list(st.get("depends_on") or []),
                    "idempotent": bool(st.get("idempotent", False)),
                    "max_retries": int(st.get("max_retries", 0)),
                    "requires_approval": bool(st.get("requires_approval", False)),
                    "condition": str(st.get("condition") or "on_success"),
                    "expected_outcome": str(st.get("expected_outcome") or ""),
                    "verification_condition": str(st.get("verification_condition") or ""),
                }
            )
        if not clean:
            raise ValueError("Procedural skill requires at least one validated step.")
        return clean

    def save_skill(
        self,
        name: str,
        steps: list[dict[str, Any]],
        *,
        trigger_phrases: list[str] | None = None,
        approved: bool = True,
    ) -> ProceduralSkill:
        clean_name = " ".join((name or "").strip().lower().split())
        if not clean_name:
            raise ValueError("Skill name cannot be empty.")
        valid_steps = self._validate_steps(steps)
        triggers = sorted({clean_name} | {" ".join(t.strip().lower().split()) for t in (trigger_phrases or []) if t.strip()})
        now = _now_iso()
        skill_id = f"skill_{uuid.uuid4().hex[:8]}"

        with self.memory._lock:
            existing = self.memory._conn.execute(
                "SELECT skill_id, success_count, failure_count, last_used_at, confidence, created_at FROM procedural_skills WHERE name = ?",
                (clean_name,),
            ).fetchone()
            if existing:
                skill_id = str(existing["skill_id"])
                created_at = str(existing["created_at"])
                succ = int(existing["success_count"])
                fail = int(existing["failure_count"])
                used = str(existing["last_used_at"])
                conf = float(existing["confidence"])
                self.memory._conn.execute(
                    """
                    UPDATE procedural_skills
                    SET trigger_phrases_json = ?, steps_json = ?, approved = ?
                    WHERE skill_id = ?
                    """,
                    (json.dumps(triggers, ensure_ascii=False), json.dumps(valid_steps, ensure_ascii=False), 1 if approved else 0, skill_id),
                )
            else:
                created_at, succ, fail, used, conf = now, 0, 0, "", 1.0
                self.memory._conn.execute(
                    """
                    INSERT INTO procedural_skills
                        (skill_id, name, trigger_phrases_json, steps_json, success_count, failure_count, last_used_at, confidence, approved, created_at)
                    VALUES (?, ?, ?, ?, 0, 0, '', 1.0, ?, ?)
                    """,
                    (skill_id, clean_name, json.dumps(triggers, ensure_ascii=False), json.dumps(valid_steps, ensure_ascii=False), 1 if approved else 0, now),
                )
            self.memory._conn.commit()

        # Also index in categorized long_term_memories for semantic discoverability.
        self.memory.save_memory_item(
            category="procedural",
            key=f"skill_{clean_name.replace(' ', '_')}",
            value=f"{clean_name}: " + " -> ".join(s["name"] for s in valid_steps),
            source="procedural_store",
            provenance="verified_workflow",
            confidence=conf,
            verified=True,
        )
        return ProceduralSkill(
            skill_id=skill_id,
            name=clean_name,
            trigger_phrases=triggers,
            steps=valid_steps,
            success_count=succ,
            failure_count=fail,
            last_used_at=used,
            confidence=conf,
            approved=approved,
            created_at=created_at,
        )

    def save_discovered_skill(
        self,
        name: str,
        steps: list[dict[str, Any]],
        *,
        trigger_phrases: list[str] | None = None,
    ) -> ProceduralSkill:
        """Cache a newly verified workflow in REVIEWABLE state (approved=False — never auto-grants permissions)."""
        return self.save_skill(name, steps, trigger_phrases=trigger_phrases, approved=False)

    def list_pending_skills(self) -> list[dict[str, Any]]:
        """Return reviewable candidate skills awaiting owner approval."""
        with self.memory._lock:
            rows = self.memory._conn.execute(
                "SELECT skill_id, name, trigger_phrases_json, steps_json, approved, created_at FROM procedural_skills WHERE approved = 0 ORDER BY created_at DESC"
            ).fetchall()
        return [
            {
                "skill_id": str(r["skill_id"]),
                "name": str(r["name"]),
                "triggers": json.loads(r["trigger_phrases_json"] or "[]"),
                "steps": json.loads(r["steps_json"] or "[]"),
                "approved": False,
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]

    def set_skill_approval(self, name: str, *, approved: bool) -> bool:
        """Owner-controlled approve/disable toggle — learned skills NEVER self-approve."""
        clean_name = " ".join((name or "").strip().lower().split())
        with self.memory._lock:
            cur = self.memory._conn.execute(
                "UPDATE procedural_skills SET approved = ? WHERE name = ?",
                (1 if approved else 0, clean_name),
            )
            self.memory._conn.commit()
            return cur.rowcount > 0

    def delete_skill(self, name: str) -> bool:
        clean_name = " ".join((name or "").strip().lower().split())
        with self.memory._lock:
            cur = self.memory._conn.execute("DELETE FROM procedural_skills WHERE name = ?", (clean_name,))
            self.memory._conn.commit()
            return cur.rowcount > 0

    def save_plan_as_skill(self, name: str, plan: ExecutionPlan, *, trigger_phrases: list[str] | None = None) -> ProceduralSkill:
        steps = [
            {
                "id": s.id,
                "name": s.name,
                "tool": s.tool,
                "args": dict(s.args),
                "depends_on": list(s.depends_on),
                "idempotent": s.idempotent,
                "max_retries": s.max_retries,
                "requires_approval": s.requires_approval,
                "condition": s.condition,
                "expected_outcome": s.expected_outcome,
                "verification_condition": s.verification_condition,
            }
            for s in plan.steps
        ]
        return self.save_skill(name, steps, trigger_phrases=trigger_phrases, approved=True)

    def list_skills(self, *, approved_only: bool = False) -> list[ProceduralSkill]:
        clause = "WHERE approved = 1" if approved_only else ""
        with self.memory._lock:
            rows = self.memory._conn.execute(
                f"SELECT * FROM procedural_skills {clause} ORDER BY success_count DESC, name ASC"
            ).fetchall()
        return [
            ProceduralSkill(
                skill_id=str(r["skill_id"]),
                name=str(r["name"]),
                trigger_phrases=json.loads(r["trigger_phrases_json"]),
                steps=json.loads(r["steps_json"]),
                success_count=int(r["success_count"]),
                failure_count=int(r["failure_count"]),
                last_used_at=str(r["last_used_at"]),
                confidence=float(r["confidence"]),
                approved=bool(r["approved"]),
                created_at=str(r["created_at"]),
            )
            for r in rows
        ]

    def match_command(self, text: str) -> ProceduralSkill | None:
        cleaned = " ".join((text or "").strip().lower().split())
        if not cleaned:
            return None
        m_run = _RUN_SKILL_PREFIX_RE.match(cleaned)
        target = " ".join(m_run.group(1).lower().split()) if m_run else cleaned
        for sk in self.list_skills(approved_only=True):
            if sk.name == target or target in sk.trigger_phrases or cleaned in sk.trigger_phrases:
                return sk
        return None

    def build_replay_plan(self, skill: ProceduralSkill, planner: GoalPlanner) -> ExecutionPlan:
        plan_steps = [
            PlanStep(
                id=str(s["id"]),
                name=str(s["name"]),
                tool=str(s["tool"]),
                args=dict(s.get("args") or {}),
                depends_on=tuple(s.get("depends_on") or ()),
                idempotent=bool(s.get("idempotent", False)),
                max_retries=int(s.get("max_retries", 0)),
                requires_approval=bool(s.get("requires_approval", False)),
                condition=str(s.get("condition") or "on_success"),
                expected_outcome=str(s.get("expected_outcome") or ""),
                verification_condition=str(s.get("verification_condition") or ""),
            )
            for s in skill.steps
        ]
        plan = planner.create_plan(f"Procedural skill: {skill.name}", plan_steps)
        plan.is_compound = True
        return plan

    def record_outcome(self, skill_id: str, success: bool) -> None:
        now = _now_iso()
        with self.memory._lock:
            row = self.memory._conn.execute(
                "SELECT success_count, failure_count FROM procedural_skills WHERE skill_id = ?",
                (skill_id,),
            ).fetchone()
            if not row:
                return
            succ = int(row["success_count"]) + (1 if success else 0)
            fail = int(row["failure_count"]) + (0 if success else 1)
            total = max(1, succ + fail)
            conf = round(max(0.2, min(1.0, (succ + 1.0) / (total + 1.0))), 3)
            self.memory._conn.execute(
                """
                UPDATE procedural_skills
                SET success_count = ?, failure_count = ?, last_used_at = ?, confidence = ?
                WHERE skill_id = ?
                """,
                (succ, fail, now, conf, skill_id),
            )
            self.memory._conn.commit()

    def delete_skill(self, name: str) -> bool:
        clean_name = " ".join((name or "").strip().lower().split())
        with self.memory._lock:
            cur = self.memory._conn.execute("DELETE FROM procedural_skills WHERE name = ?", (clean_name,))
            self.memory._conn.commit()
        self.memory.delete_info(f"skill_{clean_name.replace(' ', '_')}")
        return cur.rowcount > 0

    @staticmethod
    def parse_save_skill_request(text: str) -> str | None:
        m = _SAVE_WORKFLOW_RE.match((text or "").strip())
        return " ".join(m.group(1).strip().split()) if m else None
