"""Reflective Self-Correction Engine: extracts structured lessons from plan failures and applies bounded mitigations."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from typing import Any

from korusuke.core.planner import ExecutionPlan, PlanLifecycleState, PlanStep
from korusuke.memory import MemoryManager, _now_iso, _tokenize


@dataclass(frozen=True)
class ReflectionLesson:
    id: str
    goal_pattern: str
    failed_tool: str
    failure_reason: str
    lesson: str
    mitigation: dict[str, Any]
    hits: int
    created_at: str


class ReflectionEngine:
    """Learns bounded operational adjustments (e.g. cold-start wait timeouts) from failed/partial plans."""

    def __init__(self, memory: MemoryManager) -> None:
        self.memory = memory

    def record_plan_outcome(self, plan: ExecutionPlan) -> list[ReflectionLesson]:
        if plan.state not in {PlanLifecycleState.PARTIAL, PlanLifecycleState.FAILED}:
            return []

        created: list[ReflectionLesson] = []
        for s in plan.steps:
            res = plan.step_results.get(s.id)
            if res is None or res.ok:
                continue
            reason = (res.message or "").strip()
            low_r = reason.lower()
            mitigation: dict[str, Any] = {}
            if s.tool == "wait_for_app" and ("timed out" in low_r or "waiting" in low_r):
                app_name = str(s.args.get("app") or "").strip().lower()
                cur_t = float(s.args.get("timeout_seconds", 6.0))
                new_t = round(min(14.0, cur_t + 3.0), 1)
                lesson = f"App '{app_name or 'target'}' timed out at {cur_t:.1f}s during cold start; increase wait_for_app timeout to {new_t:.1f}s."
                mitigation = {"tool": "wait_for_app", "app": app_name, "timeout_seconds": new_t}
            elif s.tool in {"open_discovered_app", "spotify_control"} and "not found" in low_r:
                lesson = f"Executable/window lookup failed for '{s.name}': {reason[:120]}"
                mitigation = {"tool": s.tool, "verify_catalog": True}
            else:
                lesson = f"Step '{s.name}' ({s.tool}) failed: {reason[:160]}"

            created.append(
                self._upsert_lesson(
                    goal_pattern=plan.goal[:120],
                    failed_tool=s.tool,
                    failure_reason=reason[:240],
                    lesson=lesson,
                    mitigation=mitigation,
                )
            )
        return created

    def record_user_correction(self, original_request: str, corrected_instruction: str) -> ReflectionLesson:
        return self._upsert_lesson(
            goal_pattern=original_request[:120],
            failed_tool="routing",
            failure_reason=f"User corrected instruction to '{corrected_instruction[:120]}'",
            lesson=f"When user says '{original_request[:80]}', prefer '{corrected_instruction[:100]}'.",
            mitigation={"corrected_to": corrected_instruction[:160]},
        )

    def _upsert_lesson(
        self,
        *,
        goal_pattern: str,
        failed_tool: str,
        failure_reason: str,
        lesson: str,
        mitigation: dict[str, Any],
    ) -> ReflectionLesson:
        now = _now_iso()
        lid = f"ref_{uuid.uuid4().hex[:8]}"
        mit_json = json.dumps(mitigation, ensure_ascii=False)
        with self.memory._lock:
            existing = self.memory._conn.execute(
                """
                SELECT id, hits, created_at FROM reflection_lessons
                WHERE failed_tool = ? AND lower(lesson) = lower(?)
                LIMIT 1
                """,
                (failed_tool, lesson),
            ).fetchone()
            if existing:
                lid = str(existing["id"])
                hits = int(existing["hits"]) + 1
                created_at = str(existing["created_at"])
                self.memory._conn.execute(
                    "UPDATE reflection_lessons SET hits = ?, mitigation_json = ?, failure_reason = ? WHERE id = ?",
                    (hits, mit_json, failure_reason, lid),
                )
            else:
                hits = 1
                created_at = now
                self.memory._conn.execute(
                    """
                    INSERT INTO reflection_lessons
                        (id, goal_pattern, failed_tool, failure_reason, lesson, mitigation_json, hits, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (lid, goal_pattern, failed_tool, failure_reason, lesson, mit_json, now),
                )
            self.memory._conn.commit()
        return ReflectionLesson(
            id=lid,
            goal_pattern=goal_pattern,
            failed_tool=failed_tool,
            failure_reason=failure_reason,
            lesson=lesson,
            mitigation=mitigation,
            hits=hits,
            created_at=created_at,
        )

    def get_relevant_lessons(self, goal_text: str, *, limit: int = 5) -> list[ReflectionLesson]:
        q_tokens = _tokenize(goal_text)
        with self.memory._lock:
            rows = self.memory._conn.execute(
                "SELECT * FROM reflection_lessons ORDER BY hits DESC, created_at DESC LIMIT 60"
            ).fetchall()
        scored: list[tuple[float, ReflectionLesson]] = []
        for r in rows:
            txt = f"{r['goal_pattern']} {r['failed_tool']} {r['lesson']}"
            ov = len(q_tokens & _tokenize(txt))
            if ov > 0 or not q_tokens:
                scored.append(
                    (
                        ov + min(1.0, int(r["hits"]) * 0.2),
                        ReflectionLesson(
                            id=str(r["id"]),
                            goal_pattern=str(r["goal_pattern"]),
                            failed_tool=str(r["failed_tool"]),
                            failure_reason=str(r["failure_reason"]),
                            lesson=str(r["lesson"]),
                            mitigation=json.loads(r["mitigation_json"] or "{}"),
                            hits=int(r["hits"]),
                            created_at=str(r["created_at"]),
                        ),
                    )
                )
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:limit]]

    def apply_mitigations(self, goal_text: str, steps: list[PlanStep]) -> list[PlanStep]:
        """Safely tune step parameters (such as cold-start wait timeouts) using recorded reflection lessons."""
        lessons = self.get_relevant_lessons(goal_text, limit=8)
        if not lessons:
            return steps
        timeout_overrides: dict[str, float] = {}
        for les in lessons:
            mit = les.mitigation
            if mit.get("tool") == "wait_for_app" and mit.get("timeout_seconds"):
                app_k = str(mit.get("app") or "").lower()
                timeout_overrides[app_k] = max(timeout_overrides.get(app_k, 0.0), float(mit["timeout_seconds"]))

        for st in steps:
            if st.tool == "wait_for_app":
                app_k = str(st.args.get("app") or "").lower()
                if app_k in timeout_overrides:
                    st.args["timeout_seconds"] = min(14.0, max(float(st.args.get("timeout_seconds", 6.0)), timeout_overrides[app_k]))
        return steps

    def format_for_prompt(self, goal_text: str) -> str:
        lessons = self.get_relevant_lessons(goal_text, limit=3)
        if not lessons:
            return ""
        return "Lessons from past runs:\n" + "\n".join(f"- {l.lesson}" for l in lessons)
