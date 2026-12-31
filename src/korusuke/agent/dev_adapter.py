"""Phase 42: Strictly allowlisted, non-shell developer workflow adapter scoped to approved project roots."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys

ALLOWED_DEV_ACTIONS: dict[str, tuple[str, ...]] = {
    "git_status": ("git", "status", "--short", "--branch"),
    "git_diff_stat": ("git", "diff", "--stat"),
    "pytest_collect": (sys.executable, "-m", "pytest", "--collect-only", "-q"),
}


@dataclass(frozen=True)
class DevActionResult:
    ok: bool
    action: str
    exit_code: int
    output: str
    error: str = ""


def _is_within_approved_root(target: Path, approved_roots: list[Path]) -> bool:
    resolved = target.resolve()
    for root in approved_roots:
        try:
            resolved.relative_to(root.resolve())
            return True
        except ValueError:
            continue
    return False


def run_allowlisted_dev_action(
    action: str,
    project_dir: Path,
    approved_roots: list[Path],
    *,
    timeout_seconds: float = 30.0,
) -> DevActionResult:
    """Execute ONLY strictly allowlisted read/verify developer commands (`shell=False`).

    Refuses arbitrary commands, dependency installs, pushes, deletions, and unapproved paths.
    """
    key = (action or "").strip().lower()
    if key not in ALLOWED_DEV_ACTIONS:
        return DevActionResult(False, key, -1, "", f"Action '{key}' is not in the allowlisted developer commands.")
    if not project_dir.is_dir():
        return DevActionResult(False, key, -1, "", f"Project directory does not exist: {project_dir}")
    if not _is_within_approved_root(project_dir, approved_roots):
        return DevActionResult(False, key, -1, "", "Blocked: project directory is outside approved workspace roots.")

    cmd = list(ALLOWED_DEV_ACTIONS[key])
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(project_dir.resolve()),
            shell=False,
            capture_output=True,
            text=True,
            timeout=max(1.0, float(timeout_seconds)),
        )
        out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()[:4000]
        return DevActionResult(proc.returncode == 0, key, proc.returncode, out)
    except subprocess.TimeoutExpired:
        return DevActionResult(False, key, -1, "", f"Command '{key}' timed out after {timeout_seconds:.0f}s.")
    except Exception as exc:
        return DevActionResult(False, key, -1, "", str(exc))
