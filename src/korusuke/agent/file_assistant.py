"""Scoped read-only local file assistant with strict directory, symlink, and secret guards."""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

# Supported safe file extensions for search/open.
ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf", ".docx", ".doc", ".txt", ".md", ".rtf",
        ".pptx", ".ppt", ".xlsx", ".xls", ".csv",
        ".py", ".js", ".ts", ".jsx", ".tsx", ".json", ".yaml", ".yml", ".toml", ".html", ".css",
        ".png", ".jpg", ".jpeg", ".webp",
        ".mp3", ".wav", ".ogg", ".flac",
    }
)

# Forbidden directory/filename substrings protecting credentials & browser profiles.
_FORBIDDEN_PARTS: frozenset[str] = frozenset(
    {
        ".ssh", ".aws", ".gnupg", ".kube", ".docker",
        "appdata", "cookies", "keychain", "credential", "credentials",
        "browser", "chrome", "firefox", "edge", "brave",
        "login data", "web data", "local state", "wallet",
    }
)
_FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {".env", "id_rsa", "id_ed25519", "agent_token", "cookies.sqlite", "login data", "key4.db"}
)
_FORBIDDEN_SUFFIXES: frozenset[str] = frozenset({".pem", ".key", ".pfx", ".p12", ".kdbx", ".sqlite-wal"})

OpenerFunc = Callable[[Path], None]


def _default_opener(path: Path) -> None:
    """Open an approved file or folder using OS-native safe APIs (no shell)."""
    if sys.platform.startswith("win"):
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)], shell=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        subprocess.Popen(["xdg-open", str(path)], shell=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _is_forbidden_path(path: Path) -> bool:
    name_low = path.name.lower()
    if name_low in _FORBIDDEN_NAMES:
        return True
    if name_low.startswith(".env."):
        return True
    if path.suffix.lower() in _FORBIDDEN_SUFFIXES:
        return True
    for part in path.parts:
        if part.lower() in _FORBIDDEN_PARTS:
            return True
    return False


_FORBIDDEN_ROOT_PARTS: frozenset[str] = frozenset(
    {
        ".ssh", ".aws", ".gnupg", ".kube", ".docker",
        "cookies", "keychain", "credential", "credentials",
        "browser", "chrome", "firefox", "edge", "brave",
        "login data", "web data", "local state", "wallet",
    }
)


def _is_forbidden_root(path: Path) -> bool:
    for part in path.parts:
        if part.lower() in _FORBIDDEN_ROOT_PARTS:
            return True
    return False


class ScopedFileAssistant:
    """Read-only / open-only file search strictly confined to user-approved directories."""

    def __init__(
        self,
        approved_dirs: list[str | Path] | None = None,
        allowed_extensions: frozenset[str] = ALLOWED_EXTENSIONS,
        opener: OpenerFunc | None = None,
        max_scan_entries: int = 3000,
    ) -> None:
        raw_dirs = approved_dirs if approved_dirs is not None else [
            Path.home() / "Documents",
            Path.home() / "Desktop",
            Path.home() / "Music",
        ]
        self.approved_roots: list[Path] = []
        for d in raw_dirs:
            try:
                p = Path(d).expanduser().resolve()
                # Never allow filesystem root, home root, or forbidden credential folders.
                if p == p.parent or p == Path.home().resolve() or _is_forbidden_root(p):
                    continue
                if p.is_dir():
                    self.approved_roots.append(p)
            except OSError:
                continue
        self.allowed_extensions = {e.lower() for e in allowed_extensions}
        self._opener: OpenerFunc = opener or _default_opener
        self._max_scan_entries = max(50, max_scan_entries)

    def is_within_scope(self, candidate: str | Path) -> tuple[bool, Path | str]:
        """Resolve symlinks and verify candidate strictly resides inside an approved root."""
        raw = Path(candidate).expanduser()
        if ".." in raw.parts:
            return False, "Path traversal ('..') is not allowed."
        try:
            resolved = raw.resolve(strict=False)
        except OSError as exc:
            return False, f"Invalid path: {exc}"

        for root in self.approved_roots:
            try:
                rel = resolved.relative_to(root)
            except ValueError:
                continue
            if _is_forbidden_path(rel):
                return False, "Access to sensitive/credential paths is prohibited."
            return True, resolved
        if _is_forbidden_path(resolved):
            return False, "Access to sensitive/credential paths is prohibited."
        return False, "Path is outside all user-approved directories."

    def find_files(
        self,
        query: str = "",
        extension: str | None = None,
        limit: int = 15,
    ) -> list[dict[str, str]]:
        """Search approved directories safely (skips symlinks escaping scope & forbidden dirs)."""
        q = query.strip().lower()
        ext_filter = ""
        if extension:
            ext_filter = extension.strip().lower()
            if ext_filter and not ext_filter.startswith("."):
                ext_filter = "." + ext_filter
            if ext_filter not in self.allowed_extensions:
                return []

        tokens = [tok for tok in re.split(r"[\s_\-]+", q) if tok] if q else []
        results: list[dict[str, str]] = []
        scanned = 0
        max_results = max(1, min(50, int(limit)))

        for root in self.approved_roots:
            for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
                # Prune hidden/forbidden subdirectories for speed and safety.
                dirnames[:] = [
                    d for d in dirnames
                    if not d.startswith(".") and d.lower() not in _FORBIDDEN_PARTS and d.lower() != "node_modules"
                ]
                for fname in filenames:
                    scanned += 1
                    if scanned > self._max_scan_entries:
                        return results
                    full = Path(dirpath) / fname
                    if full.is_symlink():
                        continue
                    ext = full.suffix.lower()
                    if ext not in self.allowed_extensions:
                        continue
                    if ext_filter and ext != ext_filter:
                        continue
                    low_name = fname.lower()
                    if tokens and not all(tok in low_name for tok in tokens):
                        continue
                    ok, resolved = self.is_within_scope(full)
                    if not ok or not isinstance(resolved, Path):
                        continue
                    results.append(
                        {
                            "name": resolved.name,
                            "path": str(resolved),
                            "folder": str(resolved.parent),
                            "ext": ext,
                        }
                    )
                    if len(results) >= max_results:
                        return results
        return results

    def open_file(self, path: str | Path) -> tuple[bool, str]:
        ok, resolved_or_err = self.is_within_scope(path)
        if not ok or not isinstance(resolved_or_err, Path):
            return False, str(resolved_or_err)
        if not resolved_or_err.is_file():
            return False, f"File not found: {resolved_or_err.name}"
        if resolved_or_err.suffix.lower() not in self.allowed_extensions:
            return False, f"File extension '{resolved_or_err.suffix}' is not on the allowlist."
        try:
            self._opener(resolved_or_err)
            return True, f"Opened file: {resolved_or_err.name}"
        except Exception as exc:
            return False, f"Could not open file: {exc}"

    def open_folder(self, path: str | Path) -> tuple[bool, str]:
        target = Path(path)
        if target.is_file():
            target = target.parent
        ok, resolved_or_err = self.is_within_scope(target)
        if not ok or not isinstance(resolved_or_err, Path):
            return False, str(resolved_or_err)
        if not resolved_or_err.is_dir():
            return False, f"Folder not found: {resolved_or_err}"
        try:
            self._opener(resolved_or_err)
            return True, f"Opened folder: {resolved_or_err}"
        except Exception as exc:
            return False, f"Could not open folder: {exc}"
