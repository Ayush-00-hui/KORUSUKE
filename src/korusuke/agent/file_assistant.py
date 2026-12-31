"""Scoped local file assistant with controlled CRUD, Recycle Bin deletion, and strict security guards."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pdf", ".docx", ".doc", ".txt", ".md", ".rtf",
        ".pptx", ".ppt", ".xlsx", ".xls", ".csv",
        ".py", ".js", ".ts", ".jsx", ".tsx", ".json", ".yaml", ".yml", ".toml", ".html", ".css",
        ".png", ".jpg", ".jpeg", ".webp",
        ".mp3", ".wav", ".ogg", ".flac",
    }
)
WRITABLE_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md", ".csv", ".json", ".py", ".docx"})

_FORBIDDEN_PARTS: frozenset[str] = frozenset(
    {
        ".ssh", ".aws", ".gnupg", ".kube", ".docker",
        "appdata", "cookies", "keychain", "credential", "credentials",
        "browser", "chrome", "firefox", "edge", "brave",
        "login data", "web data", "local state", "wallet",
        "windows", "system32", "program files", "program files (x86)", "programdata",
    }
)
_FORBIDDEN_NAMES: frozenset[str] = frozenset(
    {".env", "id_rsa", "id_ed25519", "agent_token", "cookies.sqlite", "login data", "key4.db"}
)
_FORBIDDEN_SUFFIXES: frozenset[str] = frozenset({".pem", ".key", ".pfx", ".p12", ".kdbx", ".sqlite-wal", ".exe", ".dll", ".sys", ".bat", ".ps1"})

OpenerFunc = Callable[[Path], None]


def _default_opener(path: Path) -> None:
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
        "windows", "system32", "program files", "program files (x86)",
    }
)


def _is_forbidden_root(path: Path) -> bool:
    for part in path.parts:
        if part.lower() in _FORBIDDEN_ROOT_PARTS:
            return True
    return False


class ScopedFileAssistant:
    """Controlled file search & management strictly confined to user-approved directories."""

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
            Path.home() / "Downloads",
        ]
        self.approved_roots: list[Path] = []
        for d in raw_dirs:
            try:
                p = Path(d).expanduser().resolve()
                if p == p.parent or p == Path.home().resolve() or _is_forbidden_root(p):
                    continue
                if p.is_dir():
                    self.approved_roots.append(p)
            except OSError:
                continue
        self.allowed_extensions = {e.lower() for e in allowed_extensions}
        self._opener: OpenerFunc = opener or _default_opener
        self._max_scan_entries = max(50, max_scan_entries)

    def _resolve_relative_to_default(self, raw_path: str | Path) -> Path:
        p = Path(raw_path).expanduser()
        if not p.is_absolute() and self.approved_roots:
            return self.approved_roots[0] / p
        return p

    def is_within_scope(self, candidate: str | Path) -> tuple[bool, Path | str]:
        """Resolve symlinks and verify candidate strictly resides inside an approved root."""
        if not str(candidate or "").strip():
            return False, "Path cannot be empty."
        raw = Path(candidate).expanduser()
        if ".." in raw.parts:
            return False, "Path traversal ('..') is not allowed."
        if not raw.is_absolute() and self.approved_roots:
            raw = self.approved_roots[0] / raw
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
                return False, "Access to sensitive/credential/system paths is prohibited."
            return True, resolved
        if _is_forbidden_path(resolved):
            return False, "Access to sensitive/credential/system paths is prohibited."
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

    def find_folders(self, query: str = "", limit: int = 15) -> list[dict[str, str]]:
        q = query.strip().lower()
        tokens = [tok for tok in re.split(r"[\s_\-]+", q) if tok] if q else []
        results: list[dict[str, str]] = []
        scanned = 0
        for root in self.approved_roots:
            for dirpath, dirnames, _ in os.walk(root, followlinks=False):
                dirnames[:] = [
                    d for d in dirnames
                    if not d.startswith(".") and d.lower() not in _FORBIDDEN_PARTS and d.lower() != "node_modules"
                ]
                for dname in dirnames:
                    scanned += 1
                    if scanned > self._max_scan_entries:
                        return results
                    full = Path(dirpath) / dname
                    if full.is_symlink():
                        continue
                    if tokens and not all(tok in dname.lower() for tok in tokens):
                        continue
                    ok, resolved = self.is_within_scope(full)
                    if ok and isinstance(resolved, Path):
                        results.append({"name": resolved.name, "path": str(resolved)})
                        if len(results) >= limit:
                            return results
        return results

    def recent_documents(self, limit: int = 10) -> list[dict[str, str]]:
        """List recent Windows documents strictly filtered to user-approved directories."""
        if not sys.platform.startswith("win"):
            return []
        recent_dir = Path(os.getenv("APPDATA", "")) / "Microsoft" / "Windows" / "Recent"
        if not recent_dir.is_dir():
            return []
        hits: list[dict[str, str]] = []
        try:
            import pythoncom
            import win32com.client

            pythoncom.CoInitialize()
            shell = win32com.client.Dispatch("WScript.Shell")
            try:
                lnks = sorted(recent_dir.glob("*.lnk"), key=lambda p: p.stat().st_mtime, reverse=True)
                for lnk in lnks[:50]:
                    try:
                        target = str(shell.CreateShortcut(str(lnk)).TargetPath or "").strip()
                        if not target:
                            continue
                        ok, resolved = self.is_within_scope(target)
                        if ok and isinstance(resolved, Path) and resolved.is_file():
                            hits.append({"name": resolved.name, "path": str(resolved), "folder": str(resolved.parent)})
                            if len(hits) >= limit:
                                break
                    except Exception:
                        continue
            finally:
                shell = None
                pythoncom.CoUninitialize()
        except Exception as exc:
            logger.debug("Recent documents check failed: %s", exc)
        return hits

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
        target = self._resolve_relative_to_default(path)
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

    def create_folder(self, path: str | Path) -> tuple[bool, str]:
        ok, resolved_or_err = self.is_within_scope(path)
        if not ok or not isinstance(resolved_or_err, Path):
            return False, str(resolved_or_err)
        try:
            resolved_or_err.mkdir(parents=True, exist_ok=True)
            return True, f"Created folder: {resolved_or_err}"
        except Exception as exc:
            return False, f"Could not create folder: {exc}"

    def create_document(self, path: str | Path, content: str = "", confirmed_overwrite: bool = False) -> tuple[bool, str, bool]:
        """Create a safe document inside approved_dirs. Returns (ok, message, needs_confirmation)."""
        ok, resolved_or_err = self.is_within_scope(path)
        if not ok or not isinstance(resolved_or_err, Path):
            return False, str(resolved_or_err), False
        ext = resolved_or_err.suffix.lower()
        if not ext:
            resolved_or_err = resolved_or_err.with_suffix(".txt")
            ext = ".txt"
        if ext not in WRITABLE_EXTENSIONS:
            return False, f"Creating '{ext}' files is not permitted (allowed: {', '.join(sorted(WRITABLE_EXTENSIONS))}).", False
        if resolved_or_err.exists() and not confirmed_overwrite:
            return False, f"File '{resolved_or_err.name}' already exists. Confirm before overwriting.", True
        try:
            resolved_or_err.parent.mkdir(parents=True, exist_ok=True)
            if ext == ".docx":
                from docx import Document

                doc = Document()
                for line in content.splitlines() or [""]:
                    doc.add_paragraph(line)
                doc.save(str(resolved_or_err))
            else:
                resolved_or_err.write_text(content, encoding="utf-8")
            return True, f"Created document: {resolved_or_err}", False
        except Exception as exc:
            return False, f"Could not create document: {exc}", False

    def copy_file(self, src: str | Path, dst: str | Path, confirmed_overwrite: bool = False) -> tuple[bool, str, bool]:
        ok_s, r_src = self.is_within_scope(src)
        if not ok_s or not isinstance(r_src, Path):
            return False, f"Source rejected: {r_src}", False
        if r_src in self.approved_roots:
            return False, "Cannot rename an approved root directory.", False
        if not r_src.is_file():
            return False, f"Source file not found: {r_src.name}", False
        ok_d, r_dst = self.is_within_scope(dst)
        if not ok_d or not isinstance(r_dst, Path):
            return False, f"Destination rejected: {r_dst}", False
        if r_dst.is_dir():
            r_dst = r_dst / r_src.name
        if r_dst.suffix.lower() not in self.allowed_extensions:
            return False, f"Destination extension '{r_dst.suffix}' is not allowlisted.", False
        if r_dst.exists() and not confirmed_overwrite:
            return False, f"Destination '{r_dst.name}' exists. Confirm before overwriting.", True
        try:
            r_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(r_src, r_dst)
            return True, f"Copied '{r_src.name}' -> '{r_dst}'.", False
        except Exception as exc:
            return False, f"Copy failed: {exc}", False

    def move_file(self, src: str | Path, dst: str | Path, confirmed_overwrite: bool = False) -> tuple[bool, str, bool]:
        ok_s, r_src = self.is_within_scope(src)
        if not ok_s or not isinstance(r_src, Path):
            return False, f"Source rejected: {r_src}", False
        if r_src in self.approved_roots:
            return False, "Cannot rename an approved root directory.", False
        if not r_src.exists():
            return False, f"Source not found: {r_src.name}", False
        ok_d, r_dst = self.is_within_scope(dst)
        if not ok_d or not isinstance(r_dst, Path):
            return False, f"Destination rejected: {r_dst}", False
        if r_dst.is_dir():
            r_dst = r_dst / r_src.name
        if r_dst.exists() and not confirmed_overwrite:
            return False, f"Destination '{r_dst.name}' exists. Confirm before overwriting.", True
        try:
            r_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(r_src), str(r_dst))
            return True, f"Moved '{r_src.name}' -> '{r_dst}'.", False
        except Exception as exc:
            return False, f"Move failed: {exc}", False

    def rename_file(self, src: str | Path, new_name: str, confirmed_overwrite: bool = False) -> tuple[bool, str, bool]:
        clean_name = Path(new_name).name
        if not clean_name or clean_name != new_name.strip() or ".." in clean_name:
            return False, "New name must be a plain filename without path separators.", False
        ok_s, r_src = self.is_within_scope(src)
        if not ok_s or not isinstance(r_src, Path):
            return False, f"Source rejected: {r_src}", False
        if r_src in self.approved_roots:
            return False, "Cannot rename an approved root directory.", False
        if not r_src.exists():
            return False, f"Source not found: {r_src.name}", False
        target = r_src.with_name(clean_name)
        ok_d, r_dst = self.is_within_scope(target)
        if not ok_d or not isinstance(r_dst, Path):
            return False, f"Target name rejected: {r_dst}", False
        if r_dst.exists() and not confirmed_overwrite:
            return False, f"Target '{r_dst.name}' already exists. Confirm before overwriting.", True
        try:
            r_src.rename(r_dst)
            return True, f"Renamed '{r_src.name}' -> '{r_dst.name}'.", False
        except Exception as exc:
            return False, f"Rename failed: {exc}", False

    def delete_to_recycle_bin(self, path: str | Path, confirmed: bool = False) -> tuple[bool, str, bool]:
        ok, resolved_or_err = self.is_within_scope(path)
        if not ok or not isinstance(resolved_or_err, Path):
            return False, str(resolved_or_err), False
        if not resolved_or_err.exists():
            return False, f"Path not found: {resolved_or_err.name}", False
        if not confirmed:
            return False, f"Confirm moving '{resolved_or_err.name}' to Recycle Bin.", True
        try:
            from send2trash import send2trash

            send2trash(str(resolved_or_err))
            return True, f"Moved '{resolved_or_err.name}' to Recycle Bin.", False
        except Exception as exc:
            return False, f"Recycle Bin deletion failed: {exc}", False


def find_duplicate_files_in_approved_roots(
    approved_roots: list[Path],
    *,
    max_files: int = 500,
    max_file_bytes: int = 25 * 1024 * 1024,
) -> list[list[str]]:
    """Fast size-grouped SHA-256 duplicate finder strictly bounded to approved roots (skips symlinks & forbidden files)."""
    by_size: dict[int, list[Path]] = {}
    scanned = 0
    for root in approved_roots:
        r_res = root.resolve()
        if not r_res.is_dir():
            continue
        for p in r_res.rglob("*"):
            if scanned >= max_files:
                break
            if p.is_symlink() or not p.is_file():
                continue
            rel_p = p.relative_to(r_res)
            if rel_p.name.lower() in _FORBIDDEN_NAMES or rel_p.name.lower().startswith(".env.") or rel_p.suffix.lower() in _FORBIDDEN_SUFFIXES:
                continue
            if any(part.lower() in {".ssh", ".aws", ".gnupg", ".kube", "cookies", "keychain", "credentials", "wallet"} for part in rel_p.parts):
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size <= 0 or st.st_size > max_file_bytes:
                continue
            scanned += 1
            by_size.setdefault(st.st_size, []).append(p)

    dups: list[list[str]] = []
    for _sz, paths in by_size.items():
        if len(paths) < 2:
            continue
        by_hash: dict[str, list[str]] = {}
        for p in paths:
            h = hashlib.sha256()
            try:
                with p.open("rb") as fh:
                    while chunk := fh.read(65536):
                        h.update(chunk)
            except OSError:
                continue
            by_hash.setdefault(h.hexdigest(), []).append(str(p))
        for group in by_hash.values():
            if len(group) >= 2:
                dups.append(sorted(group))
    return sorted(dups)
