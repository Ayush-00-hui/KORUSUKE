"""Dynamic Windows application discovery, searchable catalog, fuzzy matching, and safe launcher."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from enum import Enum
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

_CREATE_NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0

_EXCLUDED_TOKENS = (
    "uninstall",
    "unins000",
    "setup",
    "installer",
    "updater",
    "update.exe",
    "crashreporter",
    "cmd.exe",
    "powershell",
    "pwsh",
    "wscript",
    "cscript",
    "mshta",
    "regedit",
    "rundll32",
    "msiexec",
)

_AUMID_RE = re.compile(r"^[A-Za-z0-9_.\-!{}()\\ ]+$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")


class AppCategory(str, Enum):
    SYSTEM = "system"
    BROWSERS = "browsers"
    EDITORS = "editors"
    COMMUNICATION = "communication"
    MEDIA = "media"
    PRODUCTIVITY = "productivity"
    GAMES = "games"
    UTILITIES = "utilities"
    PROJECTS = "projects"
    OTHER = "other"


DEFAULT_TRUSTED_CATEGORIES: tuple[str, ...] = (
    AppCategory.SYSTEM.value,
    AppCategory.BROWSERS.value,
    AppCategory.EDITORS.value,
    AppCategory.COMMUNICATION.value,
    AppCategory.MEDIA.value,
    AppCategory.PRODUCTIVITY.value,
    AppCategory.PROJECTS.value,
)

_CATEGORY_KEYWORDS: dict[AppCategory, tuple[str, ...]] = {
    AppCategory.BROWSERS: ("chrome", "firefox", "edge", "brave", "opera", "vivaldi", "arc"),
    AppCategory.EDITORS: ("visual studio code", "vscode", "cursor", "antigravity", "pycharm", "intellij", "android studio", "sublime", "notepad++", "arduino", "blender", "davinci"),
    AppCategory.COMMUNICATION: ("discord", "whatsapp", "telegram", "slack", "teams", "zoom", "outlook", "thunderbird", "mail", "claude"),
    AppCategory.MEDIA: ("spotify", "vlc", "music", "media player", "obs", "audacity", "photos", "camera", "mpc"),
    AppCategory.PRODUCTIVITY: ("word", "excel", "powerpoint", "onenote", "notion", "obsidian", "acrobat", "pdf", "notepad", "calculator", "clock", "libreoffice", "photoshop", "gimp", "figma"),
    AppCategory.GAMES: ("steam", "epic games", "riot", "xbox", "battle.net", "ea app", "ubisoft", "minecraft", "valorant", "counter-strike", "armoury crate"),
    AppCategory.SYSTEM: ("file explorer", "explorer", "settings", "task manager", "snipping tool", "paint"),
    AppCategory.UTILITIES: ("7-zip", "winrar", "anydesk", "cpu-z", "hwinfo", "everything"),
}

_BUILTIN_ALIASES: dict[str, tuple[str, ...]] = {
    "visual studio code": ("vscode", "vs code", "code"),
    "google chrome": ("chrome", "google"),
    "brave": ("brave browser",),
    "microsoft edge": ("edge",),
    "whatsapp": ("whats app", "wa"),
    "discord": ("discord app",),
    "steam": ("steam client",),
    "adobe photoshop": ("photoshop", "ps"),
    "calculator": ("calc",),
    "notepad": ("notes app",),
    "file explorer": ("explorer", "files"),
    "clock": ("alarms", "timer app"),
}


def _slugify(name: str) -> str:
    return _SLUG_RE.sub("_", name.strip().lower()).strip("_")


def _categorize(name: str, target: str = "", source: str = "") -> AppCategory:
    if source == "steam":
        return AppCategory.GAMES
    if source == "project":
        return AppCategory.PROJECTS
    low = f"{name} {target}".lower()
    for cat, kws in _CATEGORY_KEYWORDS.items():
        if any(kw in low for kw in kws):
            return cat
    return AppCategory.OTHER


def _is_excluded(name: str, target: str) -> bool:
    low = f"{name} {target}".lower()
    return any(tok in low for tok in _EXCLUDED_TOKENS)


def _aliases_for(name: str) -> tuple[str, ...]:
    low = name.strip().lower()
    aliases: list[str] = [low]
    for canon, al in _BUILTIN_ALIASES.items():
        if canon in low or low == canon:
            aliases.extend(al)
    # Strip trailing version numbers (e.g. "Blender 5.3" -> "blender")
    stripped = re.sub(r"\s+\d+(?:\.\d+)*$", "", low).strip()
    if stripped and stripped != low:
        aliases.append(stripped)
    return tuple(dict.fromkeys(aliases))


@dataclass
class DiscoveredApp:
    app_id: str
    name: str
    source: str                 # start_menu | store_uwp | registry | steam | portable | configured | project
    category: AppCategory
    launch_kind: str            # exe | uwp_aumid | project
    target: str                 # executable path, UWP AUMID, or project folder
    args: list[str] = field(default_factory=list)
    aliases: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class AppMatch:
    app: DiscoveredApp
    score: float
    reason: str


class DynamicAppCatalog:
    """Discovers Windows apps safely, supports fuzzy/alias search, and enforces approval rules."""

    def __init__(
        self,
        configured_apps: dict[str, list[str]] | None = None,
        portable_apps: dict[str, str] | None = None,
        projects: dict[str, str] | None = None,
        approved_apps: set[str] | None = None,
        trusted_categories: set[str] | None = None,
        launcher: Callable[[list[str]], None] | None = None,
    ) -> None:
        self._configured_apps = configured_apps or {}
        self._portable_apps = portable_apps or {}
        self._projects = projects or {}
        self.approved_app_ids: set[str] = {a.strip().lower() for a in (approved_apps or set())}
        self.trusted_categories: set[str] = (
            {c.strip().lower() for c in trusted_categories}
            if trusted_categories is not None
            else set(DEFAULT_TRUSTED_CATEGORIES)
        )
        self._launcher = launcher or self._default_launcher
        self._lock = threading.RLock()
        self._apps: dict[str, DiscoveredApp] = {}
        self._last_scan_at = 0.0

    @staticmethod
    def _default_launcher(argv: list[str]) -> None:
        # Strip Electron/VS Code host env vars so child Electron apps (e.g. VS Code) launch GUI windows normally.
        env = os.environ.copy()
        env.pop("ELECTRON_RUN_AS_NODE", None)
        env.pop("VSCODE_IPC_HOOK", None)
        subprocess.Popen(
            argv,
            shell=False,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def set_projects(self, projects: dict[str, str]) -> None:
        with self._lock:
            self._projects = dict(projects)
            self._last_scan_at = 0.0

    def is_approved(self, app: DiscoveredApp) -> bool:
        if app.app_id in self.approved_app_ids or app.name.lower() in self.approved_app_ids:
            return True
        return app.category.value in self.trusted_categories

    def approve_app(self, app_id: str) -> None:
        self.approved_app_ids.add(app_id.strip().lower())

    def revoke_app(self, app_id: str) -> None:
        self.approved_app_ids.discard(app_id.strip().lower())

    def list_apps(self, category: str | None = None, refresh: bool = False) -> list[DiscoveredApp]:
        self.ensure_scanned(force=refresh)
        with self._lock:
            items = list(self._apps.values())
        if category:
            cat_low = category.strip().lower()
            items = [a for a in items if a.category.value == cat_low]
        return sorted(items, key=lambda a: a.name.lower())

    def ensure_scanned(self, force: bool = False) -> None:
        now = time.monotonic()
        with self._lock:
            if not force and self._apps and (now - self._last_scan_at) < 120.0:
                return
        discovered = self._scan_all()
        with self._lock:
            self._apps = discovered
            self._last_scan_at = time.monotonic()

    def _scan_all(self) -> dict[str, DiscoveredApp]:
        catalog: dict[str, DiscoveredApp] = {}

        def _register(app: DiscoveredApp) -> None:
            if _is_excluded(app.name, app.target):
                return
            existing = catalog.get(app.app_id)
            # Prefer exe over uwp_aumid if same app_id, unless configured explicitly.
            if existing is None or (app.source == "configured") or (existing.launch_kind == "uwp_aumid" and app.launch_kind == "exe"):
                catalog[app.app_id] = app

        # 1. Explicitly configured apps (always highest precedence)
        for name, argv in self._configured_apps.items():
            if not argv:
                continue
            exe = argv[0]
            resolved = shutil.which(exe) or exe
            slug = _slugify(name)
            _register(
                DiscoveredApp(
                    app_id=slug,
                    name=name.title(),
                    source="configured",
                    category=_categorize(name, resolved, "configured"),
                    launch_kind="exe",
                    target=resolved,
                    args=list(argv[1:]),
                    aliases=_aliases_for(name),
                )
            )

        # 2. Portable apps
        for name, raw_path in self._portable_apps.items():
            p = Path(raw_path).expanduser()
            if p.is_file() and p.suffix.lower() in {".exe", ".lnk"}:
                slug = _slugify(name)
                _register(
                    DiscoveredApp(
                        app_id=slug,
                        name=name.strip(),
                        source="portable",
                        category=_categorize(name, str(p), "portable"),
                        launch_kind="exe",
                        target=str(p.resolve()),
                        aliases=_aliases_for(name),
                    )
                )

        # 3. Configured development projects
        for name, raw_path in self._projects.items():
            p = Path(raw_path).expanduser()
            slug = _slugify(name)
            _register(
                DiscoveredApp(
                    app_id=f"project_{slug}",
                    name=f"{name} (Project)",
                    source="project",
                    category=AppCategory.PROJECTS,
                    launch_kind="project",
                    target=str(p),
                    aliases=(name.lower(), f"{name.lower()} project"),
                )
            )

        if sys.platform.startswith("win"):
            for app in self._scan_start_menu_shortcuts():
                _register(app)
            for app in self._scan_registry_app_paths():
                _register(app)
            for app in self._scan_start_apps_uwp():
                _register(app)
            for app in self._scan_steam_games():
                _register(app)

        return catalog

    @staticmethod
    def _scan_start_menu_shortcuts() -> list[DiscoveredApp]:
        results: list[DiscoveredApp] = []
        roots = [
            Path(os.getenv("PROGRAMDATA", r"C:\ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
            Path(os.getenv("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        ]
        try:
            import pythoncom
            import win32com.client

            pythoncom.CoInitialize()
            shell = win32com.client.Dispatch("WScript.Shell")
            try:
                for root in roots:
                    if not root.is_dir():
                        continue
                    for lnk in root.rglob("*.lnk"):
                        try:
                            sc = shell.CreateShortcut(str(lnk))
                            target = str(sc.TargetPath or "").strip()
                            if not target or not os.path.isfile(target):
                                continue
                            if not target.lower().endswith(".exe"):
                                continue
                            display = lnk.stem.strip()
                            if _is_excluded(display, target):
                                continue
                            results.append(
                                DiscoveredApp(
                                    app_id=_slugify(display),
                                    name=display,
                                    source="start_menu",
                                    category=_categorize(display, target, "start_menu"),
                                    launch_kind="exe",
                                    target=target,
                                    aliases=_aliases_for(display),
                                )
                            )
                        except Exception:
                            continue
                        finally:
                            sc = None
            finally:
                sc = None
                shell = None
                pythoncom.CoUninitialize()
        except Exception as exc:
            logger.debug("Start menu shortcut scan failed: %s", exc)
        return results

    @staticmethod
    def _scan_registry_app_paths() -> list[DiscoveredApp]:
        results: list[DiscoveredApp] = []
        try:
            import winreg

            subkey = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
            for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
                try:
                    with winreg.OpenKey(hive, subkey) as k:
                        i = 0
                        while True:
                            try:
                                exe_name = winreg.EnumKey(k, i)
                                i += 1
                            except OSError:
                                break
                            try:
                                with winreg.OpenKey(k, exe_name) as ek:
                                    val, _ = winreg.QueryValueEx(ek, "")
                                    target = str(val or "").strip().strip('"')
                                    if target and os.path.isfile(target) and target.lower().endswith(".exe"):
                                        disp = Path(exe_name).stem.replace("_", " ").title()
                                        if not _is_excluded(disp, target):
                                            results.append(
                                                DiscoveredApp(
                                                    app_id=_slugify(disp),
                                                    name=disp,
                                                    source="registry",
                                                    category=_categorize(disp, target, "registry"),
                                                    launch_kind="exe",
                                                    target=target,
                                                    aliases=_aliases_for(Path(exe_name).stem),
                                                )
                                            )
                            except OSError:
                                continue
                except OSError:
                    continue
        except Exception as exc:
            logger.debug("Registry App Paths scan failed: %s", exc)
        return results

    @staticmethod
    def _scan_start_apps_uwp() -> list[DiscoveredApp]:
        results: list[DiscoveredApp] = []
        ps = shutil.which("powershell")
        if not ps:
            return results
        try:
            proc = subprocess.run(
                [ps, "-NoProfile", "-NonInteractive", "-Command", "Get-StartApps | ConvertTo-Json -Compress"],
                shell=False,
                capture_output=True,
                text=True,
                timeout=6.0,
                creationflags=_CREATE_NO_WINDOW,
            )
            raw = (proc.stdout or "").strip()
            if not raw:
                return results
            items = json.loads(raw)
            if isinstance(items, dict):
                items = [items]
            for item in items:
                name = str(item.get("Name") or "").strip()
                appid = str(item.get("AppID") or "").strip()
                if not name or not appid or _is_excluded(name, appid):
                    continue
                if not _AUMID_RE.match(appid):
                    continue
                # If AppID points directly to an existing exe path, launch as exe.
                if appid.lower().endswith(".exe") and os.path.isfile(appid):
                    lkind = "exe"
                else:
                    lkind = "uwp_aumid"
                results.append(
                    DiscoveredApp(
                        app_id=_slugify(name),
                        name=name,
                        source="store_uwp",
                        category=_categorize(name, appid, "store_uwp"),
                        launch_kind=lkind,
                        target=appid,
                        aliases=_aliases_for(name),
                    )
                )
        except Exception as exc:
            logger.debug("Get-StartApps scan failed: %s", exc)
        return results

    @staticmethod
    def _scan_steam_games() -> list[DiscoveredApp]:
        results: list[DiscoveredApp] = []
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as k:
                steam_path, _ = winreg.QueryValueEx(k, "SteamPath")
            steam_dir = Path(str(steam_path))
            steam_exe = steam_dir / "steam.exe"
            if not steam_exe.is_file():
                return results
            steamapps = steam_dir / "steamapps"
            if steamapps.is_dir():
                for acf in steamapps.glob("appmanifest_*.acf"):
                    try:
                        txt = acf.read_text(encoding="utf-8", errors="ignore")
                        m_id = re.search(r'"appid"\s+"(\d+)"', txt)
                        m_name = re.search(r'"name"\s+"([^"]+)"', txt)
                        if m_id and m_name:
                            gname = m_name.group(1).strip()
                            gid = m_id.group(1).strip()
                            results.append(
                                DiscoveredApp(
                                    app_id=_slugify(gname),
                                    name=gname,
                                    source="steam",
                                    category=AppCategory.GAMES,
                                    launch_kind="exe",
                                    target=str(steam_exe),
                                    args=["-applaunch", gid],
                                    aliases=_aliases_for(gname),
                                )
                            )
                    except OSError:
                        continue
        except Exception:
            pass
        return results

    def search(self, query: str, limit: int = 8) -> list[AppMatch]:
        """Fuzzy + alias search over discovered applications."""
        self.ensure_scanned()
        q = query.strip().lower()
        if not q:
            return [AppMatch(app=a, score=1.0, reason="all") for a in self.list_apps()[:limit]]

        q_slug = _slugify(q)
        matches: list[AppMatch] = []
        with self._lock:
            apps = list(self._apps.values())

        for app in apps:
            best = 0.0
            reason = ""
            name_low = app.name.lower()
            if q == name_low or q_slug == app.app_id or q in app.aliases:
                best, reason = 1.0, "exact"
            elif name_low.startswith(q) or any(al.startswith(q) for al in app.aliases):
                best, reason = 0.92, "prefix"
            elif q in name_low or any(q in al for al in app.aliases):
                best, reason = 0.85, "substring"
            else:
                ratio = max(
                    [SequenceMatcher(None, q, name_low).ratio()]
                    + [SequenceMatcher(None, q, al).ratio() for al in app.aliases]
                )
                if ratio >= 0.82:
                    best, reason = round(ratio, 3), "fuzzy"
            if best > 0.0:
                matches.append(AppMatch(app=app, score=best, reason=reason))

        matches.sort(key=lambda m: (m.score, m.app.source == "configured", m.app.launch_kind == "exe"), reverse=True)
        return matches[:limit]

    def resolve_and_launch(self, query: str) -> tuple[bool, str, list[DiscoveredApp]]:
        """Resolve an app by name/alias, verify approval & target path, and launch safely."""
        hits = self.search(query, limit=5)
        if not hits:
            return False, f"No installed application matching '{query}' was found.", []

        top = hits[0]
        # Check ambiguity when top matches have close non-exact scores.
        if top.score < 0.99 and len(hits) > 1 and (top.score - hits[1].score) <= 0.06 and hits[1].score >= 0.78:
            cands = [h.app for h in hits[:3]]
            names = ", ".join(f"{c.name} [{c.category.value}]" for c in cands)
            return False, f"Multiple apps match '{query}': {names}. Which one should I open?", cands

        app = top.app
        if not self.is_approved(app):
            return (
                False,
                f"'{app.name}' (category={app.category.value}) is not approved yet. "
                f"Approve it in PC Access settings (Ctrl+,) or '/pc approve {app.app_id}'.",
                [app],
            )

        return self.launch_discovered(app)

    def launch_discovered(self, app: DiscoveredApp) -> tuple[bool, str, list[DiscoveredApp]]:
        if _is_excluded(app.name, app.target):
            return False, f"Blocked launching excluded executable '{app.name}'.", [app]
        try:
            if app.launch_kind == "exe":
                if not os.path.isfile(app.target) and not shutil.which(app.target):
                    return False, f"Executable not found for '{app.name}': {app.target}", [app]
                self._launcher([app.target, *app.args])
                return True, f"Launched {app.name}.", [app]
            if app.launch_kind == "uwp_aumid":
                if not _AUMID_RE.match(app.target):
                    return False, f"Invalid Store AppID for '{app.name}'.", [app]
                self._launcher(["explorer.exe", f"shell:AppsFolder\\{app.target}"])
                return True, f"Launched {app.name}.", [app]
            if app.launch_kind == "project":
                p = Path(app.target)
                if not p.is_dir():
                    return False, f"Project folder does not exist: {p}", [app]
                code_bin = shutil.which("code") or shutil.which("code.cmd")
                if code_bin:
                    self._launcher([code_bin, str(p)])
                    return True, f"Opened project '{app.name}' in VS Code.", [app]
                self._launcher(["explorer.exe", str(p)])
                return True, f"Opened project folder '{app.name}'.", [app]
            return False, f"Unsupported launch kind '{app.launch_kind}'.", [app]
        except Exception as exc:
            return False, f"Failed launching '{app.name}': {exc}", [app]
