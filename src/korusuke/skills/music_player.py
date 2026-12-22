"""Lightweight local music player skill using pygame.mixer (lazy init, approved dir only)."""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from korusuke.models import PermissionLevel, TaskName, TaskResult
from korusuke.skills.base import Skill, SkillSpec

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = frozenset({".mp3", ".wav", ".ogg", ".flac"})


class AudioPlaybackBackend(ABC):
    """Thin abstraction over pygame.mixer.music for testability and portability."""

    @abstractmethod
    def load_and_play(self, file_path: Path, volume: float) -> None: ...

    @abstractmethod
    def pause(self) -> None: ...

    @abstractmethod
    def resume(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    def set_volume(self, volume: float) -> None: ...

    @abstractmethod
    def is_playing(self) -> bool: ...


class PygameMixerBackend(AudioPlaybackBackend):
    """Lazy pygame.mixer.music backend — initializes audio hardware only on first play()."""

    def __init__(self) -> None:
        self._initialized = False

    def _ensure_init(self) -> None:
        if self._initialized:
            return
        import pygame

        if not pygame.mixer.get_init():
            pygame.mixer.init()
        self._initialized = True

    def load_and_play(self, file_path: Path, volume: float) -> None:
        import pygame

        self._ensure_init()
        pygame.mixer.music.load(str(file_path))
        pygame.mixer.music.set_volume(max(0.0, min(1.0, volume)))
        pygame.mixer.music.play()

    def pause(self) -> None:
        import pygame

        if self._initialized:
            pygame.mixer.music.pause()

    def resume(self) -> None:
        import pygame

        if self._initialized:
            pygame.mixer.music.unpause()

    def stop(self) -> None:
        import pygame

        if self._initialized:
            pygame.mixer.music.stop()
            try:
                pygame.mixer.music.unload()
            except Exception:
                pass

    def set_volume(self, volume: float) -> None:
        import pygame

        if self._initialized:
            pygame.mixer.music.set_volume(max(0.0, min(1.0, volume)))

    def is_playing(self) -> bool:
        import pygame

        if not self._initialized or not pygame.mixer.get_init():
            return False
        return bool(pygame.mixer.music.get_busy())


class LocalMusicPlayer:
    """Thread-safe local music player restricted strictly to an approved directory."""

    def __init__(
        self,
        music_dir: str | Path | None = None,
        volume: int = 70,
        backend: AudioPlaybackBackend | None = None,
    ) -> None:
        base = Path(music_dir).expanduser() if music_dir else (Path.home() / "Music")
        self.music_dir = base.resolve()
        self._volume = max(0, min(100, int(volume)))
        self._backend: AudioPlaybackBackend = backend or PygameMixerBackend()
        self._lock = threading.RLock()
        self._tracks: list[Path] = []
        self._index: int = 0
        self._state: str = "stopped"  # stopped | playing | paused

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def volume(self) -> int:
        with self._lock:
            return self._volume

    @property
    def current_track(self) -> Path | None:
        with self._lock:
            if not self._tracks or self._state == "stopped":
                return None
            return self._tracks[self._index % len(self._tracks)]

    def status_label(self) -> str:
        with self._lock:
            if self._state == "playing":
                return "play"
            if self._state == "paused":
                return "pause"
            return "off"

    def scan_tracks(self) -> list[Path]:
        """List approved audio files inside music_dir (prevents directory traversal)."""
        if not self.music_dir.is_dir():
            with self._lock:
                self._tracks = []
            return []
        found: list[Path] = []
        for item in sorted(self.music_dir.iterdir()):
            try:
                resolved = item.resolve()
                resolved.relative_to(self.music_dir)
            except (OSError, ValueError):
                continue
            if resolved.is_file() and resolved.suffix.lower() in SUPPORTED_EXTENSIONS:
                found.append(resolved)
        with self._lock:
            self._tracks = found
            if found:
                self._index %= len(found)
        return list(found)

    def _resolve_requested_track(self, query: str) -> int | None:
        q = query.strip().lower()
        for idx, p in enumerate(self._tracks):
            if q in p.name.lower():
                return idx
        return None

    def play(self, query: str | None = None) -> tuple[bool, str]:
        tracks = self.scan_tracks()
        if not tracks:
            return False, f"No supported audio files (.mp3/.wav/.ogg/.flac) found in {self.music_dir}."
        with self._lock:
            if query:
                matched = self._resolve_requested_track(query)
                if matched is None:
                    return False, f"No track matching '{query}' found in {self.music_dir}."
                self._index = matched
            target = self._tracks[self._index]
            vol = self._volume / 100.0
        try:
            self._backend.load_and_play(target, vol)
        except Exception as exc:
            logger.warning("Music playback failed for %s: %s", target, exc)
            with self._lock:
                self._state = "stopped"
            return False, f"Could not play '{target.name}': {exc}"
        with self._lock:
            self._state = "playing"
        return True, f"Playing: {target.name} (vol {self._volume}%)"

    def pause(self) -> tuple[bool, str]:
        with self._lock:
            if self._state != "playing":
                return False, "No music is currently playing."
            self._backend.pause()
            self._state = "paused"
            return True, f"Paused: {self._tracks[self._index].name}"

    def resume(self) -> tuple[bool, str]:
        with self._lock:
            if self._state != "paused":
                return False, "Music is not paused."
            self._backend.resume()
            self._state = "playing"
            return True, f"Resumed: {self._tracks[self._index].name}"

    def stop(self) -> tuple[bool, str]:
        with self._lock:
            was = self._state
            self._state = "stopped"
        try:
            self._backend.stop()
        except Exception:
            pass
        return True, "Music stopped." if was != "stopped" else "Music is already stopped."

    def next_track(self) -> tuple[bool, str]:
        if not self.scan_tracks():
            return False, f"No tracks found in {self.music_dir}."
        with self._lock:
            self._index = (self._index + 1) % len(self._tracks)
            target_name = self._tracks[self._index].name
        return self.play(target_name)

    def prev_track(self) -> tuple[bool, str]:
        if not self.scan_tracks():
            return False, f"No tracks found in {self.music_dir}."
        with self._lock:
            self._index = (self._index - 1) % len(self._tracks)
            target_name = self._tracks[self._index].name
        return self.play(target_name)

    def set_volume(self, volume: int) -> tuple[bool, str]:
        clamped = max(0, min(100, int(volume)))
        with self._lock:
            self._volume = clamped
        try:
            self._backend.set_volume(clamped / 100.0)
        except Exception:
            pass
        return True, f"Music volume set to {clamped}%."

    def status_text(self) -> str:
        with self._lock:
            track = self._tracks[self._index].name if (self._tracks and self._state != "stopped") else "none"
            return f"Music: {self._state} | track={track} | vol={self._volume}% | dir={self.music_dir}"


class MusicSkill(Skill):
    """Policy-gated local music player skill."""

    _SPEC = SkillSpec(
        name="music_control",
        task_name=TaskName.MUSIC_CONTROL,
        description="Control local audio playback inside the configured music directory.",
        arguments={"action": "play|pause|resume|next|prev|stop|volume|status|list", "track": "optional", "volume": "0..100"},
        permission=PermissionLevel.LOW_RISK,
    )

    def __init__(self, player: LocalMusicPlayer) -> None:
        self.player = player

    @property
    def spec(self) -> SkillSpec:
        return self._SPEC

    def validate_args(self, args: dict[str, Any]) -> tuple[bool, dict[str, Any] | str]:
        action = str(args.get("action", "status")).strip().lower()
        allowed = {"play", "pause", "resume", "next", "prev", "stop", "volume", "status", "list"}
        if action not in allowed:
            return False, f"Unknown music action '{action}'. Allowed: {', '.join(sorted(allowed))}."
        clean: dict[str, Any] = {"action": action}
        if action == "play" and args.get("track") is not None:
            t = str(args["track"]).strip()
            if ".." in t or "/" in t or "\\" in t:
                return False, "Track name cannot contain path separators."
            clean["track"] = t[:120]
        if action == "volume":
            if isinstance(args.get("volume"), bool):
                return False, "Volume must be an integer 0..100."
            try:
                v = int(args["volume"])
            except (KeyError, TypeError, ValueError):
                return False, "Volume must be an integer between 0 and 100."
            if not (0 <= v <= 100):
                return False, "Volume must be between 0 and 100."
            clean["volume"] = v
        return True, clean

    def execute(self, args: dict[str, Any]) -> TaskResult:
        action = args["action"]
        if action == "play":
            ok, msg = self.player.play(args.get("track"))
        elif action == "pause":
            ok, msg = self.player.pause()
        elif action == "resume":
            ok, msg = self.player.resume()
        elif action == "next":
            ok, msg = self.player.next_track()
        elif action == "prev":
            ok, msg = self.player.prev_track()
        elif action == "stop":
            ok, msg = self.player.stop()
        elif action == "volume":
            ok, msg = self.player.set_volume(args["volume"])
        elif action == "list":
            tracks = self.player.scan_tracks()
            ok = True
            if tracks:
                msg = f"Tracks in {self.player.music_dir}:\n" + "\n".join(f"  - {t.name}" for t in tracks[:25])
            else:
                msg = f"No supported audio files found in {self.player.music_dir}."
        else:
            ok = True
            msg = self.player.status_text()

        return TaskResult(
            ok=ok,
            task=self._SPEC.task_name.value,
            message=msg,
            data={"state": self.player.state, "volume": self.player.volume},
        )
