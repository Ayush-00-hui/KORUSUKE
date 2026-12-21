"""Lightweight benchmark script for Korusuke (latency, memory heap, RSS, and CPU time)."""

from __future__ import annotations

import ctypes
import os
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame  # noqa: E402

from korusuke.config import ConfigManager  # noqa: E402
from korusuke.controller import RobotController  # noqa: E402
from korusuke.models import Emotion  # noqa: E402
from korusuke.ui.chat_panel import ChatPanel  # noqa: E402
from korusuke.ui.renderer import RobotFaceRenderer  # noqa: E402


def _get_process_rss_mb() -> float | None:
    if sys.platform.startswith("win"):
        try:
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            import ctypes.wintypes as wt

            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = wt.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wt.DWORD]
            psapi.GetProcessMemoryInfo.restype = wt.BOOL

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            handle = kernel32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / (1024 * 1024)
        except Exception:
            return None
    return None


def main() -> None:
    cpu_t0 = time.process_time()
    wall_t0 = time.perf_counter()
    tracemalloc.start()
    t_start = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
        cm.config.memory.db_path = str(tmp_path / "bench.db")
        ctrl = RobotController(cm, start_worker=False)
        init_ms = (time.perf_counter() - t_start) * 1000.0

        turns = ["hello", "mera naam Arnav hai", "what time is it", "mera naam kya hai", "be funny"] * 20
        t0 = time.perf_counter()
        for q in turns:
            ctrl.handle_input_sync(q)
        conv_avg_ms = ((time.perf_counter() - t0) * 1000.0) / len(turns)

        t0 = time.perf_counter()
        for _ in range(100):
            ctrl.memory.summary()
        db_avg_ms = ((time.perf_counter() - t0) * 1000.0) / 100.0

        pygame.init()
        try:
            screen = pygame.display.set_mode((900, 640))
            renderer = RobotFaceRenderer(cm.config.ui.theme)
            chat = ChatPanel(cm.config.ui.theme, robot_name="Korusuke")
            chat.add_entry("user", "Hey Korusuke, aaj kya scene hai?")
            chat.add_entry("assistant", "Ekdam mast hoon! All virtual systems running smoothly.", "happy")

            emotions = list(Emotion)
            frames = 160
            t0 = time.perf_counter()
            for i in range(frames):
                emo = emotions[(i // 20) % len(emotions)]
                ctrl.set_expression(emo, manual=True)
                state = ctrl.step_frame(1.0 / 30.0)
                status_rect = pygame.Rect(0, 0, 900, 34)
                face_rect = pygame.Rect(0, 34, 900, 350)
                chat_rect = pygame.Rect(0, 384, 900, 256)
                chat.draw_status_bar(screen, status_rect, ctrl.status_snapshot, 30.0)
                renderer.draw(screen, face_rect, state)
                chat.draw(screen, chat_rect, 1.0 / 30.0, busy=(i % 40 < 10))
            render_avg_ms = ((time.perf_counter() - t0) * 1000.0) / frames
        finally:
            pygame.quit()

        current_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rss_mb = _get_process_rss_mb()
        ctrl.close()

    cpu_s = time.process_time() - cpu_t0
    wall_s = time.perf_counter() - wall_t0

    print("=== KORUSUKE BENCHMARK ===")
    print(f"Controller init time     : {init_ms:.2f} ms")
    print(f"Avg turn latency (mock+DB): {conv_avg_ms:.2f} ms (100 turns)")
    print(f"Avg SQLite summary query : {db_avg_ms:.3f} ms (100 queries)")
    print(f"Avg full frame render    : {render_avg_ms:.2f} ms (900x640, 160 frames across 8 expressions)")
    print(f"Max theoretical FPS      : {1000.0 / max(render_avg_ms, 0.01):.1f} FPS (capped at 30 FPS in config)")
    print(f"Python heap (end / peak) : {current_mem / (1024*1024):.2f} MB / {peak_mem / (1024*1024):.2f} MB")
    if rss_mb is not None:
        print(f"Process RSS (WorkingSet) : {rss_mb:.2f} MB")
    print(f"CPU time / Wall time     : {cpu_s:.3f} s / {wall_s:.3f} s")


if __name__ == "__main__":
    main()
