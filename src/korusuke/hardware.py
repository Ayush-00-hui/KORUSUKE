"""Real-time hardware, GPU/VRAM, CUDA, Python environment, and performance profile detection."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import threading
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

_CREATE_NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0


class PerformanceMode(str, Enum):
    """Configurable resource & intelligence performance tiers."""

    ECO = "eco"
    BALANCED = "balanced"
    PERFORMANCE = "performance"


@dataclass(frozen=True)
class GPUInfo:
    available: bool = False
    name: str = "none"
    vram_total_mb: int = 0
    vram_used_mb: int = 0
    vram_free_mb: int = 0
    utilization_percent: int = 0
    driver_version: str = ""
    cuda_version: str = ""
    torch_cuda_available: bool = False


@dataclass(frozen=True)
class HardwareSnapshot:
    os_name: str
    os_version: str
    arch: str
    cpu_name: str
    cpu_cores_physical: int
    cpu_threads_logical: int
    ram_total_gb: float
    ram_free_gb: float
    ram_used_percent: int
    disk_path: str
    disk_total_gb: float
    disk_free_gb: float
    gpu: GPUInfo
    python_version: str
    python_executable: str
    installed_packages: dict[str, bool] = field(default_factory=dict)
    installed_binaries: dict[str, bool] = field(default_factory=dict)
    detected_profile: str = "generic_cpu"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    def format_summary(self) -> str:
        gpu_line = (
            f"{self.gpu.name} ({self.gpu.vram_free_mb}/{self.gpu.vram_total_mb} MiB free, "
            f"Driver {self.gpu.driver_version or 'n/a'}, CUDA {self.gpu.cuda_version or 'n/a'}, "
            f"PyTorch CUDA={self.gpu.torch_cuda_available})"
            if self.gpu.available
            else "None / CPU only"
        )
        return (
            f"OS      : {self.os_name} {self.os_version} ({self.arch})\n"
            f"CPU     : {self.cpu_name} ({self.cpu_cores_physical}C/{self.cpu_threads_logical}T)\n"
            f"RAM     : {self.ram_free_gb:.2f} GB free / {self.ram_total_gb:.2f} GB ({self.ram_used_percent}% used)\n"
            f"GPU     : {gpu_line}\n"
            f"Storage : {self.disk_free_gb:.2f} GB free / {self.disk_total_gb:.2f} GB ({self.disk_path})\n"
            f"Python  : {self.python_version} ({self.python_executable})\n"
            f"Profile : {self.detected_profile}"
        )


@dataclass(frozen=True)
class PerformanceBudget:
    mode: PerformanceMode
    stt_device: str           # "cpu" | "cuda"
    stt_compute_type: str     # "int8" | "float16"
    stt_model_size: str       # "tiny" | "base" | "small"
    llm_num_ctx: int
    llm_max_tokens: int
    allow_gpu_tts: bool
    lazy_unload_seconds: float
    min_vram_for_gpu_stt_mb: int = 1600


PERFORMANCE_BUDGETS: dict[PerformanceMode, PerformanceBudget] = {
    PerformanceMode.ECO: PerformanceBudget(
        mode=PerformanceMode.ECO,
        stt_device="cpu",
        stt_compute_type="int8",
        stt_model_size="tiny",
        llm_num_ctx=2048,
        llm_max_tokens=256,
        allow_gpu_tts=False,
        lazy_unload_seconds=60.0,
    ),
    PerformanceMode.BALANCED: PerformanceBudget(
        mode=PerformanceMode.BALANCED,
        stt_device="auto",
        stt_compute_type="auto",
        stt_model_size="small",
        llm_num_ctx=4096,
        llm_max_tokens=512,
        allow_gpu_tts=False,
        lazy_unload_seconds=180.0,
        min_vram_for_gpu_stt_mb=900,
    ),
    PerformanceMode.PERFORMANCE: PerformanceBudget(
        mode=PerformanceMode.PERFORMANCE,
        stt_device="cuda",
        stt_compute_type="float16",
        stt_model_size="small",
        llm_num_ctx=8192,
        llm_max_tokens=1024,
        allow_gpu_tts=True,
        lazy_unload_seconds=300.0,
        min_vram_for_gpu_stt_mb=900,
    ),
}


def _detect_ram() -> tuple[float, float, int]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return round(vm.total / (1024**3), 2), round(vm.available / (1024**3), 2), int(vm.percent)
    except Exception:
        pass
    if sys.platform.startswith("win"):
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(st)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return (
                    round(st.ullTotalPhys / (1024**3), 2),
                    round(st.ullAvailPhys / (1024**3), 2),
                    int(st.dwMemoryLoad),
                )
        except Exception:
            pass
    return 0.0, 0.0, 0


def _detect_cpu_name() -> tuple[str, int, int]:
    logical = os.cpu_count() or 1
    physical = logical
    name = platform.processor() or platform.machine() or "Unknown CPU"
    try:
        import psutil

        physical = psutil.cpu_count(logical=False) or logical
    except Exception:
        pass
    if sys.platform.startswith("win"):
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if val:
                    name = str(val).strip()
        except Exception:
            pass
    elif Path("/proc/cpuinfo").is_file():
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name") or line.lower().startswith("model\t"):
                    name = line.split(":", 1)[1].strip()
                    break
        except Exception:
            pass
    return name, int(physical), int(logical)


def detect_gpu() -> GPUInfo:
    """Query live NVIDIA GPU, VRAM, driver, and CUDA compatibility without allocating VRAM."""
    torch_cuda = False
    torch_cuda_ver = ""
    try:
        if importlib.util.find_spec("torch") is not None:
            import torch

            torch_cuda = bool(torch.cuda.is_available())
            torch_cuda_ver = str(getattr(torch.version, "cuda", "") or "").strip()
    except Exception:
        torch_cuda = False
        torch_cuda_ver = ""

    smi = shutil.which("nvidia-smi")
    if not smi:
        return GPUInfo(available=False, cuda_version=torch_cuda_ver, torch_cuda_available=torch_cuda)

    try:
        proc = subprocess.run(
            [
                smi,
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            shell=False,
            capture_output=True,
            text=True,
            timeout=3.0,
            creationflags=_CREATE_NO_WINDOW,
        )
        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if proc.returncode != 0 or not lines:
            return GPUInfo(available=False, cuda_version=torch_cuda_ver, torch_cuda_available=torch_cuda)
        parts = [p.strip() for p in lines[0].split(",")]
        if len(parts) < 6:
            return GPUInfo(available=False, cuda_version=torch_cuda_ver, torch_cuda_available=torch_cuda)

        cuda_ver = ""
        try:
            hdr = subprocess.run(
                [smi],
                shell=False,
                capture_output=True,
                text=True,
                timeout=3.0,
                creationflags=_CREATE_NO_WINDOW,
            )
            for ln in (hdr.stdout or "").splitlines():
                if "CUDA Version:" in ln:
                    candidate = ln.split("CUDA Version:", 1)[1].strip().split()[0]
                    if candidate.upper() not in {"N/A", "NONE", "|"}:
                        cuda_ver = candidate
                    break
        except Exception:
            pass
        if not cuda_ver:
            cuda_ver = torch_cuda_ver

        return GPUInfo(
            available=True,
            name=parts[0],
            vram_total_mb=int(float(parts[1])),
            vram_used_mb=int(float(parts[2])),
            vram_free_mb=int(float(parts[3])),
            utilization_percent=int(float(parts[4])),
            driver_version=parts[5],
            cuda_version=cuda_ver,
            torch_cuda_available=torch_cuda,
        )
    except Exception:
        return GPUInfo(available=False, cuda_version=torch_cuda_ver, torch_cuda_available=torch_cuda)


def _detect_profile(arch: str, gpu: GPUInfo, ram_total_gb: float) -> str:
    low_arch = arch.lower()
    if "arm" in low_arch or "aarch64" in low_arch:
        return "raspberry_pi_5"
    gname = gpu.name.lower()
    if "rtx 5070" in gname or (gpu.available and gpu.vram_total_mb >= 7500 and ram_total_gb >= 14.0):
        return "asus_tuf_a16_rtx5070"
    if "gtx 1650" in gname or (gpu.available and gpu.vram_total_mb <= 4500):
        return "asus_tuf_f15_gtx1650"
    if gpu.available and gpu.vram_total_mb >= 24000:
        return "dgx_spark_or_workstation"
    return "generic_gpu" if gpu.available else "generic_cpu"


def detect_hardware(storage_path: str | Path | None = None) -> HardwareSnapshot:
    """Collect real hardware, GPU, RAM, storage, and runtime environment metrics."""
    cpu_name, phys, logi = _detect_cpu_name()
    ram_total, ram_free, ram_pct = _detect_ram()
    gpu = detect_gpu()
    target = str(Path(storage_path or Path.cwd()).resolve().anchor or os.path.abspath(os.sep))
    try:
        du = shutil.disk_usage(target)
        disk_total = round(du.total / (1024**3), 2)
        disk_free = round(du.free / (1024**3), 2)
    except Exception:
        disk_total, disk_free = 0.0, 0.0

    pkgs = (
        "faster_whisper",
        "ctranslate2",
        "sounddevice",
        "piper_tts",
        "kokoro_onnx",
        "openwakeword",
        "pycaw",
        "ddgs",
        "torch",
        "httpx",
        "pygame",
        "psutil",
    )
    pkg_status = {p: importlib.util.find_spec(p) is not None for p in pkgs}
    bins = ("ollama", "llama-server", "llama-cli", "piper", "ffmpeg", "nvidia-smi")
    bin_status = {b: shutil.which(b) is not None for b in bins}
    if not bin_status["ollama"] and sys.platform.startswith("win"):
        ollama_default = Path(os.getenv("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
        if ollama_default.is_file():
            bin_status["ollama"] = True

    arch = platform.machine() or "unknown"
    return HardwareSnapshot(
        os_name=platform.system(),
        os_version=platform.version(),
        arch=arch,
        cpu_name=cpu_name,
        cpu_cores_physical=phys,
        cpu_threads_logical=logi,
        ram_total_gb=ram_total,
        ram_free_gb=ram_free,
        ram_used_percent=ram_pct,
        disk_path=target,
        disk_total_gb=disk_total,
        disk_free_gb=disk_free,
        gpu=gpu,
        python_version=platform.python_version(),
        python_executable=sys.executable,
        installed_packages=pkg_status,
        installed_binaries=bin_status,
        detected_profile=_detect_profile(arch, gpu, ram_total),
    )


def resolve_performance_budget(mode: PerformanceMode, gpu: GPUInfo | None = None) -> PerformanceBudget:
    """Adjust the requested performance tier safely to actual hardware limits."""
    base = PERFORMANCE_BUDGETS[mode]
    live_gpu = gpu or detect_gpu()
    if mode == PerformanceMode.PERFORMANCE:
        if not live_gpu.available or not live_gpu.torch_cuda_available or live_gpu.vram_free_mb < base.min_vram_for_gpu_stt_mb:
            # Keep GPU VRAM reserved for LLM when free VRAM is below speech threshold.
            return PerformanceBudget(
                mode=mode,
                stt_device="cpu",
                stt_compute_type="int8",
                stt_model_size=base.stt_model_size,
                llm_num_ctx=base.llm_num_ctx,
                llm_max_tokens=base.llm_max_tokens,
                allow_gpu_tts=False,
                lazy_unload_seconds=base.lazy_unload_seconds,
            )
    return base


@dataclass(frozen=True)
class EndToEndLatencyRecord:
    """Full pipeline timing breakdown (capture -> STT -> router -> LLM -> verify -> TTS TTFA)."""

    capture_ms: float = 0.0
    stt_ms: float = 0.0
    router_ms: float = 0.0
    llm_ms: float = 0.0
    verify_ms: float = 0.0
    tts_ttfa_ms: float = 0.0
    total_ms: float = 0.0


class EndToEndLatencyTracker:
    """Thread-safe ring tracker of full end-to-end interaction latencies (Section 25)."""

    def __init__(self, maxlen: int = 200) -> None:
        self._lock = threading.RLock()
        self._records: deque[EndToEndLatencyRecord] = deque(maxlen=max(10, int(maxlen)))

    def record(self, rec: EndToEndLatencyRecord) -> None:
        with self._lock:
            self._records.append(rec)

    def summary(self) -> dict[str, float]:
        with self._lock:
            items = list(self._records)
        if not items:
            return {"count": 0, "avg_total_ms": 0.0, "p95_total_ms": 0.0}
        totals = sorted(r.total_ms for r in items)
        p95_idx = min(len(totals) - 1, int(len(totals) * 0.95))
        return {
            "count": len(items),
            "avg_total_ms": round(sum(totals) / len(totals), 2),
            "p95_total_ms": round(totals[p95_idx], 2),
            "avg_stt_ms": round(sum(r.stt_ms for r in items) / len(items), 2),
            "avg_llm_ms": round(sum(r.llm_ms for r in items) / len(items), 2),
            "avg_tts_ttfa_ms": round(sum(r.tts_ttfa_ms for r in items) / len(items), 2),
        }


def recommend_mode_for_environment(hw: HardwareSnapshot, *, on_battery: bool = False) -> PerformanceMode:
    """Choose ECO/BALANCED/PERFORMANCE cleanly for battery preservation and VRAM limits."""
    if on_battery or not hw.gpu.available or hw.gpu.vram_total_mb < 3500:
        return PerformanceMode.ECO
    if hw.gpu.vram_free_mb >= 6000 and hw.ram_total_gb >= 14.0:
        return PerformanceMode.PERFORMANCE
    return PerformanceMode.BALANCED


def handle_gpu_oom() -> tuple[bool, str]:
    """Best-effort GPU OOM recovery: clear torch cache and recommend CPU speech fallback."""
    cleared = False
    try:
        if importlib.util.find_spec("torch") is not None:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                cleared = True
    except Exception:
        pass
    msg = (
        "Cleared PyTorch CUDA cache and recommend switching STT/TTS to CPU + ECO/BALANCED mode."
        if cleared
        else "GPU OOM recovery triggered; falling back to CPU/ECO resource tier."
    )
    return cleared, msg
