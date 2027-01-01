"""Windows-aware, fail-closed GPU workload preflight policy for KORUSUKE.

Distinguishes legitimate, Authenticode-verified Windows desktop graphics contexts
from actual competing CUDA/compute, AI inference, high-VRAM, and spoofed/unverified
GPU workloads using multi-source read-only telemetry:
  1. `nvidia-smi --query-compute-apps=pid,process_name,used_memory`
  2. `nvidia-smi pmon -c 1 -s um` (engine type C / G / C+G, SM/mem/enc/dec %, fb MB)
  3. Windows PDH counters (`\\GPU Engine(*)\\Utilization Percentage` and
     `\\GPU Process Memory(*)\\Dedicated Usage`) for per-PID engine type & VRAM bytes
  4. Ollama `/api/ps` (active loaded inference models)
  5. `psutil` process identity (resolved executable path, command line)
  6. Windows Authenticode digital signatures (`Get-AuthenticodeSignature`, batched)

NEVER terminates any process, driver, antivirus, or system service.
NEVER blindly whitelists processes by executable name alone.
Does NOT relax `min_free_ram_gb=5.5`, `min_free_vram_mb=6800`, or thermal/OOM watchdogs.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Callable

POLICY_VERSION = "win_gpu_preflight_policy_v1"

# Conservative thresholds — bound into the immutable proposal hash via this file's SHA-256
COMPUTE_UTIL_BLOCK_PCT = 0.5
SM_UTIL_BLOCK_PCT = 5.0
MEM_UTIL_BLOCK_PCT = 5.0
ENC_DEC_UTIL_BLOCK_PCT = 10.0
HIGH_3D_UTIL_BLOCK_PCT = 15.0
HIGH_VRAM_BLOCK_MB = 512.0
IDLE_SERVICE_MAX_VRAM_MB = 32.0
UNVERIFIED_ACTIVE_VRAM_MB = 64.0
UNVERIFIED_3D_UTIL_PCT = 5.0

_SYSTEM_ROOT = os.environ.get("SystemRoot", r"C:\Windows").rstrip("\\/")
_PROGRAM_FILES = os.environ.get("ProgramFiles", r"C:\Program Files").rstrip("\\/")
_PROGRAM_FILES_X86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)").rstrip("\\/")

_TRUSTED_OS_PREFIXES: tuple[str, ...] = tuple(
    p.lower()
    for p in (
        f"{_SYSTEM_ROOT}\\system32\\",
        f"{_SYSTEM_ROOT}\\syswow64\\",
        f"{_SYSTEM_ROOT}\\systemapps\\",
        f"{_SYSTEM_ROOT}\\immersivecontrolpanel\\",
        f"{_SYSTEM_ROOT}\\explorer.exe",
        f"{_PROGRAM_FILES}\\windowsapps\\microsoft.",
        f"{_PROGRAM_FILES}\\windowsapps\\microsoftwindows.",
        f"{_PROGRAM_FILES}\\windowsapps\\advancedmicrodevicesinc",
        f"{_PROGRAM_FILES}\\nvidia corporation\\",
        f"{_PROGRAM_FILES_X86}\\microsoft\\edgewebview\\",
    )
)

_TRUSTED_SIGNER_TOKENS: tuple[str, ...] = (
    "microsoft corporation",
    "microsoft windows",
    "nvidia corporation",
    "advanced micro devices",
)

# Names that impersonators might spoof (used ONLY to tighten verification, NEVER to allow!)
_DESKTOP_LOOKALIKE_NAMES: frozenset[str] = frozenset({
    "dwm.exe",
    "csrss.exe",
    "system",
    "explorer.exe",
    "searchhost.exe",
    "startmenuexperiencehost.exe",
    "shellexperiencehost.exe",
    "textinputhost.exe",
    "applicationframehost.exe",
    "shellhost.exe",
    "widgetboard.exe",
    "crossdeviceresume.exe",
    "systemsettings.exe",
    "phoneexperiencehost.exe",
    "nvidia overlay.exe",
    "radeonsoftware.exe",
    "msedgewebview2.exe",
})

_COMPOSITOR_NAMES: frozenset[str] = frozenset({"dwm.exe", "csrss.exe", "system"})

_AI_INFERENCE_EXE_NAMES: frozenset[str] = frozenset({
    "llama-server.exe",
    "llama-cli.exe",
    "koboldcpp.exe",
    "lmstudio.exe",
    "lm studio.exe",
    "vllm.exe",
    "text-generation-launcher.exe",
    "tritonserver.exe",
    "exllamav2.exe",
    "nvcc.exe",
    "blender.exe",
    "davinciresolve.exe",
    "resolve.exe",
})

_AI_CMDLINE_TOKENS: tuple[str, ...] = (
    "torch",
    "cuda",
    "transformers",
    "qlora",
    "peft",
    "bitsandbytes",
    "vllm",
    "ollama",
    "llama",
    "diffusers",
    "whisper",
    "stable-diffusion",
    "comfyui",
    "train_",
    "finetune",
)

_PDH_ENG_RE = re.compile(r"pid_(\d+)_luid_(0x[0-9a-f]+_0x[0-9a-f]+).*engtype_([a-z0-9]+)", re.IGNORECASE)
_PDH_MEM_RE = re.compile(r"pid_(\d+)_luid_(0x[0-9a-f]+_0x[0-9a-f]+)", re.IGNORECASE)


def _norm_path(raw: str | None) -> str:
    if not raw:
        return ""
    s = str(raw).strip().strip('"').replace("/", "\\")
    return os.path.normpath(s)


def _is_trusted_os_path(exe_path: str) -> bool:
    np = _norm_path(exe_path).lower()
    if not np or ".." in np:
        return False
    # Exact match for explorer.exe, prefix match for directories
    for pref in _TRUSTED_OS_PREFIXES:
        if pref.endswith(".exe"):
            if np == pref:
                return True
        elif np.startswith(pref):
            return True
    return False


def _is_trusted_signer(sig: dict[str, Any] | None) -> bool:
    if not sig:
        return False
    if str(sig.get("status") or "").lower() != "valid":
        return False
    signer = str(sig.get("signer") or "").lower()
    return any(tok in signer for tok in _TRUSTED_SIGNER_TOKENS)


# ---------------------------------------------------------------------------
# Read-only Telemetry Collectors (gracefully degraded, zero process control)
# ---------------------------------------------------------------------------

def collect_nvidia_smi_apps() -> tuple[bool, list[dict[str, Any]], str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        apps: list[dict[str, Any]] = []
        for ln in out.splitlines():
            if not ln.strip():
                continue
            parts = [p.strip() for p in ln.split(",", 2)]
            if len(parts) < 2:
                continue
            try:
                pid = int(parts[0])
            except ValueError:
                continue
            pname = parts[1]
            used_mb: float | None = None
            if len(parts) >= 3 and parts[2] and parts[2].upper() not in {"[N/A]", "N/A", "[NOT SUPPORTED]"}:
                try:
                    used_mb = float(parts[2])
                except ValueError:
                    used_mb = None
            apps.append({"pid": pid, "process_name": pname, "nvidia_used_mb": used_mb})
        return True, apps, ""
    except Exception as exc:
        return False, [], f"nvidia_smi_error:{type(exc).__name__}:{str(exc)[:120]}"


def collect_nvidia_pmon() -> dict[int, dict[str, Any]]:
    result: dict[int, dict[str, Any]] = {}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "pmon", "-c", "1", "-s", "um"],
            text=True,
            timeout=6,
        )
        for ln in out.splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            cols = s.split()
            if len(cols) < 10:
                continue
            try:
                pid = int(cols[1])
            except ValueError:
                continue

            def _num(tok: str) -> float | None:
                if tok in {"-", "N/A", "[N/A]"}:
                    return None
                try:
                    return float(tok)
                except ValueError:
                    return None

            result[pid] = {
                "type": cols[2],
                "sm_pct": _num(cols[3]),
                "mem_pct": _num(cols[4]),
                "enc_pct": _num(cols[5]),
                "dec_pct": _num(cols[6]),
                "fb_mb": _num(cols[9]),
            }
    except Exception:
        pass
    return result


def collect_nvidia_used_vram_total_mb() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        return float(out.strip())
    except Exception:
        return None


def collect_windows_pdh_gpu(nvidia_used_total_mb: float | None = None, smi_pids: set[int] | None = None) -> dict[str, Any]:
    """Query Windows PDH GPU Engine & Process Memory counters in one bounded PowerShell call."""
    ps_script = (
        "$eng = @(); $mem = @(); "
        "$e = Get-Counter '\\GPU Engine(*)\\Utilization Percentage' -ErrorAction SilentlyContinue; "
        "if ($e) { $eng = $e.CounterSamples | Where-Object { $_.CookedValue -gt 0 } | ForEach-Object { @{p=$_.Path; v=[double]$_.CookedValue} } }; "
        "$m = Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue; "
        "if ($m) { $mem = $m.CounterSamples | Where-Object { $_.CookedValue -gt 0 } | ForEach-Object { @{p=$_.Path; v=[double]$_.CookedValue} } }; "
        "@{eng=@($eng); mem=@($mem)} | ConvertTo-Json -Compress -Depth 4"
    )
    try:
        raw = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps_script],
            text=True,
            timeout=10,
        ).strip()
        if not raw:
            return {"available": False, "dgpu_luid": "", "per_pid_vram_mb": {}, "per_pid_engine_util": {}}
        data = json.loads(raw)
    except Exception:
        return {"available": False, "dgpu_luid": "", "per_pid_vram_mb": {}, "per_pid_engine_util": {}}

    luid_totals_mb: dict[str, float] = {}
    luid_pids: dict[str, set[int]] = {}
    pid_luid_vram_mb: dict[tuple[int, str], float] = {}
    for item in data.get("mem") or []:
        m = _PDH_MEM_RE.search(str(item.get("p") or ""))
        if not m:
            continue
        pid = int(m.group(1))
        luid = m.group(2).lower()
        mb = float(item.get("v") or 0.0) / (1024.0 * 1024.0)
        luid_totals_mb[luid] = luid_totals_mb.get(luid, 0.0) + mb
        luid_pids.setdefault(luid, set()).add(pid)
        pid_luid_vram_mb[(pid, luid)] = pid_luid_vram_mb.get((pid, luid), 0.0) + mb

    # Dynamically identify discrete NVIDIA GPU LUID by overlap with `nvidia-smi` PIDs
    # (tie-broken by highest total dedicated VRAM — immune to WDDM virtual overcommit!)
    dgpu_luid = ""
    if luid_totals_mb:
        known_smi = smi_pids or set()
        if known_smi:
            dgpu_luid = max(
                luid_totals_mb.keys(),
                key=lambda l: (len(luid_pids.get(l, set()) & known_smi), luid_totals_mb[l]),
            )
        else:
            dgpu_luid = max(luid_totals_mb.keys(), key=lambda l: luid_totals_mb[l])

    per_pid_vram_mb: dict[int, float] = {}
    for (pid, luid), mb in pid_luid_vram_mb.items():
        if not dgpu_luid or luid == dgpu_luid:
            per_pid_vram_mb[pid] = round(per_pid_vram_mb.get(pid, 0.0) + mb, 2)

    per_pid_engine_util: dict[int, dict[str, float]] = {}
    for item in data.get("eng") or []:
        m = _PDH_ENG_RE.search(str(item.get("p") or ""))
        if not m:
            continue
        pid = int(m.group(1))
        luid = m.group(2).lower()
        if dgpu_luid and luid != dgpu_luid:
            continue
        etype = m.group(3).lower()
        val = float(item.get("v") or 0.0)
        bucket = per_pid_engine_util.setdefault(pid, {})
        bucket[etype] = round(bucket.get(etype, 0.0) + val, 3)

    return {
        "available": True,
        "dgpu_luid": dgpu_luid,
        "luid_totals_mb": {k: round(v, 2) for k, v in luid_totals_mb.items()},
        "per_pid_vram_mb": per_pid_vram_mb,
        "per_pid_engine_util": per_pid_engine_util,
    }


def collect_ollama_loaded_models() -> tuple[bool, list[str]]:
    try:
        data = json.loads(urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=2).read())
        return True, [str(m.get("name")) for m in data.get("models", []) if m.get("name")]
    except Exception:
        return False, []


def inspect_process_identities(pids: set[int]) -> dict[int, dict[str, Any]]:
    import psutil

    info: dict[int, dict[str, Any]] = {}
    for pid in sorted(pids):
        if pid <= 0:
            continue
        entry: dict[str, Any] = {"name": "", "exe": "", "cmdline": "", "access_denied": False}
        try:
            proc = psutil.Process(pid)
            entry["name"] = proc.name()
            try:
                entry["exe"] = _norm_path(proc.exe())
            except (psutil.AccessDenied, OSError):
                entry["access_denied"] = True
            try:
                entry["cmdline"] = " ".join(proc.cmdline())[:400]
            except (psutil.AccessDenied, OSError):
                entry["access_denied"] = True
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            entry["gone"] = True
        except psutil.AccessDenied:
            entry["access_denied"] = True
        info[pid] = entry
    return info


def verify_authenticode_signatures(paths: set[str]) -> dict[str, dict[str, Any]]:
    """Batch-verify Authenticode signatures for unique existing executable paths."""
    clean_paths = sorted({p for p in (_norm_path(x) for x in paths) if p and os.path.isfile(p)})
    if not clean_paths:
        return {}
    # Pass paths via JSON stdin-safe env var to avoid PowerShell injection/quoting bugs!
    env = os.environ.copy()
    env["KORUSUKE_SIG_PATHS"] = json.dumps(clean_paths)
    ps_script = (
        "$paths = $env:KORUSUKE_SIG_PATHS | ConvertFrom-Json; "
        "$out = @(); "
        "foreach ($p in $paths) { "
        "  try { $s = Get-AuthenticodeSignature -LiteralPath $p -ErrorAction Stop; "
        "    $subj = if ($s.SignerCertificate) { [string]$s.SignerCertificate.Subject } else { '' }; "
        "    $out += @{ path = $p; status = [string]$s.Status; signer = $subj } "
        "  } catch { $out += @{ path = $p; status = 'Error'; signer = '' } } "
        "}; $out | ConvertTo-Json -Compress -Depth 3"
    )
    out_map: dict[str, dict[str, Any]] = {}
    try:
        raw = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps_script],
            text=True,
            timeout=15,
            env=env,
        ).strip()
        parsed = json.loads(raw) if raw else []
        if isinstance(parsed, dict):
            parsed = [parsed]
        for row in parsed:
            p_key = _norm_path(row.get("path")).lower()
            out_map[p_key] = {"status": str(row.get("status") or "Unknown"), "signer": str(row.get("signer") or "")}
    except Exception:
        # Fail-closed: leave entries absent so signature check returns False!
        pass
    return out_map


# ---------------------------------------------------------------------------
# Pure, Deterministic Classifier (100% unit-testable with mocked telemetry)
# ---------------------------------------------------------------------------

def evaluate_gpu_workloads(
    *,
    nvidia_smi_ok: bool,
    nvidia_smi_apps: list[dict[str, Any]],
    nvidia_smi_error: str = "",
    pmon_by_pid: dict[int, dict[str, Any]] | None = None,
    pdh_gpu: dict[str, Any] | None = None,
    ollama_reachable: bool = False,
    ollama_models: list[str] | None = None,
    proc_identities: dict[int, dict[str, Any]] | None = None,
    signatures_by_path: dict[str, dict[str, Any]] | None = None,
    self_pid: int | None = None,
) -> dict[str, Any]:
    """Classify every GPU process conservatively (fail-closed default = BLOCKING)."""
    pmon = pmon_by_pid or {}
    pdh = pdh_gpu or {"available": False, "dgpu_luid": "", "per_pid_vram_mb": {}, "per_pid_engine_util": {}}
    idents = proc_identities or {}
    sigs = {k.lower(): v for k, v in (signatures_by_path or {}).items()}
    loaded_models = list(ollama_models or [])
    cur_pid = os.getpid() if self_pid is None else self_pid

    blocking: list[dict[str, Any]] = []
    desktop_graphics: list[dict[str, Any]] = []
    idle_services: list[dict[str, Any]] = []
    advisory_user_gui: list[dict[str, Any]] = []

    if not nvidia_smi_ok:
        return {
            "policy_version": POLICY_VERSION,
            "ok": False,
            "blocking_count": 1,
            "blocking_workloads": [{"classification": "telemetry_unavailable", "reason": nvidia_smi_error or "nvidia_smi_failed"}],
            "desktop_graphics": [],
            "idle_services": [],
            "advisory_user_gui": [],
            "telemetry_sources": {
                "nvidia_smi": False,
                "pmon_entries": len(pmon),
                "pdh_available": bool(pdh.get("available")),
                "dgpu_luid": str(pdh.get("dgpu_luid") or ""),
                "ollama_reachable": ollama_reachable,
                "ollama_models_loaded": loaded_models,
            },
            "thresholds": _thresholds_dict(),
        }

    # Explicit Ollama loaded-model blocker (never bypassed even if process name differs)
    if loaded_models:
        blocking.append({
            "pid": None,
            "name": "ollama_active_models",
            "classification": "ai_inference",
            "reason": f"ollama_models_loaded:{loaded_models}",
            "vram_mb": None,
        })

    # Union all PIDs observed by nvidia-smi, pmon, and discrete-GPU PDH
    pdh_vram: dict[int, float] = pdh.get("per_pid_vram_mb") or {}
    pdh_eng: dict[int, dict[str, float]] = pdh.get("per_pid_engine_util") or {}
    smi_by_pid = {int(a["pid"]): a for a in nvidia_smi_apps}
    all_pids = sorted((set(smi_by_pid) | set(pmon) | set(pdh_vram) | set(pdh_eng)) - {cur_pid})

    for pid in all_pids:
        ident = idents.get(pid) or {}
        if ident.get("gone"):
            continue
        smi_row = smi_by_pid.get(pid) or {}
        pm = pmon.get(pid) or {}
        eng = pdh_eng.get(pid) or {}

        # Prefer verified OS path from psutil when available; fall back to nvidia-smi path only when AccessDenied
        smi_path = _norm_path(smi_row.get("process_name"))
        if smi_path.lower().startswith("[") or smi_path.lower() in {"", "unknown"}:
            smi_path = ""
        exe_path = _norm_path(ident.get("exe")) or (smi_path if ident.get("access_denied") else "")
        exe_name = (ident.get("name") or (Path(exe_path).name if exe_path else "") or "unknown").lower()
        cmdline = str(ident.get("cmdline") or "").lower()

        # Best available per-PID VRAM (MiB) — never silently treat [N/A] as 0 if PDH has real data!
        vram_sources = [x for x in (smi_row.get("nvidia_used_mb"), pm.get("fb_mb"), pdh_vram.get(pid)) if x is not None]
        vram_mb: float | None = max(vram_sources) if vram_sources else None
        vram_val = float(vram_mb or 0.0)

        pmon_type = str(pm.get("type") or "")
        sm_pct = float(pm.get("sm_pct") or 0.0)
        mem_pct = float(pm.get("mem_pct") or 0.0)
        enc_pct = float(pm.get("enc_pct") or 0.0)
        dec_pct = float(pm.get("dec_pct") or 0.0)
        compute_pct = float(eng.get("compute", 0.0)) + float(eng.get("cuda", 0.0))
        util_3d_pct = float(eng.get("3d", 0.0))
        util_copy_pct = float(eng.get("copy", 0.0))

        sig = sigs.get(exe_path.lower()) if exe_path else None
        trusted_path = _is_trusted_os_path(exe_path) if exe_path else False
        trusted_sig = _is_trusted_signer(sig)
        verified_os_binary = trusted_path and trusted_sig

        rec: dict[str, Any] = {
            "pid": pid,
            "name": exe_name,
            "exe": exe_path,
            "pmon_type": pmon_type or None,
            "vram_mb": round(vram_mb, 2) if vram_mb is not None else None,
            "sm_pct": round(sm_pct, 2),
            "compute_pct": round(compute_pct, 3),
            "util_3d_pct": round(util_3d_pct, 3),
            "util_copy_pct": round(util_copy_pct, 3),
            "trusted_os_path": trusted_path,
            "signature_status": str((sig or {}).get("status") or "Unchecked"),
            "trusted_signer": trusted_sig,
            "access_denied": bool(ident.get("access_denied")),
        }

        # Rule 1: Known AI inference / heavy compute executables
        if exe_name in _AI_INFERENCE_EXE_NAMES:
            blocking.append({**rec, "classification": "ai_inference", "reason": f"known_ai_or_compute_exe:{exe_name}"})
            continue

        # Rule 2: Ollama daemon — idle service ONLY when zero loaded models, tiny VRAM & zero compute!
        if exe_name == "ollama.exe":
            if loaded_models or vram_val >= IDLE_SERVICE_MAX_VRAM_MB or compute_pct > 0.0 or sm_pct > 0.0 or pmon_type == "C":
                blocking.append({**rec, "classification": "ai_inference", "reason": f"active_ollama_vram={vram_val:.1f}MB_compute={compute_pct:.2f}%"})
            else:
                idle_services.append({**rec, "classification": "idle_service", "reason": "ollama_idle_no_models_loaded"})
            continue

        # Rule 3: Python / Conda compute or AI training/inference processes
        if exe_name in {"python.exe", "pythonw.exe", "conda.exe"}:
            has_ai_cmd = any(tok in cmdline for tok in _AI_CMDLINE_TOKENS)
            if has_ai_cmd or pmon_type == "C" or compute_pct > 0.0 or sm_pct > 0.0 or vram_val >= UNVERIFIED_ACTIVE_VRAM_MB:
                blocking.append({**rec, "classification": "competing_compute", "reason": f"python_gpu_workload:ai_cmd={has_ai_cmd}_vram={vram_val:.1f}MB"})
            else:
                advisory_user_gui.append({**rec, "classification": "idle_python_context", "reason": "no_compute_low_vram"})
            continue

        # Rule 4: Direct compute / CUDA / heavy GPU engine activity (REGARDLESS of name or signature!)
        if pmon_type == "C":
            blocking.append({**rec, "classification": "competing_compute", "reason": "nvidia_pmon_pure_compute_type_C"})
            continue
        if compute_pct > COMPUTE_UTIL_BLOCK_PCT:
            blocking.append({**rec, "classification": "competing_compute", "reason": f"pdh_compute_util_high:{compute_pct:.2f}%"})
            continue
        if sm_pct >= SM_UTIL_BLOCK_PCT or mem_pct >= MEM_UTIL_BLOCK_PCT:
            blocking.append({**rec, "classification": "competing_compute", "reason": f"nvidia_sm_or_mem_high:sm={sm_pct:.1f}%_mem={mem_pct:.1f}%"})
            continue
        if enc_pct >= ENC_DEC_UTIL_BLOCK_PCT or dec_pct >= ENC_DEC_UTIL_BLOCK_PCT:
            blocking.append({**rec, "classification": "competing_compute", "reason": f"nvidia_enc_dec_high:enc={enc_pct:.1f}%_dec={dec_pct:.1f}%"})
            continue
        if util_3d_pct >= HIGH_3D_UTIL_BLOCK_PCT:
            blocking.append({**rec, "classification": "heavy_3d_workload", "reason": f"pdh_3d_util_high:{util_3d_pct:.2f}%"})
            continue

        # Rule 5: Spoofed Windows desktop lookalike (name matches OS shell, path or Authenticode INVALID!)
        if exe_name in _DESKTOP_LOOKALIKE_NAMES and not verified_os_binary:
            # Special note: kernel pseudo-process PID 4 (`System`) has no disk exe path; allow ONLY if PID==4 & zero compute & low VRAM
            if pid == 4 and exe_name == "system" and vram_val < UNVERIFIED_ACTIVE_VRAM_MB:
                desktop_graphics.append({**rec, "classification": "desktop_compositor", "reason": "windows_kernel_system_pid4_idle"})
                continue
            blocking.append({
                **rec,
                "classification": "unverified_or_spoofed_identity",
                "reason": f"lookalike_failed_identity:trusted_path={trusted_path}_trusted_sig={trusted_sig}",
            })
            continue

        # Rule 6: Verified OS compositor (dwm.exe / csrss.exe) — allowed context, VRAM still enforced by strict 6800 MiB free VRAM gate!
        if verified_os_binary and exe_name in _COMPOSITOR_NAMES:
            desktop_graphics.append({**rec, "classification": "desktop_compositor", "reason": "verified_windows_compositor"})
            continue

        # Rule 7: High VRAM usage by ANY non-compositor process (>= 512 MiB)
        if vram_val >= HIGH_VRAM_BLOCK_MB:
            blocking.append({**rec, "classification": "high_vram_usage", "reason": f"dedicated_vram_high:{vram_val:.1f}MiB>={HIGH_VRAM_BLOCK_MB:.0f}MiB"})
            continue

        # Rule 8: Verified Windows desktop / GPU vendor UI graphics context (zero compute, low VRAM)
        if verified_os_binary:
            desktop_graphics.append({**rec, "classification": "desktop_graphics", "reason": "verified_os_path_and_authenticode"})
            continue

        # Rule 9: Unverified / unknown process with active GPU usage or non-trivial VRAM
        if (not exe_path or ident.get("access_denied")) and (vram_val >= UNVERIFIED_ACTIVE_VRAM_MB or util_3d_pct >= UNVERIFIED_3D_UTIL_PCT):
            blocking.append({**rec, "classification": "unverified_or_spoofed_identity", "reason": f"unverified_process_active:vram={vram_val:.1f}MB_3d={util_3d_pct:.1f}%"})
            continue

        # Rule 10: Normal idle user GUI app (explicitly NOT labeled Windows desktop graphics!)
        advisory_user_gui.append({**rec, "classification": "user_gui_idle", "reason": "non_compute_below_vram_and_util_thresholds"})

    desktop_vram_mb = round(sum(float(x.get("vram_mb") or 0.0) for x in desktop_graphics), 2)
    advisory_vram_mb = round(sum(float(x.get("vram_mb") or 0.0) for x in advisory_user_gui), 2)

    return {
        "policy_version": POLICY_VERSION,
        "ok": len(blocking) == 0,
        "blocking_count": len(blocking),
        "blocking_workloads": blocking,
        "desktop_graphics": desktop_graphics,
        "idle_services": idle_services,
        "advisory_user_gui": advisory_user_gui,
        "desktop_vram_mb": desktop_vram_mb,
        "advisory_vram_mb": advisory_vram_mb,
        "telemetry_sources": {
            "nvidia_smi": True,
            "pmon_entries": len(pmon),
            "pdh_available": bool(pdh.get("available")),
            "dgpu_luid": str(pdh.get("dgpu_luid") or ""),
            "luid_totals_mb": pdh.get("luid_totals_mb") or {},
            "ollama_reachable": ollama_reachable,
            "ollama_models_loaded": loaded_models,
        },
        "thresholds": _thresholds_dict(),
    }


def _thresholds_dict() -> dict[str, Any]:
    return {
        "compute_util_block_pct": COMPUTE_UTIL_BLOCK_PCT,
        "sm_util_block_pct": SM_UTIL_BLOCK_PCT,
        "mem_util_block_pct": MEM_UTIL_BLOCK_PCT,
        "enc_dec_util_block_pct": ENC_DEC_UTIL_BLOCK_PCT,
        "high_3d_util_block_pct": HIGH_3D_UTIL_BLOCK_PCT,
        "high_vram_block_mb": HIGH_VRAM_BLOCK_MB,
        "idle_service_max_vram_mb": IDLE_SERVICE_MAX_VRAM_MB,
        "unverified_active_vram_mb": UNVERIFIED_ACTIVE_VRAM_MB,
        "unverified_3d_util_pct": UNVERIFIED_3D_UTIL_PCT,
    }


def inspect_live_gpu_workloads(
    *,
    smi_fn: Callable[[], tuple[bool, list[dict[str, Any]], str]] | None = None,
    pmon_fn: Callable[[], dict[int, dict[str, Any]]] | None = None,
    pdh_fn: Callable[[float | None], dict[str, Any]] | None = None,
    ollama_fn: Callable[[], tuple[bool, list[str]]] | None = None,
    ident_fn: Callable[[set[int]], dict[int, dict[str, Any]]] | None = None,
    sig_fn: Callable[[set[str]], dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run full read-only live telemetry collection and classify all GPU workloads."""
    ok_smi, smi_apps, smi_err = (smi_fn or collect_nvidia_smi_apps)()
    if not ok_smi:
        return evaluate_gpu_workloads(nvidia_smi_ok=False, nvidia_smi_apps=[], nvidia_smi_error=smi_err)

    pmon = (pmon_fn or collect_nvidia_pmon)()
    smi_pid_set = {int(a["pid"]) for a in smi_apps}
    if pdh_fn is None:
        nvidia_total_mb = collect_nvidia_used_vram_total_mb()
        pdh = collect_windows_pdh_gpu(nvidia_total_mb, smi_pids=smi_pid_set)
    else:
        pdh = pdh_fn(None)
    ollama_ok, ollama_models = (ollama_fn or collect_ollama_loaded_models)()

    pids = (
        {int(a["pid"]) for a in smi_apps}
        | set(pmon)
        | set((pdh.get("per_pid_vram_mb") or {}).keys())
        | set((pdh.get("per_pid_engine_util") or {}).keys())
    )
    idents = (ident_fn or inspect_process_identities)(pids)

    # Batch-verify Authenticode ONLY for paths that are trusted-OS candidates (keeps PowerShell fast & deterministic)
    sig_candidates: set[str] = set()
    smi_paths = {int(a["pid"]): _norm_path(a.get("process_name")) for a in smi_apps}
    for pid in pids:
        id_row = idents.get(pid) or {}
        exe = _norm_path(id_row.get("exe")) or (smi_paths.get(pid, "") if id_row.get("access_denied") else "")
        if exe and _is_trusted_os_path(exe):
            sig_candidates.add(exe)
    sigs = (sig_fn or verify_authenticode_signatures)(sig_candidates)

    return evaluate_gpu_workloads(
        nvidia_smi_ok=True,
        nvidia_smi_apps=smi_apps,
        pmon_by_pid=pmon,
        pdh_gpu=pdh,
        ollama_reachable=ollama_ok,
        ollama_models=ollama_models,
        proc_identities=idents,
        signatures_by_path=sigs,
    )


if __name__ == "__main__":
    print(json.dumps(inspect_live_gpu_workloads(), indent=2, ensure_ascii=False))
