# KORUSUKE — Step 0 Baseline Verification Report

**Date:** 2026-12-28  
**Mode:** Read-only verification (no modifications made to `C:\Users\AYUSH\Desktop\Korusuke`)

## 1. Git & Working Tree
| Check | Status | Evidence |
| :--- | :--- | :--- |
| Branch & clean tree | PASS | `## main...origin/main [ahead 1]` (zero modified/untracked files) |
| Local `HEAD` commit | PASS | `0ae5f0959f4fd508382d57da2ce4b9aea4c41d97` (`fix(brain,planner,stt): show real tool results, stop MP3 hijack of Spotify, keep CUDA STT in BALANCED, restore Qwen2.5-7B`) |
| `origin/main` remote | PASS | `313a43f15e54811fc14ae1f01a95fa444309ce85` (local `main` is 1 commit ahead of the 26 Dec snapshot `313a43f`) |
| Existing sibling Voice Lab | PASS | `C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB` did **not** exist prior to Step 1 |

## 2. Actual Hardware & Python Environment
- **OS:** Windows `10.0.26300` (`AMD64`)
- **CPU:** AMD Ryzen 9 8940HX with Radeon Graphics (`16` physical cores / `32` logical threads)
- **RAM:** `15.22 GiB` total (`3.21 GiB` free / `78%` used during baseline snapshot)
- **Disk (`C:\`):** `313.41 GiB` free / `952.71 GiB` total
- **GPU:** NVIDIA GeForce RTX 5070 Laptop GPU (`8151 MiB` VRAM, `1947 MiB` used / `5944 MiB` free idle, driver `621.40`, CUDA UMD `13.5`, PyTorch CUDA `12.8`, `torch_cuda_available=True`)
- **Python runtimes detected (`py -0p`):**
  - `3.14.6` (active default: `C:\Users\AYUSH\AppData\Local\Programs\Python\Python314\python.exe`)
  - `3.12` (`C:\Users\AYUSH\AppData\Local\Programs\Python\Python312\python.exe`)
  - `3.11` (`C:\Users\AYUSH\AppData\Local\Programs\Python\Python311\python.exe`)
- **Detected profile:** `asus_tuf_a16_rtx5070`
- **Binaries:** `ollama=True` (`0.40.25`), `piper=True`, `ffmpeg=True`, `nvidia-smi=True`, `llama-server=False`, `llama-cli=False`

## 3. Ollama, Model Configuration & Fine-Tuning Artifact Verification
| Check | Status | Evidence |
| :--- | :--- | :--- |
| `korusuke-hinglish:3b` exists locally | PASS | `ollama list`: `korusuke-hinglish:3b` (`7fc2670dacc6`, `3.3 GB`, 47h old) and `qwen2.5:7b-instruct-q4_K_M` (`845dbda0ea48`, `4.7 GB`, 6d old) |
| Active model configured in `config/settings.yaml` | PASS (note) | Currently **`qwen2.5:7b-instruct-q4_K_M`** (`num_ctx: 4096`), **not** `korusuke-hinglish:3b` — commit `0ae5f09` rolled back the default because the 3B synthetic `dev` training mix introduced repetitive boilerplate (`"theek hai, main bata deta hoon."`). `config/settings.example.yaml` also lists `qwen2.5:7b-instruct-q4_K_M`. |
| Active `permission_profile` | NOTE | `config/settings.yaml` currently has `agent.permission_profile: advanced` (`settings.example.yaml` has `standard`). |
| Training logs, adapter & export artifacts | PASS | Present in `data/training/`: `adapter_korusuke_3b/`, `checkpoints_3b/`, `convert_hf_to_gguf.py`, `Modelfile.korusuke`, `train.jsonl`, `val.jsonl`, `train_summary.json` (`base_model=Qwen/Qwen2.5-3B-Instruct`, `max_steps=450`, `elapsed_seconds=2410.9`, `train_loss=0.9308`, `eval_loss=0.6691`, `peak_vram_gb=3.44`). |
| Real local Ollama inference (no mock fallback) | PASS | After temporarily starting `ollama serve`: `qwen2.5:7b-instruct-q4_K_M` replied `'Hello!'` (`4.80s` cold, `eval_count=3`); `korusuke-hinglish:3b` replied `'Hello!'` (`3.71s` cold, `eval_count=3`). Both unloaded immediately via `keep_alive=0`. |
| `ollama ps` at initial check | NOTE | Empty (Ollama server was not running until started for the probe; stopped cleanly before Voice Lab TTS tests). |

## 4. Regression, Smoke, TTS, WebGL & Agent Workflow Checks
| Check | Status | Evidence |
| :--- | :--- | :--- |
| `python -m pytest -v` | PASS | **`108 passed, 1 warning in 74.66s`** (`0 failed, 0 skipped`; Starlette `httpx2` deprecation warning only) |
| `python run.py --smoke-test` | PASS (fallback note) | Exited `0`: `SMOKE_OK provider=mock emotion=happy` — fell back to `mock` because Ollama was not yet running during the smoke-test command |
| Existing Kokoro TTS backend | PASS | `models/kokoro/kokoro-v1.0.onnx` (`325,532,387` bytes) & `voices-v1.0.bin` (`28,214,398` bytes); `KokoroTTS.is_available() == True` (`kokoro-onnx 0.4.7`, `onnxruntime 1.31.0`) |
| WebGL console startup & asset loading | PASS | Headless Chromium check loaded `three.module.js` (`200`), `korusuke_robot.glb` (`200`), `ERRORS: []` |
| Controlled Brave compound plan & cancellation | PASS | `GoalPlanner.build_compound_plan('Open Brave and search for FastAPI docs')` produced `[('launch','open_discovered_app',()), ('wait','wait_for_app',('launch',)), ('search','browser_action',('wait',)), ('verify','verify_window',('search',))]`; `cancel_event.set()` resulted in `CANCELLED_STATE: CANCELLED` |
| `AffectiveGuidance.tts_rate_delta` consumption | PASS (finding) | Defined in `src/korusuke/core/empathy.py` (lines 36, 62, 72, 81, 90, 98), **never consumed** anywhere else in `src/korusuke/` |
| Spotify playback (live user session) | NOT RUN | User-dependent / requires real audio confirmation |
| Physical microphone & wake word | NOT RUN | User-dependent physical voice input |
