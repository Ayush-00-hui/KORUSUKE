# KORUSUKE — Phase 4.0 Implementation & Verification Report

**Branch:** `feat/phase-4-0-realtime-voice-browser-vlm`  
**Date:** 2026-12-26  
**Controller Size Check:** `src/korusuke/controller.py` = `637` lines (strictly within `<= 650` line architectural limit)

---

## 1. Executive Summary

Phase 4.0 delivers three coordinated real-time voice, desktop/browser control, and RTX 5070 GPU efficiency upgrades on top of Phase 4.1 without adding bloat to `RobotController` and preserving CI portability:

1. **Group A — Real-Time Acoustic Voice Pipeline (`aec.py`, `wakeword.py`, `vad.py`, `listener.py`, `tts.py`, `perception.py`)**:
   - **Software Acoustic Echo Canceller & Full-Duplex Barge-In (`src/korusuke/voice/aec.py`)**: Added `AcousticEchoCanceller` with lag-compensated normalized LMS (NLMS) echo subtraction fed from real-time speaker PCM frames emitted by `KokoroTTS._stream_audio_interruptible`. Suppresses speaker echo while distinguishing genuine human speech across consecutive frames to trigger `on_barge_in()` -> immediate `interrupt_speech()` + `VoiceInteractionFSM.LISTENING`. Keeps existing half-duplex echo guard (`full_duplex_barge_in=False`) as the backward-compatible default in `VoiceSettings`.
   - **Neural Acoustic Wake-Word (`OpenWakeWordBackend` in `src/korusuke/voice/wakeword.py`)**: Added `OpenWakeWordBackend` extending `WakeWordBackend` using `openwakeword` (`0.6.0` locally installed), local model discovery in `models/wakeword/`, configurable threshold mapping, 1280-sample 16 kHz framing, and cooldown gating. Never silently triggers network downloads when model files are absent.
   - **Semantic Turn-End Detection (`SemanticTurnDetector` in `src/korusuke/voice/vad.py`)**: Dynamically extends VAD trailing endpoint silence when partial transcripts or brief speech onsets indicate hesitation fillers (`um`, `uh`, `matlab`, `aur`, `...`) or incomplete command verbs (`open`, `search`, `play`), while fixing a subtle `0.0`-clock falsy check in `VoiceActivityDetector.process_chunk`.

2. **Group B — Real Playwright Browser DOM Control & On-Demand Local Screen VLM (`browser_dom.py`, `tools.py`, `core/vision.py`, `pc_policy.py`)**:
   - **Playwright Browser DOM Controller (`src/korusuke/agent/browser_dom.py`)**: Implements bounded, injection-sanitized DOM actions (`read_page`, `dom_search`, `youtube_top_result`, `click_element`, `verify_dom`) using `playwright` (`1.65.2`), preferring installed Chrome/Edge/Brave or Playwright Chromium, validating URLs strictly via `is_safe_public_url`, blocking sensitive autonomous clicks (`pay`, `purchase`, `login`, `password`), and guaranteeing browser/context closure inside `finally` blocks so zero windows linger. Wired into `ToolRegistry._exec_browser_action`.
   - **On-Demand Local Screen Vision Fallback (`VisionService.inspect_screen_on_demand` in `src/korusuke/core/vision.py`, `vision_inspect` tool)**: Strictly disabled by default (`VisionPolicy.enabled=False`). When explicitly enabled by the user, captures a single screenshot into external app data, reads PIL image metadata (`pillow 12.3.0`) + optional OCR, queries an installed local Ollama multimodal VLM (`qwen2.5vl`, `llava`, `moondream`, etc.) if present (or honestly falls back to PIL/OCR metadata), filters outputs through `sanitize_untrusted_web_text`, and marks every observation `untrusted_perceptual_only=True`.

3. **Group C — Tiered Model Router & RTX 5070 VRAM Orchestrator (`ai/model_manager.py`, `ai/ollama_provider.py`, `ai/base.py`, `conversation.py`, `router.py`, `core/commands.py`)**:
   - **Tiered Model Routing (`TieredModelRouter`)**: Selects compact fast models (`qwen2.5:1.5b/3b`) for `fast`/`conversation` non-tool turns when pulled locally, and escalates `reasoning`/`action`/tool turns to the deeper baseline model (`qwen2.5:7b-instruct-q4_K_M`), falling back gracefully to the configured baseline when fast models aren't pulled.
   - **Active VRAM Orchestrator (`VRAMOrchestrator`)**: Combines live `nvidia-smi` GPU telemetry with Ollama `/api/ps` running-model accounting, estimates model VRAM + speech pipeline headroom, and automatically evicts idle secondary Ollama models (`OllamaProvider.unload_model` with `keep_alive=0`) before heavy loads. Exposed via new `/vram` and `/tier` slash commands.

---

## 2. Files Added & Modified

### New Files
- `src/korusuke/voice/aec.py` — Lag-aligned NLMS software acoustic echo canceller & consecutive-frame human barge-in detector
- `src/korusuke/agent/browser_dom.py` — Injection-hardened Playwright DOM reader/click/YouTube controller with strict window cleanup
- `tests/test_phase4_0_voice_browser_vlm_vram.py` — 9 targeted Phase 4.0 unit and live integration tests
- `docs/PHASE_4_0_REPORT.md` — This implementation and verification report

### Modified Files
- `src/korusuke/voice/base.py` — Added optional `set_audio_frame_callback` on `SpeechOutputInterface`
- `src/korusuke/voice/tts.py` — Emitted float32 playback frames from `KokoroTTS._stream_audio_interruptible` for AEC reference tracking
- `src/korusuke/voice/wakeword.py` — Implemented `OpenWakeWordBackend` with honest missing-asset detection and cooldown gating
- `src/korusuke/voice/vad.py` — Added `SemanticTurnDetector`, `VoiceActivityDetector.set_partial_text`, and fixed `0.0` monotonic clock falsy bug
- `src/korusuke/voice/listener.py` — Added optional full-duplex AEC processing & `on_barge_in` interrupt trigger while preserving half-duplex default
- `src/korusuke/config.py` — Added `full_duplex_barge_in`, `barge_in_threshold`, `smart_endpointing`, `wake_backend` to `VoiceSettings`
- `src/korusuke/core/perception.py` — Wired `AcousticEchoCanceller`, `SemanticTurnDetector`, `OpenWakeWordBackend` selection, and TTS frame callbacks
- `src/korusuke/core/vision.py` — Added opt-in `inspect_screen_on_demand` with local Ollama VLM payload support & PIL/OCR fallback
- `src/korusuke/agent/pc_policy.py` — Added `vision_inspect` to `STANDARD_TOOLS`
- `src/korusuke/tools.py` — Wired `BrowserDOMController` (`read_page`, `dom_search`, `youtube_play`, `verify_dom`, `click`) and `vision_inspect` cleanly without circular imports
- `src/korusuke/ai/base.py` — Added `model_override` field to `AIContext`
- `src/korusuke/ai/model_manager.py` — Added `ModelTier`, `TieredModelRouter`, `VRAMBudgetSnapshot`, `VRAMOrchestrator`
- `src/korusuke/ai/ollama_provider.py` — Added `unload_model()` (`keep_alive=0`) and per-turn `model_override` support
- `src/korusuke/conversation.py` — Passed `model_override` cleanly into `AIContext`
- `src/korusuke/router.py` — Integrated `TieredModelRouter` and `VRAMOrchestrator.ensure_fit` for Ollama turns
- `src/korusuke/core/commands.py` — Added `/vram [unload <model>]` and `/tier` slash commands

---

## 3. Verification & Test Results

### Full Pytest Regression Suite
Ran after final code edits (`python -m pytest -v`):
- **Result:** **`102 passed, 0 failed, 0 skipped` in `50.14s`** (1 Starlette `httpx` deprecation warning in `fastapi.testclient`).
- Includes all **9 new Phase 4.0 tests** in `tests/test_phase4_0_voice_browser_vlm_vram.py`:
  1. `test_aec_suppresses_speaker_echo_and_detects_real_barge_in` — PASSED (`erle_db > 6.0`, no false echo trigger, human barge-in detected)
  2. `test_full_duplex_barge_in_listener_interrupts_tts` — PASSED
  3. `test_openwakeword_honest_missing_assets_and_injected_detection_with_cooldown` — PASSED
  4. `test_semantic_turn_detector_extends_hesitation_silence` — PASSED
  5. `test_browser_dom_security_guards` — PASSED (`file://`, `127.0.0.1`, sensitive purchase click rejected)
  6. `test_browser_dom_real_playwright_read_click_verify_and_cleanup` — PASSED (real Playwright Chromium navigated a local HTTP server, verified DOM, sanitized injected text, clicked link, confirmed page 2 title, and closed cleanly)
  7. `test_vision_on_demand_strict_policy_gate_and_vlm_mock` — PASSED
  8. `test_tiered_model_router_selects_fast_and_deep_honestly` — PASSED
  9. `test_vram_orchestrator_evicts_idle_ollama_model_and_overrides_model` — PASSED (`httpx.MockTransport` verified `keep_alive=0` eviction)

### Live Hardware & Environment Checks
- **RTX 5070 VRAM Telemetry (`/vram` & `VRAMOrchestrator`):** `GPU: NVIDIA GeForce RTX 5070 Laptop GPU | VRAM: 1750/8151 MiB used (6401 MiB free, speech reserve 750 MiB) | Loaded Ollama models: none`
- **Playwright Browser Executable Detection:** `Playwright available: True`, `detected_exe: C:\Program Files\Google\Chrome\Application\chrome.exe`.
- **Live Window Cleanup Verification:** `Get-Process chrome, brave, msedge, CalculatorApp, notepad | Measure-Object` -> **`0`** leftover windows/processes after all tests.

---

## 4. Honest Remaining Limitations & Blocked Live External Checks
1. **OpenWakeWord Acoustic Model Files (`models/wakeword/`):** `openwakeword 0.6.0` is installed, and `OpenWakeWordBackend` detects `.onnx`/`.tflite` files automatically if placed in `models/wakeword/`. No bundled wake `.onnx` assets ship in the repository and automatic downloads are intentionally disabled; `/wakeword` falls back cleanly to `WindowsGrammarWakeWordBackend` / `TranscriptWakeWordDetector`.
2. **External Playwright Network Check & Offline Ollama Daemon During Verification:** While Playwright Chromium launched and passed real DOM navigation/clicking/verification on local HTTP pages, navigating externally to `https://example.com` timed out at `10000ms` under the test session's network environment (`Page.goto: Timeout 10000ms exceeded`), and the Ollama daemon was not running at `127.0.0.1:11434` during the final smoke script (`WinError 10061` — mocked via `httpx.MockTransport` in tests).
3. **Full-Duplex Barge-In Default (`full_duplex_barge_in=False`):** Acoustic barge-in is opt-in via `VoiceSettings.full_duplex_barge_in = True` while `half_duplex_echo_guard` remains the conservative default until tuned with physical laptop speaker/mic placement.
4. **No Automatic VLM Model Pull:** Local multimodal VLM inspection works immediately once a user pulls an Ollama vision model (e.g., `ollama pull moondream` or `qwen2.5vl`) and enables `VisionPolicy(enabled=True, allow_screenshot_capture=True)`.
