# KORUSUKE — Phase 3 Evaluation & Reliability Gate Report

Date: 2026-12-25
Machine: ASUS TUF A16 (`AMD Ryzen 9 8940HX 16C/32T`, `15.22 GB` RAM, `NVIDIA GeForce RTX 5070 Laptop GPU` `8151 MiB` VRAM, Driver `621.40`, `CUDA 12.8`, `PyTorch CUDA=True`, Python `3.14.6`)
Branch: `feat/phase-3-0-cognitive-intelligence`

## 1. Automated Regression Suite (`python -m pytest -v`)
- **Result**: **`80 passed, 0 failed, 0 skipped`** in **`19.37s`** across `19` test files (`tests/test_config.py` through `tests/test_phase3_reliability_gate.py`).
- **Migration Coverage**: `test_persistent_memory_v1_to_v2_migration_preserves_all_data` verified upgrading an authentic pre-Phase-3.2 v1 SQLite database cleanly into `v2` (`long_term_memories` & retrieval intact, zero data loss).

## 2. Section 26 Evaluation Suite (`python scripts/qa/qa_phase3_eval_200.py`)
- **Mode**: `deterministic_offline_and_simulated_voice`
- **Total / Passed / Failed**: **`200 / 200 / 0` (`100.0%`)** in **`2,144.55 ms`**.
- **Covered Categories**: Deterministic EN/Hinglish routing (60 cases), informational/shutdown-guard/reasoning (40 cases), prohibited-tool blocking (40 cases), memory save/delete & RAG honest-empty fallback (30 cases), feedback learning, clarification, and room-silence non-amplification voice checks (30 cases).

## 3. Headless Voice Pipeline & Pygame UI Gate (`python scripts/qa/qa_step4_voice_and_ui.py`)
- **Audio & STT (synthesized SAPI WAV -> `faster-whisper`)**:
  - Detected `13` sounddevice / `2` WinMM devices; captured `15,360` real mic bytes (`ambient_rms = 0.00548`).
  - Recognized `"Hey Korusuke, check battery status."` (`lang=en`, `conf=0.69`, latency `4,775.2 ms`).
  - Transcript wake match: `detected=True`, phrase `"hey korusuke"`, confidence `1.0`.
  - Continuous listener echo guard: `echo_guard_dropped=True`, `dispatched_transcripts=["check battery status."]`.
- **Neural TTS**: `KokoroTTS` (`af_heart — EN Female (Warm)`): `was_speaking=True`, `stopped_cleanly=True`, `callbacks_fired=True`.
- **Pygame UI Responsiveness**: All `14` emotions tested, settings tabs `[0, 1, 2, 3]` drawn cleanly, fullscreen toggle OK, `136` frames rendered during background turn (`frame_avg_ms = 1.53 ms`, `frame_max_ms = 2.15 ms`).

## 4. Latency & Memory Benchmark (`python scripts/benchmark.py`)
- **Controller init time**: `220.32 ms`
- **Avg turn latency (mock + SQLite, 100 turns)**: `4.96 ms`
- **Avg SQLite summary query (100 queries)**: `0.025 ms`
- **Avg UI frame render (960x660, 140 frames, 14 emotions)**: `1.71 ms` (`584.2 FPS` theoretical max)
- **Python heap (end / peak)**: `3.61 MB / 3.66 MB`
- **Process RSS (WorkingSet)**: `567.71 MB`
- **Smoke Test (`python run.py --smoke-test`)**: Passed (`exit 0`, `SMOKE_OK provider=mock emotion=happy`).

## 5. Honest Separation of Offline vs Live User Gates
- **Ollama Daemon (`127.0.0.1:11434`)**: Local Ollama server was offline during this automated gate; offline fallback, `MockAIProvider` continuity, and mocked native Ollama tool-calling (`httpx.MockTransport`) all passed cleanly, while live RTX 5070 `qwen2.5:7b-instruct-q4_K_M` multi-turn soak remains pending Ollama server startup.
- **Physical Human Voice & Listening**: Synthesized WAV speech & ambient capture passed cleanly; interactive physical human wake-word speaking (`"Hey Korusuke"`) and human TTS listening approval remain manual gates per policy (never marked passed via simulation).
