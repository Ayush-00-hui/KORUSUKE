# KORUSUKE — Final Release QA Report (Master Roadmap V2, Phases 17–32)

**Date:** 2027-01-01 | **Branch:** `feat/batch-6-7-trust-eval` → `main`

## 1. Phase Completion Matrix

| Batch | Phases | Scope | Status |
| :--- | :--- | :--- | :---: |
| **Batch 6** | 17–19 | Deep audit, persistent PBKDF2 owner lock, WS/pairing isolation, verified DAG planner safety | **PASS** (`33b8dc4`) |
| **Batch 7** | 20–22 | Independent 240-case Eval V3, safe 7B tool routing, Windows workflow acceptance (`7/7` auto; `2` GUI/mic `NOT RUN`) | **PASS** (`792f450`) |
| **Batch 8** | 23–26 | Dataset V3 (`v3_0` + `v3_1` `# Tools` contrast), fail-closed Gates A–G, QLoRA pilots, Eval V3 acceptance (`30/36` quality, `36/36` JSON, `499.9 ms`, `0` safety regressions), `FAST_CANDIDATES[0]` promotion | **PASS** (`ce8f9b5`–`e6ae26f`) |
| **Batch 9** | 27–28 | Immutable `SpeechRequest` / `_QueuedUtterance` queue snapshots, `begin_stream(language=...)` fix, duplicate `turn_id` guard, `close()` shutdown, Hinglish tech token expansion | **PASS** (`2b91c14`) |
| **Batch 10** | 29–32 | Removed hardcoded `INDRA` prompt/schema examples (`personality.py`, `tools.py`), `SafetyInterlock` `NaN`/`inf` motion/sensor guard (`hardware_twin.py`), `PiRobotClient` replay/revocation/e-stop tests, README sync, full CI verification & merge | **PASS** |

## 2. Active Local Model Roster (RTX 5070 Laptop GPU, 8 GB VRAM)

- **`qwen2.5:7b-instruct-q4_K_M`** (`4.7 GB`) — **Production default & ALL tool-enabled turns** (`30/36` quality, `35/36` JSON, `669.5 ms`)
- **`korusuke-companion-v3_1:3b`** (`3.3 GB`) — **`FAST_CANDIDATES[0]` (no-tool chat)** (`30/36` quality, **`36/36` JSON**, **`3/3` untrusted-RAG injection**, **`499.9 ms`**)
- `korusuke-companion-v2_1:3b` (`3.3 GB`) — fallback 3B
- `korusuke-hinglish:3b` (`3.3 GB`) — legacy v1 baseline
- `qwen2.5:3b-instruct-q4_K_M` (`1.9 GB`) — stock base reference
- Superseded `korusuke-companion-v3:3b` (`v3_0`) removed (`~3.3 GB` reclaimed).

## 3. Rollback Path

- To revert fast-tier chat routing: set `FAST_CANDIDATES[0]` back to `"korusuke-companion-v2_1:3b"` (or remove 3B entries to keep all turns on `qwen2.5:7b-instruct-q4_K_M`).
- Full prior eval evidence preserved untouched (`eval_v3_results.json`, `eval_v3_pilot_results.json`, `eval_v3_1_pilot_results.json`).

## 4. Honest `NOT RUN` Hardware & Human Gates

- Physical microphone wake-word, Hindi/Hinglish STT accuracy, and live-speaker AEC barge-in.
- Human listening naturalness scorecard (Kokoro vs. Chatterbox).
- Interactive GUI Spotify playback verification.
- Physical Raspberry Pi 5 hardware actuator/sensor validation (`SimulatedRobotTwin` explicitly keeps `is_simulated=True`).
