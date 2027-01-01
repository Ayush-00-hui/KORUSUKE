# Phase R15.3 — Real-Time Conversation, Barge-In & R14 Gap Closure Report

**Status:** `IMPLEMENTED_AND_VERIFIED` (physical open-air speaker/mic tests honestly marked `NOT RUN`)
**Raw Results:** `docs/reports/r15_voice_benchmark_results.json`

## 1. Explicit Conversation State Machine (`src/korusuke/voice/state_machine.py`)
Added explicit `TRANSCRIBING`, `INTERRUPTED`, and `RECOVERING` states alongside `SLEEPING`, `WAKE_DETECTED`, `LISTENING`, `PROCESSING`, `ACTING`, `SPEAKING`, and `IDLE` — mapped cleanly to robot emotions. Verified full lifecycle transitions: `listening → transcribing → processing → acting → speaking → interrupted → recovering → idle`.

## 2. Acoustic Echo Cancellation & Barge-In Benchmark (`src/korusuke/voice/aec.py`)
*(Explicitly synthetic echo simulation — NOT proof of open-air physical speaker cancellation!)*
| Check | Result | Target |
| :--- | :---: | :---: |
| Echo-only false barge-in | **`False`** | `False` |
| Echo return loss enhancement (ERLE) | **`10.15 dB`** | `> 0 dB` |
| Human speech over playback detected | **`True`** | `True` |
| Detection-to-stop latency | **`34.26 ms`** | **`< 250 ms` PASS** |

## 3. End-to-End Voice Stage Latency Summary
| Stage | Measured | Notes |
| :--- | ---: | :--- |
| Deterministic routing / language switch | `0.8–3.5 ms` | Layer A (R13/R14 live) |
| Non-blocking semantic memory save | `2.44–2.76 ms` | Async background queue (R14.1) |
| Real 30-turn exact memory recall | `0.30–0.37 ms` | Layer A verified (R14.3) |
| Fast LLM warm TTFT (`V3.1 3B`) | `32–38 ms` | R12 measured |
| Kokoro CPU cold load | `854.5 ms` | Zero GPU VRAM used |
| Kokoro CPU warm synthesis P50 / P95 | `1,008.0 / 3,541.7 ms` | `RTF p50 = 0.231` |
| Barge-in detection-to-stop (synthetic) | `34.26 ms` | `< 250 ms` target met |

## 4. R14 Integration Gaps Closed (`src/korusuke/agent/uia_controller.py`)
- Enforced **`verify_foreground_unchanged()`** and **`cancel_event` emergency stop** directly inside actual UI dispatch points: `click_element()`, `type_text()`, and `scroll()`.
- Verified via `test_r15_3_uia_dispatch_cancel_enforced` (`3/3` UI actions blocked immediately when `cancel_event` is set).
- Re-verified R14 30-scenario evaluation post-R15 edits (result recorded in chat summary & task log).

## 5. Hardware-Dependent Tests Marked `NOT RUN`
- Physical microphone capture & ambient noise rejection (`NOT RUN — requires owner-present audio session`).
- Open-air speaker-to-mic AEC verification (`NOT RUN — requires owner-present physical speaker test`).
- Live wake-word false-activation test (`NOT RUN — requires owner-present ambient noise test`).
- Human listening preference scores (`PENDING_OWNER_SCORING` in `R15_HUMAN_LISTENING_SCORECARD.md`).

## 6. Strict Scope Preserved
No V4.5 LLM training, no automatic voice cloning, no unapproved model downloads, no production model promotion, no robot UI redesign, no Git commit or push.
