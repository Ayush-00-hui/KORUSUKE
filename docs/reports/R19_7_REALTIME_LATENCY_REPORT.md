# KORUSUKE — R19.7 Real-Time Voice Latency Report

**Date:** 2027-01-02 · **Evidence Class:** `UNIT_AND_LOCAL_CPU_ONLY` (physical acoustic timing honestly marked `NOT RUN`)  
**Raw Evidence:** `docs/reports/R19_7_LISTENING_ACCURACY_RESULTS.json`

| Pipeline Stage | Measured Value | Evidence Class |
|---|---:|---|
| `normalize_hinglish_transcript()` + consequential guard | **`23.16 µs`** avg | Local CPU microbenchmark |
| `SentenceStreamBuffer.push()` | **`9.06 µs`** avg (`200` chunks) | Local CPU microbenchmark |
| `sanitize_for_speech()` + `get_voice_preset()` | **`8.28 µs`** avg | Local CPU microbenchmark |
| In-flight `interrupt_speech()` stop return | **`0.00 ms`** | Stubbed TTS object |
| FSM transition to `INTERRUPTED` + epoch bump | **`0.01 ms`** | Unit / in-process |
| End-of-speech → final transcript (mic) | **`NOT RUN`** | Requires owner-present mic |
| Transcript → first token (live LLM) | `56.3 ms` warm `v3_1:3b` (ref: R18.9) | Live Ollama |
| First token → first audible speech (speaker) | **`NOT RUN`** | Requires owner-present speaker |
| Physical barge-in → speaker silence | **`NOT RUN`** | Requires owner-present mic + speaker |
| False wake-up rate (quiet + fan/ambient) | **`NOT RUN`** | Requires owner-present room test |

No hard real-time acoustic guarantees are claimed without owner-present physical audio evidence.
