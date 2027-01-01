# KORUSUKE — R16.6 Real Voice Verification & Owner Scorecard

**Date:** 2027-01-01  
**Pipeline Verified:** `STT normalization -> consequential confidence guard -> brain routing -> response sanitization -> TTS emotion preset`.

## 1. Automated Code-Path Verification (`6/6 PASS`, Real Wall-Clock Timing)

| ID | Check | Status | Measured Time |
|---|---|---|---:|
| `VOC-01` | `normalize_hinglish_transcript("korusuke, brave kholoo")` (preserves `raw_text`) | **PASS** | real `perf_counter()` (in JSON) |
| `VOC-02` | `needs_clarification_for_consequential("delete all files", 0.30)` blocks | **PASS** | real `perf_counter()` |
| `VOC-03` | `needs_clarification_for_consequential("what is the time", 0.40)` allows read-only | **PASS** | real `perf_counter()` |
| `VOC-04` | `sanitize_for_speech('{"reply": "Battery is 80 percent."}')` strips JSON | **PASS** | real `perf_counter()` |
| `VOC-05` | `sanitize_for_speech("Traceback ...")` blocks debug leaks | **PASS** | real `perf_counter()` |
| `VOC-06` | `get_voice_preset("happy")` returns subtle speed/pause preset | **PASS** | real `perf_counter()` |

*(Exact sub-millisecond measurements stored in [`docs/reports/r16_6_acceptance_results.json`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/r16_6_acceptance_results.json).)*

## 2. Physical Acoustic Tests (`NOT RUN` — Owner-Guided Checklist)

All physical microphone/speaker tests are honestly marked **`NOT RUN`** because the owner was not present for live acoustic testing:

| ID | Scenario | Status | Owner Rating (1–5) | Notes |
|---|---|---|---|---|
| `VOC-07` | Live mic Hindi/Hinglish code-switching & accent (`"Korusuke, Brave kholo"`) | `NOT RUN` | `[ ]` | |
| `VOC-08` | Kokoro CPU speaker naturalness (`hf_alpha` / `hm_omega` / `af_heart` / `am_michael`) | `NOT RUN` | `[ ]` | Compare existing `voice_lab/samples/r15_human_compare/` WAVs |
| `VOC-09` | Real barge-in interruption (speak while robot talks → silence latency) | `NOT RUN` | `[ ]` | |
| `VOC-10` | Background TV/fan noise rejection & mic device change | `NOT RUN` | `[ ]` | |

**Target (pending owner measurement):** Warm first audible speech `< 2.0 s` (synthetic Kokoro CPU warm `p50` from R15: `1,008 ms`).
