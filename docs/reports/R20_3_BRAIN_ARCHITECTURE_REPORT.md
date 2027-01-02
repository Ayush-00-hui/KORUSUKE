# KORUSUKE — R20.3 Brain Architecture Report (Reversible Sticky 7B Profile)

**Date:** 2027-01-02 · **Scope:** Phase R20.3 (`src/korusuke/ai/model_manager.py`, `tests/test_r20_3_brain_profiles.py`)

## 1. Reversible `BrainProfile` Design

Existing production default remains **`BrainProfile.LIGHTWEIGHT`** (`korusuke-companion-v3_1:3b`) until explicit owner approval. No Ollama tags were modified, no models downloaded, and shadow candidates (`korusuke-companion-v4_4:3b`) remain strictly blocked from production routing in both profiles.

- **`BrainProfile.LIGHTWEIGHT` (preserved default):**
  - Deterministic reflex routes (`time/date`, `RAM/CPU/battery/disk`, exact memory, clear app commands, language preferences, cancel).
  - `korusuke-companion-v3_1:3b` for `fast`/`conversation` when `has_tools=False`.
  - Escalates to `qwen2.5:7b-instruct-q4_K_M` for tool/deep reasoning turns — causing costly `3B ↔ 7B` VRAM swaps (`11.2 s` P95 in real sessions).
- **`BrainProfile.QUALITY` (experimental 7B-sticky profile):**
  - Same deterministic reflex routes (`< 2 ms` P50, `82.4 ms` P95).
  - Keeps **`qwen2.5:7b-instruct-q4_K_M`** resident for normal conversation AND reasoning whenever `free_vram_mib >= 1000` (or unknown).
  - Automatically falls back to verified `korusuke-companion-v3_1:3b` if `free_vram_mib < 1000`.
  - Eliminates repeated `3B ↔ 7B` swapping on 8 GB GPUs.

## 2. Why `QUALITY` (`2048` ctx) Is Recommended for Owner Trial

- **Accuracy (R20.2 strict 180-case eval):** `qwen2.5:7b` **`75/180 (41.7%)`** vs `v3_1:3b` `31/180 (17.2%)` (`2.4×` higher, `< half` the unnecessary tool flags).
- **Full-Pipeline Latency (R20.3):** `S2_QUALITY_7B_STICKY_2048` beat `S1_LIGHTWEIGHT_3B_2048` on **warm P50 (`1,042.7 ms` vs `1,272.0 ms`)**, **warm P95 (`2,713.2 ms` vs `11,163.0 ms` — `4.1×` faster)**, and **deep turn (`1,069.8 ms` vs `6,026.5 ms` — `5.6×` faster)** with **`0 MiB` VRAM drift** (`6,498 → 6,498 MiB`, `1,393 MiB` free).
- **`2048` vs `4096` ctx:** `2048` ctx is faster (`P50 1,042.7 vs 1,213.3 ms`, `P95 2,713.2 vs 3,415.4 ms`), leaner (`-116 MiB` VRAM), and cooler (`76.6 °C` vs `83.0 °C`).
