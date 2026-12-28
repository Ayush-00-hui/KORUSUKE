# KORUSUKE — Voice Lab Final QA & V2 Readiness Report

**Date:** 2026-12-28  
**Scope:** Complete V1c–V1e Voice Lab (**Batch 1 + Batch 2 + Batch 3 / Steps 1–10**) inside `C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB`  
**Main Repository:** `C:\Users\AYUSH\Desktop\Korusuke` — **UNTOUCHED** (`## main...origin/main [ahead 1]` @ `0ae5f0959f4fd508382d57da2ce4b9aea4c41d97`)

---

## 1. End-to-End QA Summary (Step 10)

| Check | Environment | Status | Evidence |
| :--- | :--- | :---: | :--- |
| Main KORUSUKE baseline suite (Step 0) | Python `3.14.6` | **PASS** | `108 passed, 1 warning in 74.66s`; clean tree |
| Unit + dashboard + security tests | Python `3.14.6` | **PASS** | `9 passed, 3 deselected in 1.99s` (`test_dashboard.py` + `test_voice_lab.py`) |
| Integration (Kokoro + live `/api/generate` + `/api/level-match`) | Python `3.14.6` | **PASS** | `2 passed, 10 deselected in 2.63s` (raw WAV untouched; temp files cleaned) |
| Unit + dashboard + security tests | `.venv-chatterbox` (`3.12.10`) | **PASS** | `9 passed, 3 deselected in 1.95s` |
| Integration (Chatterbox local weights + import) | `.venv-chatterbox` (`3.12.10`) | **PASS** | `1 passed, 11 deselected, 1 warning in 7.84s` (`pkg_resources` warning from `resemble-perth`) |
| Local-only bind guard | Automated | **PASS** | `create_server("0.0.0.0", 0)` raises `ValueError` |
| Path traversal & invalid input guards | Automated | **PASS** | `/api/audio?path=../../README.md` → `403`; `samples/../../README.md` → `404`; bad engine/empty text/out-of-range speed & exaggeration/invalid scores/bad winner → `400` |
| Blank scorecard integrity | Automated | **PASS** | No scores pre-populated; tests run against isolated `tmp_path` so `reports/human_evaluations/` stays blank |
| Chatterbox 40-utterance Batch 2 CUDA run | `.venv-chatterbox` (`RTX 5070`) | **PASS** | `40/40` valid WAVs (`batch2_chatterbox_20261228_211615_f880c6`) |
| Kokoro 19-utterance Batch 2 CPU run | Python `3.14.6` | **PASS** | `19/19` valid WAVs (`batch2_kokoro_20261228_212030_eeff0f`) |
| Human listening scores & final voice approval | Ayush (human) | **NOT RUN** | Blank at `reports/HUMAN_LISTENING_SCORECARD.md` and `http://127.0.0.1:8787` |
| Main KORUSUKE runtime integration | Out of scope | **NOT RUN** | Explicitly NOT performed in V1c–V1e |

---

## 2. Engine Comparison & Recommendation (Pending Ayush's Ear Approval)

| Dimension | Kokoro-82M (`cpu / onnxruntime`) | Chatterbox Multilingual (`cuda / RTX 5070`) |
| :--- | :--- | :--- |
| Cold load | **`809.1 ms`** | `10904.0 ms` (`13.5×` slower) |
| Warm median / P95 latency (Step 6) | **`978.2 / 1505.8 ms`** | `4462.0 / 9039.4 ms` |
| Warm median RTF | **`0.209`** (5× faster than real time) | `1.023` (borderline real time) |
| Peak process RSS | **`900.9 MB`** | `3181.6 MB` |
| GPU VRAM (model reserved) | **`0 MB` (CPU)** | **`3606.0 MB`** (`5573 MiB` total system peak) |
| Coexists with `qwen2.5:7b-instruct-q4_K_M` on 8 GB RTX 5070? | **YES** | **NO** (`~10.1 GB` combined > `7.96 GB` VRAM) |
| Native expressive controls | None (preset + speed) | `exaggeration` + `cfg_weight` (prosody intensity; **not** discrete emotions) |
| Repeatability / hallucination risk | **Deterministic**, zero alignment warnings | Seed-sensitive (`happy_hinglish` `rep3` looped to `9.36 s`); **`40/40`** forced-EOS warnings (`7` `token_rep`, `1` `align_rep`) |
| Streaming / TTFA | Full-utterance (`N/A`) | Full-utterance (`N/A`) |

### Recommended Architecture (Engineering Perspective — Human Scores Still Required!)
1. **Do NOT replace Kokoro blindly based on speed alone.** Listen to the side-by-side and blind A/B samples first using the dashboard (`http://127.0.0.1:8787`).
2. **Most practical laptop architecture (RTX 5070 8 GB + Qwen 2.5 7B):** **Hybrid Dual-Engine** — keep **Kokoro-82M CPU** as the fast, reliable, zero-VRAM default voice (great for turn-taking and offline/Pi fallback), and reserve **Chatterbox CUDA** (or **Indic Parler-TTS** if Ayush approves gated HF access) for expressive non-urgent replies via sequential GPU scheduling / separate worker process, **or** co-host it on a future higher-VRAM server (e.g. DGX Spark).
3. **Never promise full-duplex streaming from Chatterbox's base API:** both engines generate full utterances. Sentence-level chunking + cancellation will remain necessary in the main KORUSUKE runtime.

---

## 3. Integration Feasibility Assessment (For Future V2 — NOT Implemented Here)

| Requirement | Kokoro-82M (current) | Chatterbox Multilingual |
| :--- | :--- | :--- |
| Non-blocking playback | **Yes** (already used) | **Yes** (worker subprocess + queue) |
| Streaming text input | Sentence-chunked only | Sentence-chunked only |
| Cancellation / interruption | **Yes** | Needs subprocess/token abort hook |
| PCM callbacks for AEC | **Yes** | **Yes** (24 kHz float32/int16 output) |
| Per-utterance language selection | **Yes** (`hi` / `en-us` / `en-gb`) | **Yes** (`hi` / `en`; no native `hinglish`) |
| Per-utterance emotional conditioning | **No** | **Partial** (`exaggeration`/`cfg_weight` intensity only; not named emotions) |
| Stable speaker identity | **Yes** (fixed preset) | **Yes** (fixed `conds.pt` or authorized reference WAV) |
| GPU memory orchestration | **Not needed** (CPU) | **Required** (cannot share 8 GB with Qwen 7B) |
| Separate inference worker process | Optional | **Recommended** (keeps Python 3.12 + `torch cu128` isolated from main app) |
| `AffectiveGuidance.tts_rate_delta` | Ready to wire (`speed`) | Not natively supported |

---

## 4. Known Issues & Limitations

1. **Chatterbox repetition / EOS artifacts:** Every run logged `alignment_stream_analyzer` EOS forcing (`32` `long_tail`, `7` `token_rep`, `1` `align_rep` causing a `9.36 s` runaway on `happy_hinglish` `seed=44`). Production integration would need max-duration guards + retry on `alignment_repetition`.
2. **No native Roman Hinglish `language_id`:** Upstream Chatterbox accepts 23 ISO codes (`hi`, `en`, etc.) and rejects `"hinglish"`. Devanagari transliteration (`step4b_devanagari`) eliminated repetition warnings in the tested subset — needs Ayush's ear check.
3. **16 GB RAM headroom:** Chatterbox uses `~3.18 GB` RSS; keep heavy desktop apps closed or offload to a worker.
4. **No live dashboard Playwright screenshot run:** Dashboard HTML/JS/CSS, all HTTP endpoints, security guards, live Kokoro generation, and level-matching were verified via automated Python HTTP tests; browser visual inspection awaits Ayush opening `http://127.0.0.1:8787`.
5. **Chatterbox live generation via dashboard UI button:** Adapter & CLI ran all 40 WAVs cleanly in `.venv-chatterbox`, and the dashboard delegates to the identical subprocess command; run one interactive test via UI after launching `python dashboard\server.py`.
6. **Upstream deprecation warnings (non-fatal):** `diffusers` `LoRACompatibleLinear`, `torch.backends.cuda.sdp_kernel()`, and `resemble-perth` `pkg_resources`.

---

## 5. Next-Phase Proposal — Original Companion Voice Identity (V2)

1. **Complete Human Evaluation First:** Ayush listens in Blind A/B mode (`http://127.0.0.1:8787`), fills in `reports/HUMAN_LISTENING_SCORECARD.md` (or the **Human Scorecard** tab), and decides:
   - Whether Devanagari transliteration improves Hinglish quality enough to adopt a lightweight Roman→Devanagari pre-normalizer (preserving technical English tokens!).
   - Whether to also evaluate **`ai4bharat/indic-parler-tts`** (`Apache 2.0`, `~0.9B`, gated HF agreement — supports **natural-language style/emotion prompts** without reference cloning!).
2. **Design an Original Voice Identity (Ethical & Authorized):** Record a clean, consented, original playful studio-style reference (or synthesize via descriptive prompt in Indic Parler-TTS) — **never** clone copyrighted cartoon audio.
3. **Wire `AffectiveGuidance.tts_rate_delta`** in the main KORUSUKE repository (once V2 integration is approved) for subtle speed pacing with Kokoro today, and design a clean IPC worker protocol so expressive GPU TTS can run asynchronously on a future DGX Spark / higher-VRAM machine while laptop/Pi stay fast and light.

---

## 6. Key Artifacts & Reproduction

- **Launch Dashboard:**
  ```powershell
  cd C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB
  python dashboard\server.py --port 8787
  # Open http://127.0.0.1:8787
  ```
- **Pinned Chatterbox deps:** `requirements-chatterbox.lock.txt`
- **All Reports:** `BASELINE_VERIFICATION.md`, `MODEL_COMPATIBILITY.md`, `HISTORICAL_BASELINE_SUMMARY.md`, `BATCH_1_REPORT.md`, `BATCH_2_REPORT.md`, `HUMAN_LISTENING_SCORECARD.md`, `FINAL_V2_READINESS_REPORT.md`
- **Raw Data:** `reports/benchmark_results.csv` (immutable 22-sample Kokoro baseline), `reports/batch2_comparison_summary.json`, `reports/runs/chatterbox_20261228_211040_42c829/`, `reports/runs/batch2_chatterbox_20261228_211615_f880c6/`, `reports/runs/batch2_kokoro_20261228_212030_eeff0f/`.

*(No experimental engine has been integrated into `C:\Users\AYUSH\Desktop\Korusuke`, and no server was left running in the background.)*
