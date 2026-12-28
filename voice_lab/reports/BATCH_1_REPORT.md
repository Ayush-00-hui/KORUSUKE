# KORUSUKE — Expressive Voice Lab Batch 1 Report

**Date:** 2026-12-28  
**Scope:** **BATCH 1 ONLY** (Step 1: Voice Lab corrections, Step 2: Chatterbox compatibility & isolated environment, Step 3: first real Chatterbox 4-utterance CUDA inference)  
**Main Repository:** `C:\Users\AYUSH\Desktop\Korusuke` — **UNTOUCHED** (`## main...origin/main [ahead 1]` @ `0ae5f0959f4fd508382d57da2ce4b9aea4c41d97`)  
**Voice Lab:** `C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB`

---

## Executive Status Table

| Step | Check | Status | Evidence |
| :--- | :--- | :--- | :--- |
| Step 0 | Main KORUSUKE baseline gate (read-only) | **PASS** | `108 passed, 1 warning in 74.66s`; clean working tree @ `0ae5f09`; `qwen2.5:7b-instruct-q4_K_M` verified against real Ollama |
| Step 1 | Voice Lab audit fixes (7 identified issues) | **PASS** | `5 passed` pure unit tests in **both** Python `3.14.6` & `.venv-chatterbox` (`3.12.10`); Kokoro integration `1 passed` |
| Step 1 | Immutable 22-sample baseline preserved | **PASS** | `reports/benchmark_results.csv` and all 22 `samples/*.wav` untouched; exact summary at `reports/HISTORICAL_BASELINE_SUMMARY.md` |
| Step 2 | Isolated Python 3.12 venv + PyTorch `2.9.0+cu128` | **PASS** | `RTX 5070 Laptop GPU`, `cap: (12, 0)`, `sm_120 in arch: True`, `CUDA_MATMUL_OK: -18816.0` |
| Step 2 | `chatterbox-tts==0.1.7` + selective weights (`3.21 GB`) | **PASS** | Installed `--no-deps` + pinned deps (excluding `gradio`, keeping `torch 2.9.0+cu128`); 6 files (`3208.96 MB`) downloaded into `models/chatterbox/5bb1f6ee58` (outside Git) |
| Step 2 | Upstream source audit (`chatterbox/mtl_tts.py`) | **PASS** | `weights_only=True`, no `trust_remote_code`, built-in `perth.PerthImplicitWatermarker()`, 23 languages (`hi`/`en`, no native `hinglish`) |
| Step 3 | First real Chatterbox 4-utterance CUDA run | **PASS** | Run `chatterbox_20261228_211040_42c829`: **`4/4` succeeded**, `wav_valid=true`, warm `3078.2–3868.2 ms` (`RTF 0.819–0.871`) |
| Step 3 | Human listening evaluation (pronunciation/expressiveness) | **NOT RUN** | Pending Ayush listening to the 4 generated WAVs |
| Batch 2–3 | Steps 4–10 (extended eval, emotion sweep, dashboard) | **NOT RUN** | Explicitly NOT started |

---

## 1. Files Changed (Voice Lab Only)

No files were modified inside `C:\Users\AYUSH\Desktop\Korusuke`.

Inside `C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB`:
- **Created:** `pytest.ini` — registers `integration` marker.
- **Created:** `engines/base.py` — `MemorySampler` (sampled peak RSS & system GPU VRAM via `nvidia-smi`), `to_portable_relpath()`, `compute_rtf()`, `validate_wav()`, `write_pcm16_wav()`, `SynthRecord`, `write_records_csv()`, and `render_summary_markdown_from_rows()`.
- **Updated:** `engines/kokoro_engine.py` — uses `engines/base.py`, tracks `run_id`, honest `ttfa_ms="N/A (full-utterance)"`, `MemorySampler`, `validate_wav()`, portable relative paths.
- **Created:** `engines/chatterbox_engine.py` — modular Chatterbox Multilingual adapter using `engines/base.py`, pinned revision (`5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18`), selective download into `models/chatterbox/`, explicit `language_id` mapping (honestly flagging Roman Hinglish → `hi`), reproducible seed, native controls metadata, `punc_norm` recording, and PyTorch CUDA allocated/reserved peak memory stats.
- **Updated:** `scripts/voice_lab_cli.py` — unique run-scoped dirs, auto-generated `SUMMARY.md` + `run_manifest.json`, explicit `succeeded`/`failed` counts, nonzero error exit codes, `summarize` subcommand, and full `--engine chatterbox` support (`--ids`, `--device`, `--lang`, `--exaggeration`, `--cfg-weight`, `--seed`, `--allow-download`).
- **Updated:** `tests/test_voice_lab.py` — 5 independent unit tests + 2 `@pytest.mark.integration` tests (1 Kokoro, 1 Chatterbox).
- **Created:** `reports/HISTORICAL_BASELINE_SUMMARY.md` — exact summary from untouched `reports/benchmark_results.csv`.
- **Created (gitignored):** `.venv-chatterbox/` (`Python 3.12.10` + `torch 2.9.0+cu128` + `chatterbox-tts 0.1.7`), `models/chatterbox/5bb1f6ee58/` (`3208.96 MB`).
- **Created (verification artifacts):**
  - `samples/runs/kokoro_20261228_205621_2c9206/kokoro_hf_alpha_neutral_hi.wav` (+ `.json`)
  - `samples/runs/chatterbox_20261228_211040_42c829/chatterbox_{neutral_hi,english,happy_hinglish,playful}.wav` (+ `.json`)
  - `reports/runs/chatterbox_20261228_211040_42c829/{benchmark_results.csv,SUMMARY.md,run_manifest.json}`
- **Updated:** `reports/BATCH_1_REPORT.md` (this file).

---

## 2. Original Issues Corrected (Step 1)

| # | Original Issue | Resolution | Status |
| :--- | :--- | :--- | :--- |
| 1 | Markdown benchmark summary did not match latest CSV | `summarize` CLI subcommand + `render_summary_markdown_from_rows()`; exact `HISTORICAL_BASELINE_SUMMARY.md` generated | **PASS** |
| 2 | Process RSS snapshots labeled "peak RAM" | Replaced with `rss_before_mb`, `rss_after_mb`, and background-sampled `sampled_peak_rss_mb` | **PASS** |
| 3 | GPU memory snapshots treated as peak GPU usage | Replaced with `sys_gpu_vram_before_mb`, `sys_gpu_vram_after_mb`, `sampled_peak_sys_gpu_vram_mb` (+ PyTorch `cuda_peak_allocated_mb` / `cuda_peak_reserved_mb` for Chatterbox) | **PASS** |
| 4 | Repeated runs overwrote previous outputs | Unique `run_id` folders under `samples/runs/<run_id>/` and `reports/runs/<run_id>/` | **PASS** |
| 5 | Full-utterance synthesis labeled as streaming TTFA | Explicitly records `streaming_mode="full_utterance"` and `ttfa_ms="N/A (full-utterance)"` | **PASS** |
| 6 | CLI exited `0` on errors | Returns exit `1` on failed/invalid records and exit `2` when blocked | **PASS** |
| 7 | Tests depended partly on external assets | Separated 5 pure unit tests from 2 `@pytest.mark.integration` tests | **PASS** |

---

## 3. Test Results

| Environment / Command | Status | Result |
| :--- | :--- | :--- |
| Main repo `python -m pytest -v` (Step 0) | **PASS** | `108 passed, 1 warning in 74.66s` |
| Main repo `git status --short --branch` | **PASS** | `## main...origin/main [ahead 1]` (clean working tree) |
| Python `3.14.6`: `pytest -m "not integration" -v` | **PASS** | `5 passed, 2 deselected in 0.81s` |
| Python `3.14.6`: `pytest -m integration -k kokoro -v` | **PASS** | `1 passed, 6 deselected in 0.13s` |
| `.venv-chatterbox` (`3.12.10`): `pytest -m "not integration" -v` | **PASS** | `5 passed, 2 deselected in 0.20s` |
| `.venv-chatterbox` (`3.12.10`): `pytest -m integration -k chatterbox -v` | **PASS** | `1 passed, 6 deselected, 1 warning in 7.56s` (`pkg_resources` deprecation warning from `resemble-perth`) |
| `.venv-chatterbox` CUDA `sm_120` tensor check | **PASS** | `torch 2.9.0+cu128`, `cap: (12, 0)`, `sm_120 in arch: True`, `CUDA_MATMUL_OK: -18816.0` |
| Step 3 Chatterbox 4-utterance run | **PASS** | `total=4 succeeded=4 failed=0`, all `wav_valid=true`, `error=""` |

---

## 4. Exact Model & Dependency Versions

### Kokoro-82M Baseline (CPU)
- `kokoro-v1.0.onnx` (`sha256:7d5df8ecf7d4`) + `voices-v1.0.bin`
- `kokoro-onnx 0.4.7`, `onnxruntime 1.31.0`, Python `3.14.6` (Apache 2.0, ungated)

### Chatterbox Multilingual (CUDA — `.venv-chatterbox`)
- **HF Repo / Pinned SHA:** `ResembleAI/chatterbox` @ `5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18` (MIT, `gated=False`)
- **Downloaded Weights (`models/chatterbox/5bb1f6ee58`, `3208.96 MB` total):**
  - `t3_mtl23ls_v2.safetensors` (`2143.99 MB`)
  - `s3gen.pt` (`1057.17 MB`)
  - `ve.pt` (`5.70 MB`)
  - `Cangjie5_TC.json` (`1.92 MB`)
  - `conds.pt` (`0.11 MB`)
  - `grapheme_mtl_merged_expanded_v1.json` (`0.07 MB`)
- **Runtime Dependency Note:** `spacy-pkuseg` automatically fetched `spacy_ontonotes.zip` (`34.6 MB`) to `C:\Users\AYUSH\.pkuseg\spacy_ontonotes.zip` on first import/run.
- **Installed Versions (`.venv-chatterbox`):** `chatterbox-tts==0.1.7`, `torch==2.9.0+cu128`, `torchaudio==2.9.0+cu128`, `transformers==5.2.0`, `diffusers==0.29.0`, `safetensors==0.5.3`, `numpy==1.26.4`, `librosa==0.11.0`, `s3tokenizer==0.3.0`, `resemble-perth==1.0.1`, `conformer==0.3.2`, `spacy-pkuseg==1.0.2`, `pykakasi==2.3.0`, `pyloudnorm==0.2.0`, `omegaconf==2.4.0`, `psutil==7.2.2`, `pytest==9.2.0`
- **Intentional Pip Overrides (documented):**
  - `torch==2.9.0+cu128` & `torchaudio==2.9.0+cu128` (overrides `chatterbox-tts 0.1.7`'s `torch==2.6.0` pin because RTX 5070 Blackwell `sm_120` requires `>=2.7/2.8+ cu128`).
  - `gradio==6.8.0` omitted (not needed for Batch 1 CLI/adapter work).
- **Audio Watermark:** `perth.PerthImplicitWatermarker()` enabled (upstream default).

### Main Project LLM (Untouched)
- `qwen2.5:7b-instruct-q4_K_M` (`config/settings.yaml`, `ollama ps` empty during TTS benchmarks).

---

## 5. Actual Inference Device & Host Resources

- **Host:** ASUS TUF A16 — AMD Ryzen 9 8940HX, Windows `10.0.26300`, `16.34 GB` RAM (`3.94 GB` free right before Step 3 run), `335.02 GB` free disk before downloads.
- **Kokoro device:** `cpu (onnxruntime)`
- **Chatterbox device:** `cuda (NVIDIA GeForce RTX 5070 Laptop GPU)` (`8151 MiB` total VRAM, `sm_120`)

---

## 6. Generated WAV File Paths

### Immutable Kokoro Baseline (`samples/`, 22 WAVs — untouched)
- `kokoro_hf_alpha_neutral_hi_cold.wav` + 21 warm WAVs covering all 12 utterances (`hf_alpha`, `af_heart`, `hm_omega`).

### New Step 1 Kokoro Run-Scoped WAV
- `C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB\samples\runs\kokoro_20261228_205621_2c9206\kokoro_hf_alpha_neutral_hi.wav`

### New Step 3 Chatterbox Multilingual 4-Utterance WAVs (`24000 Hz`, `seed=42`, `exaggeration=0.5`, `cfg_weight=0.5`, `builtin_conds.pt`)
- `C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB\samples\runs\chatterbox_20261228_211040_42c829\chatterbox_neutral_hi.wav` (`hi`, native)
- `C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB\samples\runs\chatterbox_20261228_211040_42c829\chatterbox_english.wav` (`en`, native)
- `C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB\samples\runs\chatterbox_20261228_211040_42c829\chatterbox_happy_hinglish.wav` (`hi`, mapped from Roman Hinglish)
- `C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB\samples\runs\chatterbox_20261228_211040_42c829\chatterbox_playful.wav` (`hi`, mapped from Roman Hinglish)

---

## 7. Benchmark Measurements

### Kokoro-82M Baseline (Immutable 22-Sample CPU Run)
- **Cold load:** `894.1 ms` | **Cold gen (`neutral_hi`):** `853.6 ms` (`dur = 3.84 s`, `RTF = 0.222`)
- **Warm gen (21 runs):** avg **`925.4 ms`** (`530.9–1276.5 ms`) | **Warm RTF:** avg **`0.206`** (`0.172–0.253`)
- **Observed RSS snapshot (legacy):** `528.0–718.6 MB` | **System GPU VRAM snapshot:** `2375–3012 MiB`

### Chatterbox Multilingual Step 3 Run (`chatterbox_20261228_211040_42c829`, RTX 5070 CUDA)
- **Cold load:** **`13532.7 ms`** (`13.5 s`)
- **Warm summary (3 runs):** avg **`3576.0 ms`** (`3078.2–3868.2 ms`) | avg RTF **`0.852`** (`0.819–0.871`)
- **Streaming / TTFA:** `full_utterance` (`N/A`)

| Utterance | `lang_id` | Cold | Gen (ms) | Dur (s) | RTF | Sampled Peak RSS (MB) | PyTorch Peak Alloc / Resv (MB) | Sys GPU Peak (MiB) | Valid |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `neutral_hi` | `hi` | True | `30451.0` | `3.96` | `7.690` | `3161.5` | `3193.0 / 3342.0` | `6006` | True |
| `english` | `en` | False | `3078.2` | `3.76` | `0.819` | `3167.0` | `3218.1 / 3362.0` | `5996` | True |
| `happy_hinglish` | `hi` | False | `3781.6` | `4.36` | `0.867` | `3171.8` | `3222.2 / 3382.0` | `6046` | True |
| `playful` | `hi` | False | `3868.2` | `4.44` | `0.871` | `3175.0` | `3221.0 / 3382.0` | `6046` | True |

> **VRAM & LLM coexistence note:** Chatterbox alone allocated **`~3.12–3.22 GB`** VRAM (`~3.38 GB` reserved). Combined with Windows desktop overhead (`~2.5 GB`), total system GPU usage peaked at **`6046 / 8151 MiB`**, leaving `~2.1 GB` free — **not enough** to keep `qwen2.5:7b-instruct-q4_K_M` (`~4.7 GB`) loaded simultaneously in VRAM. Concurrent GPU scheduling will need sequential offloading or a separate strategy evaluated in Batch 2.

---

## 8. Warnings, Failed Experiments & Known Limitations

1. **Alignment Analyzer Warnings (listen carefully!):**
   - `neutral_hi`, `happy_hinglish`, `playful`: `forcing EOS token, long_tail=tensor(True), alignment_repetition=tensor(False), token_repetition=False`
   - `english`: `Detected 2x repetition of token 6405` → `forcing EOS token, token_repetition=True` (check whether the tail of `chatterbox_english.wav` has a brief repeat or clipped ending).
2. **Cold First-Run Latency (`30.45 s`):** First `generate()` paid CUDA kernel warmup + `spacy_ontonotes.zip` download (`34.6 MB`); subsequent warm runs dropped to **`3.08–3.87 s` (`RTF 0.82–0.87`)**.
3. **No Native Roman Hinglish Language ID:** Upstream Chatterbox Multilingual supports 23 IDs (`hi`, `en`, etc.) and throws `ValueError` for `"hinglish"`. `happy_hinglish` and `playful` were mapped to `language_id="hi"` and logged explicitly; testing `"en"` or Devanagari transliteration belongs to Batch 2.
4. **System RAM Tight:** Process RSS reached **`3175.0 MB`** (`3.10 GiB`) on a host with only `3.94 GB` free RAM prior to launch.
5. **Upstream Deprecation Warnings (non-fatal):** `diffusers` `LoRACompatibleLinear`, `torch.backends.cuda.sdp_kernel()`, and `resemble-perth` `pkg_resources` deprecation warnings.
6. **Zero runtime failures** in Step 1–3 (`4/4` Chatterbox WAVs valid, `1/1` Kokoro run-scoped WAV valid, all unit & integration tests passing).

---

## 9. Reproduction Commands

```powershell
cd C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB

# Unit tests (no external model weights required)
python -m pytest -m "not integration" -v
.\.venv-chatterbox\Scripts\python.exe -m pytest -m "not integration" -v

# Engine-specific integration tests
python -m pytest -m integration -k kokoro -v
.\.venv-chatterbox\Scripts\python.exe -m pytest -m integration -k chatterbox -v

# Re-run the Step 3 4-utterance Chatterbox CUDA benchmark (uses already-downloaded weights)
.\.venv-chatterbox\Scripts\python.exe scripts\voice_lab_cli.py benchmark --engine chatterbox --ids "neutral_hi,english,happy_hinglish,playful" --device cuda --seed 42

# Play the 4 generated Chatterbox WAVs
python scripts\voice_lab_cli.py play --wav samples\runs\chatterbox_20261228_211040_42c829\chatterbox_neutral_hi.wav
python scripts\voice_lab_cli.py play --wav samples\runs\chatterbox_20261228_211040_42c829\chatterbox_english.wav
python scripts\voice_lab_cli.py play --wav samples\runs\chatterbox_20261228_211040_42c829\chatterbox_happy_hinglish.wav
python scripts\voice_lab_cli.py play --wav samples\runs\chatterbox_20261228_211040_42c829\chatterbox_playful.wav
```

---

## 10. Scope Confirmation

**Batch 2 (Steps 4–6) and Batch 3 (Steps 7–10) have NOT been started.** Only the 4 Step 3 Chatterbox utterances were generated. Main repository `C:\Users\AYUSH\Desktop\Korusuke` remains untouched. Waiting for Ayush to listen to the 4 WAVs and explicitly approve Batch 2 (Steps 4–6).
