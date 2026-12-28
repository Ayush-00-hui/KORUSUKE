# KORUSUKE — Expressive Voice Lab Batch 2 Report (Steps 4–6)

**Date:** 2026-12-28  
**Scope:** **BATCH 2 ONLY** (Step 4: extended 12-utterance + Hinglish ablation, Step 5: native emotion/prosody sweep, Step 6: comparable Kokoro vs Chatterbox repeated benchmarks + Qwen 2.5 7B coexistence budget)  
**Main Repository:** `C:\Users\AYUSH\Desktop\Korusuke` — **UNTOUCHED** (`## main...origin/main [ahead 1]` @ `0ae5f0959f4fd508382d57da2ce4b9aea4c41d97`)  
**Voice Lab:** `C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB`

---

## Executive Status Table

| Step | Task | Status | Evidence |
| :--- | :--- | :--- | :--- |
| Step 4a | Chatterbox full 12-utterance multilingual eval | **PASS** | `12/12` valid WAVs (`batch2_chatterbox_20261228_211615_f880c6`), 11 warm avg `4286.9 ms` (`RTF 0.940`) |
| Step 4b | Roman Hinglish ablation (`lang_id="en"` vs Devanagari `hi`) | **PASS** | `8/8` valid WAVs (`4` `roman_lang_en`, `4` `devanagari_hi`); original corpus text preserved separately |
| Step 5 Group A | Emotion-appropriate distinct utterances | **PASS** | Covered by the 12-utterance Step 4a run (7 distinct requested emotions) |
| Step 5 Group B | Identical utterances across 4 native `(exaggeration, cfg_weight)` presets | **PASS** | `8/8` valid WAVs (`neutral_hi` + `english` × `calm_low`, `baseline`, `expressive`, `intense`) with measured F0/RMS/duration |
| Step 6 | Repeated benchmark — Chatterbox CUDA (`3 × 4 = 12` warm) | **PASS** | `12/12` valid WAVs, median `4462.0 ms`, P95 `9039.4 ms`, median RTF `1.023` |
| Step 6 | Repeated benchmark — Kokoro CPU (`1 cold + 18 warm`) | **PASS** | `19/19` valid WAVs (`batch2_kokoro_20261228_212030_eeff0f`), median `978.2 ms`, P95 `1505.8 ms`, median RTF `0.209` |
| Step 6 | Coexistence analysis with `qwen2.5:7b-instruct-q4_K_M` | **PASS** | Isolated VRAM budget proves **concurrent GPU residency is NOT feasible** on 8 GB VRAM |
| Step 6 | Concurrent Ollama + Chatterbox stress test | **NOT RUN** | Intentionally omitted (exceeds 8 GB VRAM headroom and requires explicit approval) |
| Batch 2 | Human listening scores (1–5) | **NOT RUN** | Requires Ayush's ear evaluation |
| Batch 3 | Steps 7–10 (dashboard, blind A/B UI, scorecard UI, V2 QA) | **NOT RUN** | Explicitly NOT started |

---

## 1. Step 4a — Full 12-Utterance Chatterbox Multilingual Evaluation

Run: `batch2_chatterbox_20261228_211615_f880c6` (`cuda`, `builtin_conds.pt`, `seed=42`, `exaggeration=0.5`, `cfg_weight=0.5`).  
Cold load: **`10904.0 ms`** | Cold first `generate()` (`neutral_hi`): **`22819.1 ms`** | 11 warm utterances avg: **`4286.9 ms` (`RTF 0.940`)**.

| # | Utterance | Corpus Lang | `lang_id` | Gen (ms) | Dur (s) | RTF | RMS (dBFS) | F0 med / IQR (Hz) | Align Warn |
| :-: | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :--- |
| 01 | `neutral_hi` *(cold)* | `hi` | `hi` | `22819.1` | `3.96` | `5.762` | `-19.42` | `163.5 / 127.4` | `long_tail` |
| 02 | `happy_hinglish` | `hinglish` | `hi` | `3954.5` | `4.36` | `0.907` | `-17.58` | `159.1 / 36.4` | `long_tail` |
| 03 | `excited_hi` | `hi` | `hi` | `4221.2` | `4.56` | `0.926` | `-17.37` | `212.3 / 104.8` | `long_tail` |
| 04 | `caring_hinglish` | `hinglish` | `hi` | `4815.5` | `5.52` | `0.872` | `-18.43` | `136.7 / 69.2` | `long_tail` |
| 05 | `confused` | `hinglish` | `hi` | `4690.5` | `5.28` | `0.888` | `-18.18` | `124.9 / 48.9` | `long_tail` |
| 06 | `playful` | `hinglish` | `hi` | `4031.6` | `4.44` | `0.908` | `-17.16` | `227.3 / 100.1` | `long_tail` |
| 07 | `surprised_hi` | `hi` | `hi` | `2401.2` | `2.24` | `1.072` | `-17.10` | `201.9 / 38.0` | **`2× token_rep`** |
| 08 | `sleepy` | `hinglish` | `hi` | `4566.4` | `5.12` | `0.892` | `-19.64` | `142.6 / 58.5` | `long_tail` |
| 09 | `english` | `en` | `en` | `3506.5` | `3.76` | `0.933` | `-17.99` | `198.3 / 97.4` | **`2× token_rep`** |
| 10 | `tech_codemix` | `hinglish` | `hi` | `5714.5` | `6.20` | `0.922` | `-18.33` | `139.9 / 89.5` | `long_tail` |
| 11 | `numbers_hi` | `hi` | `hi` | `4526.4` | `4.36` | `1.038` | `-20.74` | `166.5 / 67.0` | `long_tail` *(silence=47.2%)* |
| 12 | `irritated` | `hinglish` | `hi` | `4727.1` | `4.84` | `0.977` | `-18.38` | `171.7 / 108.0` | `long_tail` |

*(WAV dir: `samples/runs/batch2_chatterbox_20261228_211615_f880c6/step4a_full12/`)*

---

## 2. Step 4b — Roman Hinglish Ablation (`hi` vs `en` vs Devanagari Transliteration)

Original corpus text is preserved separately in every JSON/CSV row. Technical English tokens (`RTX 5070`, `Python`, `CUDA`) were kept verbatim inside the Devanagari transliteration experiment.

| Utterance | `roman + lang="hi"` Dur / Gen | `roman + lang="en"` Dur / Gen | `Devanagari + lang="hi"` Dur / Gen | Devanagari Text Tested |
| :--- | :---: | :---: | :---: | :--- |
| `happy_hinglish` | `4.36 s` / `3954.5 ms` | `3.92 s` / `3960.9 ms` | `4.12 s` / `4003.8 ms` | अरे वाह आयुष भैया! आज का काम तो कमाल का हो गया! |
| `caring_hinglish` | `5.52 s` / `4815.5 ms` | *(not run)* | `4.80 s` / `4577.0 ms` | कोई बात नहीं भैया, हम इस प्रॉब्लम को धीरे धीरे सॉल्व कर लेंगे। |
| `playful` | `4.44 s` / `4031.6 ms` | `4.04 s` / `3923.9 ms` | `4.28 s` / `4211.7 ms` | हेहे! आज तो मैं तुमसे भी ज़्यादा स्मार्ट निकला! |
| `confused` | `5.28 s` / `4690.5 ms` | `4.64 s` / `4678.7 ms` | *(not run)* | — |
| `tech_codemix` | `6.20 s` / `5714.5 ms` | `5.60 s` / `5423.4 ms` | `5.28 s` / `5002.1 ms` | आयुष भैया, RTX 5070 पर Python और CUDA का सेटअप चेक कर लिया? |

**Observation:** Both `roman_lang_en` and `devanagari_hi` produced shorter, tighter durations than `roman + lang="hi"` across all tested pairs and triggered **zero** `token_repetition` or `alignment_repetition` warnings (`long_tail` EOS only). Human listening is required to judge whether Roman `en`, Roman `hi`, or Devanagari transliteration sounds most natural for Indian Hinglish accents.

---

## 3. Step 5 — Native Emotion & Expressive Control Experiments

### Group B — Identical Utterances Under Different Native `(exaggeration, cfg_weight)` Controls (`seed=42`)

| Utterance | Preset | `exag` / `cfg` | Dur (s) | Gen (ms) | RMS (dBFS) | Silence % | F0 med / IQR / std (Hz) | Align Warn |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: | :--- |
| `neutral_hi` | `calm_low` | `0.25 / 0.50` | `3.76` | `3826.6` | `-17.38` | `26.6%` | `199.3 / 64.6 / 60.3` | `long_tail` |
| `neutral_hi` | `baseline` | `0.50 / 0.50` | `3.96` | `3971.8` | `-19.42` | `27.8%` | `163.5 / 127.4 / 68.7` | `long_tail` |
| `neutral_hi` | `expressive` | `0.85 / 0.35` | `4.40` | `4564.8` | `-17.36` | `39.5%` | `196.1 / 121.1 / 66.3` | `long_tail` |
| `neutral_hi` | `intense` | `1.20 / 0.30` | `4.44` | `4420.3` | `-16.69` | `31.1%` | `187.2 / 115.7 / 71.2` | `long_tail` |
| `english` | `calm_low` | `0.25 / 0.50` | `4.84` | `4772.9` | `-18.98` | `41.3%` | `199.7 / 84.1 / 60.3` | `long_tail` |
| `english` | `baseline` | `0.50 / 0.50` | `3.76` | `3825.0` | `-17.99` | `25.0%` | `198.3 / 97.4 / 55.9` | **`2× token_rep`** |
| `english` | `expressive` | `0.85 / 0.35` | `4.64` | `4676.6` | `-18.68` | `36.6%` | `173.3 / 87.0 / 52.8` | `long_tail` |
| `english` | `intense` | `1.20 / 0.30` | `4.08` | `4185.4` | `-17.98` | `22.1%` | `170.2 / 99.8 / 74.8` | **`2× token_rep`** |

### Honest Emotion Controllability Assessment
- **Controllable (prosody intensity / pacing):** `exaggeration` (`0.25–1.20`) and `cfg_weight` (`0.30–0.50`) genuinely alter delivery — on `neutral_hi`, duration increased monotonically (`3.76s → 3.96s → 4.40s → 4.44s`), F0 std rose to `71.2 Hz`, and RMS peaked at `-16.69 dBFS` at `intense`; on `english`, `intense` pushed F0 std to `74.8 Hz`.
- **Partially controllable (non-monotonic / text-dependent):** Pitch median did **not** shift monotonically across presets (`neutral_hi` dipped at `baseline`; `english` dropped from `199.7 → 170.2 Hz`).
- **Unsupported (do not fake):** Discrete named emotions (`sad`, `angry`, `irritated`, `sleepy`, `confused`, `surprised`, `caring`, `playful`, `happy`, `excited`) have **no native emotion tag or conditioning label** in Chatterbox Multilingual. Adjusting `exaggeration` does not guarantee a specific named emotion.

---

## 4. Step 6 — Kokoro CPU vs Chatterbox CUDA Comparison (3 Warm Reps)

Source summary: `reports/batch2_comparison_summary.json`  
Representative subset: `neutral_hi`, `english`, `happy_hinglish`, `tech_codemix` × `3` warm repetitions (`seeds 42, 43, 44` for Chatterbox; deterministic for Kokoro).

### Overall Metrics
| Metric | Kokoro-82M (`cpu / onnxruntime`) | Chatterbox Multilingual (`cuda / RTX 5070`) | Ratio (CB / KK) |
| :--- | ---: | ---: | ---: |
| Total / Succeeded / Failed | `19 / 19 / 0` | `40 / 40 / 0` | Both 100% valid WAVs |
| Cold model load | **`809.1 ms`** | `10904.0 ms` | **13.5× slower** |
| Cold first generation (`neutral_hi`) | **`868.4 ms`** | `22819.1 ms` | **26.3× slower** |
| Warm gen **mean** (`n=18` KK / `n=12` CB) | **`1037.2 ms`** | `5053.6 ms` | **4.9× slower** |
| Warm gen **median** | **`978.2 ms`** | `4462.0 ms` | **4.6× slower** |
| Warm gen **P95** | **`1505.8 ms`** | `9039.4 ms` | **6.0× slower** |
| Warm gen **min / max** | `762.2 / 1505.8 ms` | `3884.8 / 9039.4 ms` | — |
| Warm RTF **mean / median / P95** | **`0.211 / 0.209 / 0.231`** | `1.012 / 1.023 / 1.051` | **4.9× slower** |
| Sampled peak process RSS | **`900.9 MB`** | `3181.6 MB` | **3.5× higher RAM** |
| PyTorch CUDA peak **alloc / reserved** | **`0 / 0 MB`** *(CPU)* | `3282.0 / 3606.0 MB` | — |
| System GPU VRAM peak (incl. Windows desktop) | **`1820 MiB`** | `5573 MiB` | **`+3.75 GB`** |
| Streaming / TTFA | `full_utterance` (`N/A`) | `full_utterance` (`N/A`) | Neither streams natively |
| Native expressive controls | None (preset + speed) | `exaggeration` + `cfg_weight` | CB only |
| Duration determinism | **Exact** across reps | **High seed variance** (`happy_hinglish`: `4.36 → 9.36s`!) | — |
| Upstream alignment / repetition warnings | None | **`40/40`** EOS forced (`7` `token_rep`, `1` `align_rep`) | — |

### Per-Utterance Step 6 Breakdown (Mean / Median / P95 ms & RTF)
- **Chatterbox CUDA (`builtin_conds.pt`):**
  - `neutral_hi` (`hi`): `4179.8 / 4163.7 / 4457.8 ms` | median RTF `1.042` | mean dur `4.07 s`
  - `english` (`en`): `4103.1 / 3958.3 / 4466.1 ms` | median RTF `1.042` | mean dur `3.95 s`
  - `happy_hinglish` (`hi`): `6341.1 / 5569.4 / 9039.4 ms` | median RTF `1.002` | mean dur **`6.43 s`** *(seed=44 runaway `9.36 s`, `alignment_repetition=True`!)*
  - `tech_codemix` (`hi`): `5590.5 / 5614.1 / 6007.6 ms` | median RTF `0.969` | mean dur `5.67 s`
- **Kokoro CPU (`hf_alpha` / `af_heart`):**
  - `neutral_hi` (`hf_alpha`): `862.5 / 865.6 / 887.7 ms` | median RTF `0.225` | exact dur `3.84 s`
  - `english` (`af_heart`): `884.7 / 868.6 / 945.1 ms` | median RTF `0.209` | exact dur `4.16 s`
  - `happy_hinglish` (`hf_alpha`): `1031.6 / 1040.5 / 1043.1 ms` | median RTF `0.210` | exact dur `4.95 s`
  - `happy_hinglish` (`af_heart`): `781.3 / 775.8 / 806.0 ms` | median RTF `0.210` | exact dur `3.69 s`
  - `tech_codemix` (`hf_alpha`): `1471.3 / 1457.4 / 1505.8 ms` | median RTF `0.200` | exact dur `7.30 s`
  - `tech_codemix` (`af_heart`): `1192.0 / 1166.8 / 1283.8 ms` | median RTF `0.202` | exact dur `5.78 s`

---

## 5. Deployment Feasibility with `qwen2.5:7b-instruct-q4_K_M` (RTX 5070 8 GB)

- **RTX 5070 Laptop GPU total VRAM:** `8151 MiB` (`~7.96 GiB`)
- **Measured Windows desktop baseline (idle, no Ollama/Chatterbox):** `~1.82 GB` (`1820 MiB`)
- **Measured Chatterbox CUDA peak reserved:** **`3.61 GB`** (`3606.0 MB`)
- **Estimated `qwen2.5:7b-instruct-q4_K_M` VRAM:** **`~4.7 GB`** (file size; KV cache adds more)
- **Sum (Concurrent):** `1.82 + 3.61 + 4.70` = **`~10.13 GB` > `7.96 GB` available** → **NOT feasible concurrently** without heavy paging/OOM.

### Practical Deployment Options (For Future Phase — Not Implemented Here)
1. **Recommended near-term:** Keep **Kokoro-82M CPU** (`0 VRAM`, `0.21 RTF`, `0` repetition hallucinations, `809 ms` cold load) as the real-time default companion voice alongside `qwen2.5:7b-instruct-q4_K_M` on GPU.
2. **Optional expressive mode (laptop):** Run **Chatterbox CUDA** inside a separate worker process using **sequential GPU offloading** (`keep_alive=0` unload of Ollama before heavy TTS, noting `10.9 s` cold load penalty) or accept CPU fallback only if tested.
3. **Long-term target (DGX Spark / multi-GPU server):** Co-host expressive neural TTS alongside the LLM on a higher-VRAM inference server while keeping Kokoro on laptop/Raspberry Pi as the fast offline fallback.

---

## 6. Key Findings & Reliability Risks

1. **All `40/40` Chatterbox runs emitted alignment warnings:** `32` `long_tail=True`, `7` `token_repetition=True` (`surprised_hi`, `english` ×4, `neutral_hi` `rep2`), and `1` `alignment_repetition=True` (`happy_hinglish` `rep3`, `seed=44` → **`9.36 s` runaway!**).
2. **Reproducibility confirmed:** `seed=42` gave exact bit-identical durations & acoustic metrics across `step4a_full12`, `step5_group_b baseline`, and `step6_repeats rep1`.
3. **Devanagari & `lang_id="en"` ablation look promising:** Zero repetition warnings in `step4b` and tighter durations than `roman + lang="hi"` — human listening will decide which sounds cleanest.
4. **Speed reality check:** Chatterbox averages **`~1.01×` real time** (`4.5 s` per sentence, `9.0 s` P95) vs Kokoro **`~0.21×` real time** (`<1 s` per sentence). Full-utterance Chatterbox adds noticeable turn-taking delay without chunking/streaming.

---

## 7. Quick Listening Commands for Ayush

```powershell
cd C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB

# Step 4b Hinglish ablation (same sentence: Roman hi vs Roman en vs Devanagari hi)
python scripts\voice_lab_cli.py play --wav samples\runs\batch2_chatterbox_20261228_211615_f880c6\step4a_full12\02_happy_hinglish.wav
python scripts\voice_lab_cli.py play --wav samples\runs\batch2_chatterbox_20261228_211615_f880c6\step4b_lang_en\happy_hinglish_en.wav
python scripts\voice_lab_cli.py play --wav samples\runs\batch2_chatterbox_20261228_211615_f880c6\step4b_devanagari\happy_hinglish_dev_hi.wav

# Step 5 Group B identical-utterance expressive control sweep (Hindi)
python scripts\voice_lab_cli.py play --wav samples\runs\batch2_chatterbox_20261228_211615_f880c6\step5_group_b\neutral_hi_calm_low_ex0.25_cfg0.5.wav
python scripts\voice_lab_cli.py play --wav samples\runs\batch2_chatterbox_20261228_211615_f880c6\step5_group_b\neutral_hi_intense_ex1.2_cfg0.3.wav

# Side-by-side Kokoro vs Chatterbox + runaway repetition sample (seed=44)
python scripts\voice_lab_cli.py play --wav samples\runs\batch2_kokoro_20261228_212030_eeff0f\step6_repeats\happy_hinglish_hf_alpha_rep1.wav
python scripts\voice_lab_cli.py play --wav samples\runs\batch2_chatterbox_20261228_211615_f880c6\step6_repeats\happy_hinglish_rep3.wav
```

---

## 8. Scope Confirmation

**Batch 3 (Steps 7–10 — Interactive Voice Lab Dashboard, Side-by-Side UI, Scorecard UI, V2 Readiness QA) has NOT been started.** Main repository `C:\Users\AYUSH\Desktop\Korusuke` remains completely untouched. Waiting for Ayush's listening feedback and explicit approval before starting Batch 3.
