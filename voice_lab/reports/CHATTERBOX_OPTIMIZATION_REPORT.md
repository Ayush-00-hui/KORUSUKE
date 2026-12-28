# KORUSUKE Voice Lab — Chatterbox Optimization Report (VRAM, Warm Worker, Normalizer & Retry)

**Date:** 2026-12-28  
**Main Repository:** `C:\Users\AYUSH\Desktop\Korusuke` — **UNTOUCHED** (`main` @ `0ae5f09`)  
**Voice Lab:** `C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB`

## 1. Exact Measured `fp32` vs `t3_bf16` Comparison (RTX 5070 Laptop GPU, 8151 MiB)

| Metric | `fp32` (upstream default) | `t3_bf16` (T3 backbone in bf16, S3Gen/VE fp32) | Delta |
| :--- | ---: | ---: | ---: |
| Cold load | `10042.7 ms` | `9949.7 ms` | `-93 ms` |
| Static CUDA allocated (loaded) | `3124.5 MB` | **`2101.6 MB`** | **`-1022.9 MB` (-32.7%)** |
| Peak PyTorch CUDA allocated | `3229.7 MB` | **`2352.2 MB`** | **`-877.5 MB` (-27.2%)** |
| Peak PyTorch CUDA reserved | `3498.0 MB` | **`2426.0 MB`** | **`-1072.0 MB` (-30.6%)** |
| System GPU VRAM peak | `5837 MiB` | **`4657 MiB`** | **`-1180 MiB`** |
| Warm `english` gen / RTF | **`3265.9 ms` (`0.869`)** | `4290.3 ms` (`1.041`) | `+1.02 s` *(autocast overhead on tiny batch)* |
| Warm `happy_hinglish_norm` gen / RTF | **`3206.3 ms` (`0.835`)** | `4781.9 ms` (`0.980`) | `+1.58 s` |
| `english` alignment warnings | `2× token_rep` | **`[]` (none)** | — |
| `happy_hinglish_retry` (`seed=44` runaway test) | **Retried 1×** → rescued `9.36 s` loop to **`4.92 s`** | `4.44 s` (`0` retries needed) | Retry guard verified live |

## 2. Answer to Your 8 GB VRAM Question (Which LLM + Chatterbox Setup Is Best?)

Using our **measured** RTX 5070 numbers (`8151 MiB` total VRAM):

| Configuration | Est. Total VRAM | Fits in 8 GB? | Verdict |
| :--- | :---: | :---: | :--- |
| `qwen2.5:7b` (`~4.7 GB`) + Chatterbox `fp32` (`~3.5 GB`) + Windows (`~1.8 GB`) | **`~10.0 GB`** | **NO** | OOM / severe spilling |
| `qwen2.5:7b` (`~4.7 GB`) + Chatterbox `t3_bf16` (`~2.43 GB`) + Windows (`~1.8 GB`) | **`~8.93 GB`** | **NO** | Still ~1 GB over 8 GB VRAM |
| **3B LLM (`~2.1–2.3 GB`) + Chatterbox `t3_bf16` (`~2.43 GB`) + Windows (`~1.8 GB`)** | **`~6.3–6.5 GB`** | **YES (`~1.5 GB` free)** | **Best single-laptop resident setup** (if 3B reasoning quality meets your bar — remember `korusuke-hinglish:3b` had repetitive phrasing, so use a stock `qwen2.5:3b-instruct` or `llama3.2:3b` instead!) |
| **`qwen2.5:7b` + Chatterbox `t3_bf16` (sequential GPU swap)** | Peak `~6.5 GB` | **YES** | Best quality **per component**, but adds `~10–15 s` cold load whenever swapping between LLM and TTS |
| **Future DGX Spark / ≥16 GB GPU** | — | **YES** | Keep **7B+ LLM + Chatterbox `fp32` (`~3.2 s`/sentence)** both hot simultaneously |

## 3. Upgrades Implemented in Voice Lab

- **Persistent warm Chatterbox worker:** [engines/chatterbox_worker.py](file:///C:/Users/AYUSH/Desktop/KORUSUKE-VOICE-LAB/engines/chatterbox_worker.py) — keeps model hot in VRAM over stdio JSON-lines so repeat dashboard clicks skip the `~10 s` reload + CUDA warmup (plus **Unload GPU VRAM** button in the dashboard).
- **Precision modes + `unload()`:** [engines/chatterbox_engine.py](file:///C:/Users/AYUSH/Desktop/KORUSUKE-VOICE-LAB/engines/chatterbox_engine.py) (`t3_bf16`, `fp32`, `t3_fp16`).
- **Deterministic Roman Hinglish → Devanagari normalizer:** [engines/hinglish_normalizer.py](file:///C:/Users/AYUSH/Desktop/KORUSUKE-VOICE-LAB/engines/hinglish_normalizer.py) — pure English & pure Devanagari pass through untouched; technical tokens (`RTX 5070`, `Python`, `CUDA`, etc.) preserved verbatim.
- **Alignment-repetition & runaway-duration retry guard:** Automatically retries once with `seed + 17` and logs `retry_history` honestly (verified live rescuing `seed=44` in `fp32`).
- **Tests:** **`11 passed, 3 deselected`** in **both** Python `3.14.6` (`2.05s`) and `.venv-chatterbox` (`1.94s`).

## 4. Listen Side-by-Side (`fp32` vs `t3_bf16` + Hinglish Normalizer)

```powershell
cd C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB
python scripts\voice_lab_cli.py play --wav samples\runs\prec_bench_fp32\fp32_happy_hinglish_norm.wav
python scripts\voice_lab_cli.py play --wav samples\runs\prec_bench_t3_bf16\t3_bf16_happy_hinglish_norm.wav
python scripts\voice_lab_cli.py play --wav samples\runs\prec_bench_t3_bf16\t3_bf16_english.wav
```
