# KORUSUKE — Expressive Voice Lab

Isolated local speech R&D sandbox for evaluating expressive TTS engines on the ASUS TUF A16 (RTX 5070 Laptop GPU, 8 GB VRAM, 16 GB RAM). Kept completely separate from `C:\Users\AYUSH\Desktop\Korusuke`.

## Environments

| Engine | Python Env | Device | Model Location (gitignored) |
| :--- | :--- | :--- | :--- |
| **Kokoro-82M (`kokoro-onnx`)** | System Python `3.14.6` | `cpu (onnxruntime)` | `../Korusuke/models/kokoro/` (read-only) |
| **Chatterbox Multilingual (`chatterbox-tts 0.1.7`)** | `.venv-chatterbox` (`Python 3.12.10` + `torch 2.9.0+cu128`) | `cuda` (`sm_120` Blackwell) | `models/chatterbox/5bb1f6ee58/` (`3.21 GB`) |

Pinned `.venv-chatterbox` snapshot: `requirements-chatterbox.lock.txt`.

## Launch the Local-Only Dashboard

Binds strictly to `127.0.0.1` (refuses `0.0.0.0`):

```powershell
cd C:\Users\AYUSH\Desktop\KORUSUKE-VOICE-LAB
python dashboard\server.py --port 8787
```

Open **http://127.0.0.1:8787** in your browser for:
- **Synthesize:** Live Kokoro CPU or Chatterbox CUDA generation with honest per-engine control enabling/disabling and RAM/VRAM/latency/RTF telemetry.
- **Compare & Blind A/B:** Same-text Kokoro vs Chatterbox comparison, Step 4b Hinglish ablation, Step 5 Group B expressive control sweep, on-demand `-18 dBFS` level-matched copies (raw WAVs untouched), and blind A/B preference voting (`reports/human_evaluations/ab_votes.jsonl`).
- **Human Scorecard:** Blank 1–5 evaluation form persisted locally to `reports/human_evaluations/scorecard.json`.

## CLI Commands

```powershell
# Kokoro CPU single sample (run-scoped folder)
python scripts\voice_lab_cli.py synth --engine kokoro --id neutral_hi --voice hf_alpha

# Chatterbox CUDA single sample (uses isolated .venv-chatterbox)
.\.venv-chatterbox\Scripts\python.exe scripts\voice_lab_cli.py synth --engine chatterbox --id neutral_hi --device cuda --exaggeration 0.5 --cfg-weight 0.5 --seed 42

# Play any WAV locally
python scripts\voice_lab_cli.py play --wav samples\runs\chatterbox_20261228_211040_42c829\chatterbox_neutral_hi.wav

# Rebuild exact Markdown summary from any CSV
python scripts\voice_lab_cli.py summarize --csv reports\benchmark_results.csv --out reports\HISTORICAL_BASELINE_SUMMARY.md --title "Historical Kokoro-82M Baseline"
```

## Tests

```powershell
# Unit + dashboard functional + security tests (both Python envs)
python -m pytest -m "not integration" -v
.\.venv-chatterbox\Scripts\python.exe -m pytest -m "not integration" -v

# Engine integration tests
python -m pytest -m integration -k "kokoro or dashboard" -v
.\.venv-chatterbox\Scripts\python.exe -m pytest -m integration -k chatterbox -v
```

## Reports

- `reports/BASELINE_VERIFICATION.md` — Step 0 main-repo gate
- `reports/MODEL_COMPATIBILITY.md` — Candidate audit
- `reports/HISTORICAL_BASELINE_SUMMARY.md` — Immutable 22-sample Kokoro CSV summary
- `reports/BATCH_1_REPORT.md` — Steps 1–3 (corrections, `.venv-chatterbox`, first 4 Chatterbox WAVs)
- `reports/BATCH_2_REPORT.md` — Steps 4–6 (full 12-utterance, Hinglish ablation, Group B sweep, 3-rep comparison)
- `reports/FINAL_V2_READINESS_REPORT.md` — Step 10 QA summary, recommendation & V2 proposal
- `reports/HUMAN_LISTENING_SCORECARD.md` — Blank human listening scorecard template
