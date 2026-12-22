# Korusuke Phase 2.0 — Installation, Benchmarks & Limitations

## 1. Installation Guide (Windows / ASUS TUF A16)

1. **Install Python dependencies**:
   ```powershell
   pip install -e .
   pip install -r requirements.txt -r requirements-voice.txt
   ```
2. **Install Ollama & pull the recommended quantized model**:
   ```powershell
   winget install --id Ollama.Ollama -e
   ollama pull qwen2.5:7b-instruct-q4_K_M   # ~4.7 GB disk, fits 8 GB RTX 5070 VRAM
   ```
   *(For 4 GB VRAM systems like GTX 1650, copy `config/profiles/asus_tuf_f15_gtx1650.yaml` or pull `qwen2.5:3b-instruct-q4_K_M` (~1.9 GB).)*
3. **Optional local neural TTS models (never auto-downloaded)**:
   - **Piper**: place a local `.onnx` + `.onnx.json` model and set `voice.piper_model_path` in `config/settings.yaml`.
   - **Kokoro**: place `kokoro-v1.0.onnx` and `voices-v1.0.bin` locally and set `voice.kokoro_model_path` and `voice.kokoro_voices_path`.
4. **Optional external Desktop Agent**:
   ```powershell
   python run_agent.py
   ```

---

## 2. Hardware Profiles (`config/profiles/`)
- `asus_tuf_a16_rtx5070.yaml` — Primary dev machine (RTX 5070 8 GB VRAM + Ryzen 9 8940HX; `qwen2.5:7b-instruct-q4_K_M` on GPU, `faster-whisper small` on CPU `int8` to avoid VRAM contention).
- `asus_tuf_f15_gtx1650.yaml` — Compact 4 GB VRAM profile (`qwen2.5:3b-instruct-q4_K_M`, `faster-whisper tiny` CPU `int8`, `ECO` mode).
- `raspberry_pi_5.yaml` — Fullscreen robot-face thin client targeting a LAN/remote inference server.
- `dgx_spark_client.yaml` — High-context `PERFORMANCE` profile targeting an OpenAI-compatible DGX Spark endpoint.

---

## 3. Measured Benchmarks (ASUS TUF A16 — RTX 5070 Laptop GPU, Dec 22, 2026)

| Metric | Measured Result |
|---|---|
| Hardware detected | AMD Ryzen 9 8940HX (16C/32T), 15.22 GB RAM, RTX 5070 Laptop (8151 MiB VRAM, Driver 621.40, PyTorch CUDA=True) |
| Controller init time | `594.03 ms` |
| Deterministic / mock turn avg | `6.97 ms` (100 turns) |
| SQLite summary query avg | `0.046 ms` (100 queries) |
| UI frame render (`960x660`, 14 expressions) | `1.87 ms` (`533.9` max theoretical FPS) |
| Process RSS (idle GUI/controller) | `73.4 MB` (`+0.0 MB` delta over 20 continuous turns + 25 frames) |
| `qwen2.5:7b-instruct-q4_K_M` (Ollama VRAM) | `4.75 GB` in VRAM (`~6.54 GB` total GPU used), warm TTFT `57–486 ms`, throughput `55.4–75.7 tok/s` |
| `faster-whisper` (`small`, CPU `int8`) | Verified on synthesized WAV (`16 kHz`): `conf=0.655–0.808` (`~5.5–6.0s` cold/warm single-utterance decode) |
| `DuckDuckGo` live web search (`ddgs`) | `2,493 ms` for 3 hits |

---

## 4. Known Honest Limitations
- **Physical Microphone Live-Voice Testing**: Automated tests verified Windows mic capture (`WinmmAudioCapture` / `SoundDeviceAudioCapture`), DC-offset + silence-noise-gate fix, and `faster-whisper` decoding on synthesized WAV audio. Live physical-voice testing with a human speaker (English, Hindi, Hinglish, and wake phrase `"Hey Korusuke"`) requires interactive user speech participation.
- **Half-Duplex Echo Suppression**: Laptop built-in speakers and array mic lack hardware Acoustic Echo Cancellation (AEC). Korusuke uses an honest half-duplex echo guard (drops mic audio while speaking + `0.55s` cooldown) rather than pretending simultaneous full-duplex barge-in works without echo.
- **TTS Hindi / Hinglish Pronunciation**: Only `en-US` Windows OneCore voices (`Microsoft David`, `Microsoft Zira`, `Microsoft Mark`) are installed on this machine (`en-IN` and `hi-IN` voices are absent), and Kokoro/Piper `.onnx` voice files are not bundled in Git. Latin-script Hinglish is spoken with an American English accent; Devanagari script is not pronounced by `en-US` OneCore voices.
- **System RAM Headroom**: With 15.22 GB total system RAM and heavy desktop applications open, free system RAM can drop to ~2–3.5 GB; keep `faster-whisper` on `small`/`tiny` (`int8`) and avoid running multiple neural models simultaneously.
- **System Volume Exact Percentage**: Exact system volume % uses `pycaw`; media-key step/mute fallback remains active when COM audio endpoint access is unavailable.

---

## 5. Recommended Next Phase (Phase 3.0)
1. Download a compact local Piper/Kokoro voice bundle (`en-IN` / `hi-IN` + natural `en-US`) for true offline neural voice synthesis.
2. Implement authenticated mTLS pairing for LAN Raspberry Pi 5 -> Workstation/DGX Spark deployment (`agent.lan_enabled: true`).
3. Add a custom-trained lightweight `openWakeWord` `"Hey Korusuke"` `.onnx` wake model for sub-100 ms acoustic wake detection.
