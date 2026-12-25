# KORUSUKE Known Issues & Limitations

Updated: 2026-12-25 (Post Phase 3.3)

## Runtime & Hardware Verification Gates
1. **Live Ollama Server Offline During Headless Gate**: Automated verification (`78 passed`, `200/200` offline eval, `--smoke-test`) ran while Ollama (`127.0.0.1:11434`) was stopped, exercising offline `MockAIProvider` fallback and `httpx.MockTransport` native tool-calling tests rather than live multi-turn RTX 5070 `qwen2.5:7b-instruct-q4_K_M` generation.
2. **Physical Human Microphone & Speaker Gate**: Acoustic room noise calibration (`AdaptiveMicCalibrator`) and `VoiceInteractionFSM` / `KokoroTTS` are verified against synthetic/recorded audio frames and unit tests; physical human wake-word speaking & interactive TTS listening remain manual gates.
3. **Optional Dependencies**: `.pdf` RAG extraction uses `pypdf` or `pymupdf` if installed; single-frame camera/OCR uses `opencv-python` / `pytesseract` when explicitly enabled by the user.
4. **Digital Twin vs Physical Hardware**: `SimulatedRobotTwin` explicitly sets `is_simulated=True`; physical Pi GPIO/motors are intentionally omitted until actual robot chassis/servo specs are finalized.
5. **LAN Deployment Precondition**: `validate_api_bind_host()` blocks non-localhost binds unless both `PairingAuthGuard` and TLS are configured; production mTLS/reverse-proxy certificates are external deployment configuration.
6. **Large Existing Modules Preserved**: `voice/tts.py` (`1,452` lines), `voice/stt.py` (`1,308` lines), and `core/commands.py` (`915` lines) remain intact to avoid risky audio rewrites.
