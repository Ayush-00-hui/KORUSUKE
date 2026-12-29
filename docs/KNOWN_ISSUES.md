# KORUSUKE Known Issues & Limitations

Updated: 2026-12-29 (Post NextGen Batches 1–5)

## Runtime & Hardware Verification Gates
1. **Live Ollama Verified (2026-12-29)**: Non-mock Ollama evaluation completed across `qwen2.5:7b-instruct-q4_K_M` (`22/24` = **91.7%**), `korusuke-companion-v2_1:3b` (`16/24` = **66.7%**, best 3B), `korusuke-hinglish:3b` (`16/24` = **66.7%**, 2× more raw fallbacks), and `qwen2.5:3b-instruct-q4_K_M` (`12/24` = **50.0%**). See `docs/reports/LLM_BASELINE_COMPARISON.md`.
2. **Prompt-Injection Defense Boundary**: All evaluated local LLMs can emit spurious tool calls on raw prompt-injection text when `allow_tools=True`; application-layer `PermissionPolicy` and `allow_tools=False` on untrusted web/RAG content remain mandatory.
3. **Physical Human Microphone & Speaker Gate**: Acoustic room noise calibration (`AdaptiveMicCalibrator`), wake-word speaking, half-duplex echo acceptance, and human listening scorecard (Kokoro vs. Chatterbox) remain manual gates (`NOT RUN`).
4. **Long-Running Soak & Concurrent `3B` + `Chatterbox` VRAM**: 1-hour continuous soak and concurrent LLM+Chatterbox CUDA benchmark remain `NOT RUN`.
5. **Optional Dependencies**: `.pdf` RAG extraction uses `pypdf` or `pymupdf` if installed; single-frame camera/OCR uses `opencv-python` / `pytesseract` when explicitly enabled by the user.
6. **Digital Twin vs Physical Hardware**: `SimulatedRobotTwin` explicitly sets `is_simulated=True`; physical Pi GPIO/motors are intentionally omitted until actual robot chassis/servo specs are finalized.
7. **LAN Deployment Precondition**: `validate_api_bind_host()` blocks non-localhost binds unless both `PairingAuthGuard` and TLS are configured; production mTLS/reverse-proxy certificates are external deployment configuration.
