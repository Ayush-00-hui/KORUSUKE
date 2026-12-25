# KORUSUKE Known Issues & Limitations

Updated: 2026-12-25 (Post Phase 3.0)

## Architectural & Code Size
1. **Other Large Modules Beyond Phase 3.0 Scope**: While `src/korusuke/controller.py` was reduced from `1,877` to `597` lines, other modules remain large and are left untouched in Phase 3.0 per incremental scope: `src/korusuke/voice/tts.py` (`1,452` lines), `src/korusuke/voice/stt.py` (`1,308` lines), `src/korusuke/core/commands.py` (`915` lines), `src/korusuke/memory.py` (`838` lines), `src/korusuke/agent/server.py` (`648` lines), `src/korusuke/ui/settings_panel.py` (`648` lines), and `src/korusuke/tools.py` (`640` lines).
2. **`MAX_PENDING_REQUESTS` Constant**: `ContextManager.MAX_PENDING_REQUESTS` is `16` (expanded from the earlier `8` in `RobotController`), bounded to prevent unbounded queue growth.

## Runtime & Environment
3. **Ollama Daemon Dependency**: Local LLM inference (`ollama`) requires the Ollama server (`127.0.0.1:11434`) to be running; when offline or stopped, `ConversationEngine` logs a connection error and automatically falls back to `MockAIProvider`.
4. **Physical Microphone & Wake-Word Live Verification**: Automated tests use mock capture and synthesized audio (`scripts/qa/qa_step4_voice_and_ui.py`); physical room acoustics, ambient fan noise, and Indian-accent/Hinglish wake-word sensitivity still require interactive human microphone checks.
5. **Half-Duplex Echo Protection**: Full-duplex Acoustic Echo Cancellation (AEC) is not implemented; `PerceptionManager` honestly uses a half-duplex echo guard cooldown while speaking.
6. **LAN Distribution**: `DesktopAgentServer` and `services.py` bind strictly to localhost (`127.0.0.1`). Multi-device LAN deployment (e.g. Raspberry Pi 5 -> workstation) remains blocked until mutual authentication, pairing, and TLS are implemented in a later phase.
7. **NVIDIA-SMI Header on Driver 621.40**: On Windows WDDM driver `621.40`, `nvidia-smi` reports `CUDA Version: N/A` in its header; `detect_gpu()` now falls back cleanly to `torch.version.cuda` (`12.8`) when PyTorch is installed.
