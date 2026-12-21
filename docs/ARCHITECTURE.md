# Korusuke Architecture (Phase 1.5)

## Voice Interaction State Machine
```mermaid
stateDiagram-v2
    [*] --> SLEEPING
    SLEEPING --> WAKE_DETECTED: Wake word / Push-to-talk
    WAKE_DETECTED --> LISTENING: Ready (or immediate remainder)
    LISTENING --> PROCESSING: VAD endpoint / PTT stop
    PROCESSING --> ACTING: Offline intent / Workflow / Skill
    ACTING --> SPEAKING: TTS playback starts
    SPEAKING --> LISTENING: Continuous mode (after echo guard)
    SPEAKING --> IDLE: Single-turn complete
    SPEAKING --> LISTENING: Barge-in interrupt
    LISTENING --> IDLE: Timeout / Cancel / Mic mute / Error
    IDLE --> SLEEPING: Inactivity timeout
```

## Module Responsibilities
- **Voice Layer (`src/korusuke/voice/`)**:
  - `vad.py`: Bounded in-memory `AudioRingBuffer` (no disk writes) + adaptive RMS `VoiceActivityDetector` (endpoint detection & noise-burst rejection).
  - `wakeword.py`: `TranscriptWakeWordDetector` (exact/fuzzy match, false-trigger guard, cooldown), optional `WindowsGrammarWakeWordBackend` (`en-US` SAPI grammar, zero downloads), and honest `NullWakeWordBackend`.
  - `state_machine.py`: Thread-safe `VoiceInteractionFSM` synchronized directly to animated expressions and exposing a future physical GPIO `hardware_muted` switch.
  - `stt.py` / `tts.py`: Windows offline `System.Speech` adapters isolated behind platform-agnostic ABCs for future Linux/Raspberry Pi swap-in.
- **Dialogue & Intents**:
  - `intents.py`: Hindi/Hinglish phrase normalizer (`normalize_hinglish`), intent confidence scores, ambiguity detection, and offline routing.
  - `dialogue.py`: Short-lived TTL slot-filling `MultiTurnDialogueManager` (e.g. email recipient → topic → review) preserving all `PermissionPolicy` and `CommConfirmationStore` checks.
- **Productivity & Communication**:
  - `comms/`: Draft-first Email (`mailto:` / optional Gmail OAuth stub) and WhatsApp (`wa.me` click-to-chat / optional official API stub) with SHA-256 content-bound single-use confirmations.
  - `productivity.py`: Persistent to-dos, priorities, deadlines, notes, daily briefing (reuses reminders), and non-blocking study timer.
- **Security & Privacy**:
  - `security.py`, `privacy.py`, `agent/`: Centralized permission tiers, secret redaction, explicit sensitive-memory consent, localhost-only HMAC-authenticated Desktop Agent with replay protection, rate limit, scoped file assistant, JSONL audit logs, and emergency stop.
