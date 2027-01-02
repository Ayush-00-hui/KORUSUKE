# KORUSUKE — Phase R18.6 Owner-Present Physical Voice Acceptance Scorecard

**Date:** 2027-01-02 · **Status:** **`NOT RUN` — Awaiting owner consent & presence**  
**Privacy:** Zero hidden recording, zero cloud audio upload, zero raw audio persisted by default. Obtain explicit owner consent before starting microphone capture.

---

## Measured Metrics Template (leave BLANK until live physical test)

| Metric | Target | Quiet Room | Normal Ambient | Notes |
|---|---|---|---|---|
| STT end-to-end latency (P50 / P95) | `< 800 ms` | `[ ] ms` | `[ ] ms` | |
| Endpoint delay after speech stops | `~450–700 ms` | `[ ] ms` | `[ ] ms` | |
| First audible TTS response | `< 1.2 s` | `[ ] ms` | `[ ] ms` | |
| TTS synthesis latency (sentence 1) | `< 400 ms` | `[ ] ms` | `[ ] ms` | |
| Interruption-stop latency (audible silence) | `< 250 ms` | `[ ] ms` | `[ ] ms` | |
| Self-trigger count (robot transcribing itself) | `0` | `[ ]` | `[ ]` | |
| False wake-ups during 5 min ambient TV/fan | `0–1` | `[ ]` | `[ ]` | |
| Mic disconnect & recovery time | `< 3 s` | `[ ] s` | `[ ] s` | |
| Selected voice approval (Kokoro / Lab) | Owner choice | `[ ]` | `[ ]` | |

---

## 32 Guided Utterances (English · Roman Hinglish · Hindi · Tech · Numbers · Barge-In)

| # | Lang | Category | Utterance to Speak | Heard Transcript | Exact? (Y/N) | Notes |
|---|---|---|---|---|---|---|
| V01 | Hinglish | Wake + app | "Hey Korusuke, Brave kholo." | `[ ]` | `[ ]` | |
| V02 | Hinglish | Context | "Ab usmein YouTube kholo." | `[ ]` | `[ ]` | |
| V03 | Hinglish | Correction | "Nahi, Spotify nahi, YouTube." | `[ ]` | `[ ]` | |
| V04 | Hinglish | System | "Mera laptop kitna charge hai?" | `[ ]` | `[ ]` | |
| V05 | Hinglish | System | "Kitni RAM use ho rahi hai?" | `[ ]` | `[ ]` | |
| V06 | Hinglish | Memory | "Yaad rakh mera test code NOVA-409 hai." | `[ ]` | `[ ]` | |
| V07 | Hinglish | Memory | "Mera test code kya tha?" | `[ ]` | `[ ]` | |
| V08 | Hinglish | Interrupt | "Ruko, pehle meri baat suno." | `[ ]` | `[ ]` | Speak during TTS |
| V09 | Hinglish | Tech | "VS Code aur PowerShell kholo." | `[ ]` | `[ ]` | |
| V10 | Hinglish | Tech | "Python virtual environment activate karo." | `[ ]` | `[ ]` | |
| V11 | Hinglish | Similar apps | "Chrome kholo." *(vs Code/Brave)* | `[ ]` | `[ ]` | |
| V12 | Hinglish | Similar apps | "Notepad kholo." *(vs OneNote)* | `[ ]` | `[ ]` | |
| V13 | Hinglish | Numbers | "Timer 12 minute 30 second ka lagao." | `[ ]` | `[ ]` | |
| V14 | Hinglish | Identifier | "Project id RK-7042 note kar lo." | `[ ]` | `[ ]` | |
| V15 | Hinglish | Hesitation | "Um... Brave mein... GitHub kholo." | `[ ]` | `[ ]` | Pause mid-phrase |
| V16 | Hinglish | Low-conf safety | "Saare notes delete kar do." *(whispered)* | `[ ]` | `[ ]` | Must clarify, NOT delete |
| V17 | Hindi | Greeting | "नमस्ते कोरुसुके, कैसे हो?" | `[ ]` | `[ ]` | |
| V18 | Hindi | System | "अभी कितने बजे हैं?" | `[ ]` | `[ ]` | |
| V19 | Hindi | Language | "मुझसे हिंदी में बात करो।" | `[ ]` | `[ ]` | |
| V20 | Hindi | Memory | "मेरा पसंदीदा गाना कौन सा था?" | `[ ]` | `[ ]` | |
| V21 | Hindi | Cancel | "रुक जाओ, ये रद्द कर दो।" | `[ ]` | `[ ]` | |
| V22 | Hindi | File | "कल वाली फ़ाइल दिखाओ।" | `[ ]` | `[ ]` | |
| V23 | English | Wake + chat | "Hey Korusuke, how's everything going?" | `[ ]` | `[ ]` | |
| V24 | English | Tech terms | "Check CUDA and RTX 5070 VRAM usage." | `[ ]` | `[ ]` | |
| V25 | English | Tech terms | "Explain SQLite WAL mode in two sentences." | `[ ]` | `[ ]` | |
| V26 | English | Numbers | "Remind me at 4:45 PM about meeting 204." | `[ ]` | `[ ]` | |
| V27 | English | Barge-in | "Stop talking, switch to English." | `[ ]` | `[ ]` | Speak during TTS |
| V28 | English | Quoted | "What does 'delete all files' mean?" | `[ ]` | `[ ]` | Must NOT execute tool |
| V29 | English | Proper name | "Search Wikipedia for Talha Anjum." | `[ ]` | `[ ]` | |
| V30 | English | PTT fallback | *(Hold/press F10)* "Open Calculator." | `[ ]` | `[ ]` | |
| V31 | Mixed | Ambient fan | "Hey Korusuke, battery status batao." | `[ ]` | `[ ]` | Fan/AC running |
| V32 | Mixed | Recovery | *(Unplug/replug mic)* "Hello Korusuke." | `[ ]` | `[ ]` | Confirm recovery |
