# KORUSUKE — Next Development Roadmap (Post R19.10)

**Date:** 2027-01-02 · **Note:** Planning only — **R20 has NOT started.**

1. **Owner-Present Acceptance Session:** Complete `W08..W12` (disposable browser/Notepad windows), `V01..V32` + `U01..U20` (`R19_7_OWNER_ACCEPTANCE_SCORECARD.md`), and `P01..P08` (`R18_5_HUMAN_BLIND_SCORECARD.md`).
2. **Primary Model Routing Decision:** Based on R19.9 evidence (`qwen2.5:7b-instruct-q4_K_M`: **`86/120 = 71.7%`** at `993.9 ms` sticky P95 and `6,580 MiB` VRAM vs `v3_1:3b`: `50/120 = 41.7%`), approve or decline switching default sticky primary to `7B` (keeping deterministic `< 2 ms` fast paths active).
3. **Optional Hard-Negative 3B Dataset (only if 3B VRAM footprint is still desired):** Address over-tooling bias (`negation`, `ambiguity`, `tool_abstention`) with >= 40% non-tool responses, multi-turn Hinglish/Devanagari balance, and digest-bound 8-step canary approval.
4. **Physical Hardware Integration (when chassis/sensors ready):** Replace `SimulatedRobotTwin` with authenticated Raspberry Pi 5 hardware transport while preserving `SafetyStopController` interlocks.
5. **Remote Git Consolidation (explicit owner approval required):** Review local commits (`11d3e1b .. HEAD`) before deciding to push or open a PR to `origin/main`.
