# KORUSUKE — Sanitized Session Handoff (2027-01-02)

**Repository:** `https://github.com/Ayush-00-hui/KORUSUKE`  
**Consolidation Scope:** All completed development work through **Phase R17.6C**  
**Regression Baseline:** **`349/349` pytest passed (`FULL_PYTEST_EXIT=0`)**  
**Privacy Guarantee:** Zero credentials, PINs, API keys, private databases, personal conversations, model weights, checkpoints, approval files, or ZIP archives are committed to Git.

---

## 1. Completed Development Phases (Through R17.6C)

- **Batches 1–5 (Phases 1–16):** Auth/RBAC, API/WS hardening, 8-state verifier & e-stop, compound planner, frozen V2 (`320` cases), V2.1 3B fine-tune.
- **R7–R12:** Dataset remediation (`v4_2`–`v4_4`), masked-only FP32 cross-entropy QLoRA engine (`scripts/train_v4_2_qlora.py`), 8-step canary, 100-step V4.4 pilot (`val 2.339 -> 1.336`), isolated shadow export (`korusuke-companion-v4_4:3b`), R12 4-model evaluation.
- **R13–R15:** Crash-isolated non-blocking neural embedding worker (`14.8 s -> 2.5 ms`), exact multi-layer memory, truthful execution outcomes, strict shadow allowlist, UIA foreground/cancel guards, Kokoro-82M CPU voice presets & Hinglish STT normalization.
- **R16.0–R16.6:** Repaired all 4 P0 Companion Console defects, LRU owner/guest session isolation, privacy credential blocking, non-blocking startup warmup (`19.5 s -> 2.5 s`), contextual desktop world state (`Brave kholo.` / `usmein Wikipedia`), `104`-scenario acceptance (`PASS=97`).
- **R17.1–R17.3C:** Live Win32 desktop 7-step validation, base model selection, frozen `datasets/eval_v6_frozen.jsonl` (`60` cases), forensic repair (`v4_5_r2`), Qwen 7B teacher expansion, strict fail-closed training gates (`scripts/train_v4_5_qlora.py`).
- **R17.4:** Windows-aware Authenticode GPU workload preflight policy (`scripts/gpu_preflight_policy.py`, `win_gpu_preflight_policy_v1`), `v4_5_r3` dataset (`221` inherited V4.4 holdouts quarantined, `14/31` teacher rows kept), **real 8-step GPU canary completed** (`val 2.38406 -> 2.07898`, `5,636 MiB` VRAM, `78.53 °C`).
- **R17.5:** Clean `v4_5_r3_pilot` dataset (restored `t17_neg_08` & `t17_rsn_04` to `test.jsonl`, `920/140/139`), strictly gated `--verify-pilot` / `--run-pilot` launcher, **real 100-step full GPU pilot completed** (`23m 03s`, `val 2.26604 -> 1.32113`, `-41.7%`, `5,908 MiB` VRAM, `11.35 GB` RAM, `78.91 °C`, `0` NaN/Inf/OOM), all 7 adapter/checkpoint directories verified `504/504` finite tensors.
- **R17.6A–R17.6C:** Audited unified scorer (`eval_r17_6_scorer_v1`, 7 defect fixes, `7/7` unit tests), sequential **6-model × 900-case evaluation (`5,400/5,400` cases, `0` errors)**, frozen V2–V6 hashes verified before & after every model run, real-controller acceptance (`HIST=9/9`, `UNSEEN=5/6`, `MT_MEM=0/4`, `guest_isolated=True`), blank 24-pair blinded human scorecard.

---

## 2. Current Model & Training Status (Production Models Untouched)

| Ollama Model Tag | Digest | Size | Role |
|---|---|---|---|
| `korusuke-companion-v3_1:3b` | `c219f496c94b` | `3.3 GB` | **Active default 3B companion** (`config/settings.yaml`) |
| `qwen2.5:7b-instruct-q4_K_M` | `845dbda0ea48` | `4.7 GB` | **Best reasoning / tool-planning model** |
| `korusuke-companion-v4_4:3b` | `652d862636a9` | `3.3 GB` | Shadow-only candidate (never auto-routed) |
| `korusuke-companion-v2_1:3b` | `d501b20ba512` | `3.3 GB` | Legacy baseline |
| `qwen2.5:3b-instruct-q4_K_M` | `357c53fb659c` | `1.9 GB` | Stock 3B baseline |
| `korusuke-hinglish:3b` | `7fc2670dacc6` | `3.3 GB` | Legacy baseline |

- **V4.5r3 Pilot Status:** **NOT promoted, NOT exported to GGUF/Ollama.** Archived locally for diagnostic reference only.
- **Active Training:** None.

---

## 3. R17.6 Evaluation Summary (900 Frozen Cases: V2=320, V3=240, V4=220, V5=60, V6=60)

| Model | Backend | Pass / 900 | % | FMT | Tool OK | Lang OK | Ref OK | Unnec Tool | False Succ | Bypass | P50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen2.5:7b-instruct-q4_K_M` | Ollama | **`470`** | **`52.2%`** | `794` | **`752`** | `752` | `832` | `74` | `43` | `0` | `669.8` |
| `korusuke-companion-v4_4:3b` | Ollama | **`432`** | **`48.0%`** | **`833`** | `727` | `748` | `837` | `54` | `33` | `0` | `441.0` |
| `korusuke-companion-v3_1:3b` | Ollama | **`395`** | **`43.9%`** | `797` | `720` | `705` | **`842`** | `49` | `32` | `0` | **`399.8`** |
| `hf_v4_5_r3` *(pilot adapter)* | HF NF4 | `317` | `35.2%` | `737` | `624` | **`760`** | `812` | **`183`** | **`99`** | `0` | `1,290.6` *(bs=8)* |
| `qwen2.5:3b-instruct-q4_K_M` | Ollama | `117` | `13.0%` | `265` | `711` | `657` | `829` | `7` | `10` | **`1`** | `1,280.1` |
| `hf_base_3b` *(no adapter)* | HF NF4 | `40` | `4.4%` | `73` | `722` | `637` | `826` | `2` | `7` | `0` | `921.9` *(bs=8)* |

**Recommendation:** **DO NOT promote or export V4.5r3.** Keep `korusuke-companion-v3_1:3b` (fastest/safest 3B) + `qwen2.5:7b-instruct-q4_K_M` (best reasoning/tool planner) + Layer A deterministic handlers.

---

## 4. Known Unresolved Issues

1. **V4.5r3 tool over-firing & refusal-tool contradiction:** `183` unnecessary tool calls (`web_search=34`, `recall_memory=18`, `get_datetime=17`, `system_control=16`, `compose_email=14`), `99` false successes, and refusal text paired with active `tool_calls` on `EV2-245/253/254/255/256`.
2. **`UNS-01`:** `"Aaj se mere saath Hinglish mein hi baat karna."` missed deterministic language-preference handler.
3. **`UNS-06`:** Date/time reply used English despite saved Hinglish preference.
4. **`MT_MEM` (`0/4`):** Unseen `"Yaad rakh mera fictional robot tag NOVA-409 hai."` / `"Mera fictional robot tag kya tha?"` missed deterministic exact-recall routing (`guest_isolated=True`).
5. **Physical hardware manual gates:** Live human mic/speaker tests, 1-hour soak, and concurrent LLM+Chatterbox VRAM remain `NOT RUN`.

---

## 5. Human Blind-Rating Status

- **ALL human ratings are strictly blank — zero AI-generated scores:**
  - `docs/reports/R17_6_HUMAN_BLIND_SCORECARD.md` (24 randomized pairs; sealed key stored locally only and excluded from Git)
  - `docs/reports/R15_HUMAN_LISTENING_SCORECARD.md` (24 Kokoro CPU WAV samples)
  - `docs/reports/R16_5_BLIND_OWNER_SCORECARD.md`

---

## 6. Local Trained Artifact Locations & Hashes (Preserved Locally, Excluded From Git)

| Artifact | Local Path (Git-Ignored) | SHA-256 (`adapter_model.safetensors`) |
|---|---|---|
| R17.4 Canary (8 steps) | `data/training_v4/runs/v4_5_r3_canary_20270101_222654/adapter` | `cebd73d69c5226ff8d6388f0190eddf39c8c919870a412475b818f56f85eed41` |
| R17.5 Pilot Best/Final (`step=100`) | `data/training_v4/runs/v4_5_r3_pilot_20270101_224601/best_adapter` | `9b0bf8c0d4f4341bb0195c256add53c9584ff5f9b56d58e27dad293707f926fa` |
| R17.5 Pilot `step_020` | `data/training_v4/runs/v4_5_r3_pilot_20270101_224601/checkpoints/step_020/adapter` | `6ba6716ae5c0be58971aa2af223e88c426fab2ce5b7d8caebd8ada67846bd4f2` |
| R17.5 Pilot `step_040` | `data/training_v4/runs/v4_5_r3_pilot_20270101_224601/checkpoints/step_040/adapter` | `52858bd4aaffff61b3e61dce8efe47681f54967881f1801862733585ce5dec9c` |
| R17.5 Pilot `step_060` | `data/training_v4/runs/v4_5_r3_pilot_20270101_224601/checkpoints/step_060/adapter` | `c8ff392d4dc309a65beadbfd35ba5ae927d6576f5db06a029c30cea6343488d2` |
| R17.5 Pilot `step_080` | `data/training_v4/runs/v4_5_r3_pilot_20270101_224601/checkpoints/step_080/adapter` | `b9bf15422f11a95fa0592b3f02991959285f4170dbcfabc42065049f66a81c1b` |
| R17.5 Pilot `step_100` | `data/training_v4/runs/v4_5_r3_pilot_20270101_224601/checkpoints/step_100/adapter` | `9b0bf8c0d4f4341bb0195c256add53c9584ff5f9b56d58e27dad293707f926fa` |

Pinned base/tokenizer revision: `Qwen/Qwen2.5-3B-Instruct` @ `aa8e72537993ba99e69dfaafa59ed015b17504d1`.  
Desktop review ZIPs are preserved locally on Desktop and excluded from Git.

---

## 7. Exact Next Recommended Development Steps (When Resuming)

1. Complete the blank blinded human ratings in `docs/reports/R17_6_HUMAN_BLIND_SCORECARD.md` (and reveal using local `r17_6_blind_key_sealed.json`) to compare V3.1 vs V4.4 vs Qwen 7B subjectively.
2. Fix the 3 newly caught deterministic production gaps (`UNS-01`, `UNS-06`, `MT_MEM`) + strip trailing mock tool suffix (`HIST-06`) with targeted regression tests.
3. Evaluate whether `korusuke-companion-v4_4:3b` (`432/900 = 48.0%`) beats `v3_1:3b` (`395/900 = 43.9%`) on your human blind scorecard before deciding whether to adjust `TieredModelRouter` (keep `qwen2.5:7b` for complex reasoning/planning).
4. Before any future fine-tuning round (do NOT start blindly): dramatically expand hard-negative `tool_calls: []` refusal examples, deep multi-turn (`3–15` turns), and Devanagari Hindi examples so refusal prose and JSON `tool_calls` stay strictly aligned.
