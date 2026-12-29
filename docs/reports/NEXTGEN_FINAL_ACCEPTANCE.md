# KORUSUKE — NextGen Master Upgrade Final Acceptance Report

**Date:** 2026-12-29  
**Branch:** `feat/korusuke-nextgen-reliability` (base `origin/main @ 639c447`, **not pushed or merged** pending review)  
**Hardware Tested:** ASUS TUF A16 | AMD Ryzen 9 8940HX | NVIDIA RTX 5070 Laptop GPU (`8151 MiB` VRAM, driver `621.40`) | `16.34 GB` RAM | Windows 11  
**Production Default LLM:** **`qwen2.5:7b-instruct-q4_K_M`** (`22/24` = **91.7%** live non-mock pass rate)

## 1. Completed Batches & Commits

| Batch | Phases | Commit | Key Delivered Outcomes |
| :--- | :--- | :--- | :--- |
| **Batch 1** | 1–3 | `6cb9981` | Salted PBKDF2-SHA256 owner auth, guest-to-owner fail-closed, SQLite v3→v4 memory namespace isolation, `/ws/ui` Host/Origin/size/rate caps, `/v2/*` HMAC auth, Voice Lab CSRF `403`, unified `can_run_tool()`, 8-state `OutcomeStatus`, pre-dependency DAG verification, honest Spotify unverified probe, unified E-stop |
| **Batch 2** | 4–6 | `92dabb5` | Compound `GoalPlanner` prefix fix (`25/45 → 45/45` valid plans, `'rock and roll'` preserved), missing-time reminder & missing-recipient email slot clarification (`0/25 → 10/25`), complete `delete_info()` cascade incl. `kg_edges`, RAG purge of deleted/out-of-scope files, frozen 320-case `datasets/eval_v2_frozen.jsonl` (SHA-256 verified), real non-mock Ollama benchmark |
| **Batch 3** | 7–10 | `ea38050`, `f372ef9`, `b577b3b`, `67048df` | V1 training pipeline audit (`189` leaked train/val prompts, `3,992` dup rows, `95×` canned replies), versioned V2/V2.1 pipeline (`3,272` unique rows, `0` overlap, `0` contamination, `32/32` live schema valid, +`123` cached Devanagari rows + 10 firm refusals), `allow_tools=not is_informational_question()` fix (**`+29.2%` on 7B, `+20.8%` on V2 pilot**), `_ALLOWED_INFO_FAST_RE` anchor fix, Gate 3 pilot (`v2_pilot_80`, `eval_loss=0.900`), Gate 4 extended (`v2_1_ext_260`, `eval_loss=0.760`), Gate 5 export & eval (`korusuke-companion-v2_1:3b`) |
| **Batch 4** | 11–13 | `c13bf8a` | Chatterbox quality gate rejecting truncated/non-finite/silent/excessive-silence/alignment-loop outputs (never writes defective WAV when all retries fail), typed `SpeechRequest` + bounded ephemeral `_turn_rate_delta` (`[-2, +2]`) wired from `AffectiveGuidance.tts_rate_delta` across Kokoro/OneCore/SAPI, safe half-duplex echo defaults verified |
| **Batch 5** | 14–16 | *working tree* | Shared single-producer WebGL WebSocket broadcast hub (`_shared_push_loop` prevents multi-tab 2× animation & drained replies), deterministic CI split verified (`.github/workflows/ci.yml`), updated `DEVELOPMENT_STATUS.md`, `KNOWN_ISSUES.md`, and this acceptance report |

## 2. Final 4-Model Live Ollama Evaluation (24 Frozen Stratified Cases)

| Model | Pass Rate | Raw Fallback | Hindi Dev | Tool Acc | Arg Acc | Median Lat | Median TPS | Peak Sys VRAM | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :--- |
| **`qwen2.5:7b-instruct-q4_K_M`** | **`22/24` (91.7%)** | **`2`** | **`3/3`** | 100.0% | **100.0%** | 842.5 ms | 73.0 | 6514 MiB | **KEEP as default** |
| **`korusuke-companion-v2_1:3b`** | **`16/24` (66.7%)** | **`4`** | **`3/3`** | 100.0% | **100.0%** | 584.0 ms | 91.4 | **5332 MiB** | **Best 3B candidate** |
| `korusuke-hinglish:3b` (v1) | `16/24` (66.7%) | `8` | `2/3` | 100.0% | 100.0% | 513.7 ms | 91.5 | 5332 MiB | Preserved (superseded by V2.1) |
| `qwen2.5:3b-instruct-q4_K_M` (stock) | `12/24` (50.0%) | `5` | `2/3` | 100.0% | 75.0% | **290.3 ms** | **140.1** | **4841 MiB** | Base reference |

Full raw artifacts: `docs/reports/eval_baselines_raw.json`, `docs/reports/eval_stock3b_baseline.json`, `docs/reports/eval_v2pilot_baseline.json`, `docs/reports/eval_after_routing_fix.json`, `docs/reports/eval_gate5_v2_1.json`.

## 3. Acceptance Gate Matrix

| Check | Status | Evidence |
| :--- | :---: | :--- |
| Security, Auth & Memory Isolation (Batch 1) | **PASS** | `tests/test_nextgen_batch1_security_reliability.py` (7/7) |
| Planner, RAG/KG Purge & Frozen Dataset Hash (Batch 2) | **PASS** | `tests/test_nextgen_batch2_brain_rag_eval.py` (6/6), SHA-256 verified |
| V2/V2.1 Dataset Zero Leakage & Export Protections (Batch 3) | **PASS** | `tests/test_nextgen_batch3_v2_pipeline.py` (5/5) |
| Voice Lab Quality Gate & `tts_rate_delta` Wiring (Batch 4) | **PASS** | `tests/test_nextgen_batch4_voice_integration.py` (4/4) + Voice Lab `11/11` |
| WebGL Multi-Client Broadcast Sync (Batch 5) | **PASS** | `tests/test_nextgen_batch5_ui_sync.py` (1/1) |
| Full Deterministic CI Workflow Split | **PASS** | `.github/workflows/ci.yml` (Ubuntu/Windows × 3.12/3.13; no GPU/downloads) |
| Real Non-Mock Local Ollama Inference | **PASS** | `qwen2.5:7b-instruct-q4_K_M` `22/24` (`91.7%`) |
| Physical Human Microphone / Wake-Word / Speaker Tests | **NOT RUN** | Requires Ayush speaking live into laptop mic & listening tests |
| Human Listening Scorecard (Kokoro vs Chatterbox) | **NOT RUN** | Blank pending Ayush's ear-check ratings |
| Concurrent `3B` LLM + `Chatterbox` CUDA VRAM Benchmark | **NOT RUN** | Deferred until voice engine promotion approved |
| 1-Hour Continuous Stability Soak | **NOT RUN** | Out of scope for single-session interactive run |
| Physical Raspberry Pi 5 Hardware Control | **NOT RUN** | Digital twin only (`is_simulated=True`) |

## 4. Exact Reproduction Commands

```powershell
# Full deterministic regression suite (main + Voice Lab)
python -m pytest -v
Push-Location voice_lab; python -m pytest -m "not integration" -v; Pop-Location

# Offline smoke test
python run.py --smoke-test

# Re-verify frozen eval dataset & live Ollama models (requires Ollama installed)
python scripts/eval_llm_baselines.py
```

## 5. Remaining Limitations & Promotion Guardrails

1. Prompt-injection defense **must** remain enforced at the application `PermissionPolicy` + `allow_tools=False` boundary (all 3 evaluated models emitted a spurious tool call on raw injection `EV2-287` when `allow_tools=True`).
2. `korusuke-companion-v2:3b` (pilot tag) can optionally be removed via `ollama rm korusuke-companion-v2:3b` to reclaim `3.3 GB` now that `v2_1:3b` supersedes it.
3. Merge into `main` only after Ayush reviews the diff and completes desired manual mic/speaker listening checks.
