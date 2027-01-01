# Phase R11 — V4.4 Full Pilot Training Proposal (100 Steps)

**Status:** `AWAITING_OWNER_APPROVAL` (NO training launched, NO R12 evaluation, NO promotion/commit/push)
**Proposal JSON:** `docs/reports/v4_4_pilot_proposal.json`
**Separate Approval File (not created):** `data/training_v4/pilot_approval.json`
**Immutable Proposal Digest:** `99925557d77474ab5bff433de85c83ec6034d22e772413de3ea53569193311ce`

## 1. Completed Canary Reference (`v4_2_canary_20270101_154119`)
- **Canary proposal digest:** `330701f80ee34159e6b3abce907c79d55a600b10933ab806844650fd0a67c29d`
- **Result:** `COMPLETED` (`8/8` optimizer steps, exit `0`, zero OOM/NaN)
- **Validation loss drop:** `2.48496` (step 2) → `2.26307` (step 4) → `2.16239` (step 6) → `2.13787` (step 8) (**`-0.34709`**)
- **Peak system VRAM:** `5,780 MiB` / `8,151 MiB` (PyTorch phase peaks: `fwd+loss 3,762`, `bwd 2,844`, `opt 2,832`, `val 2,718 MiB`)
- **Peak RAM:** `10.22 GB` / `15.22 GB` (`+5.00 GB` free)
- **Peak GPU temp:** `79.09 °C` (`25` cooldown pauses, `51.22s` total)
- **Elapsed:** `221.69s` (`170.47s` compute + `51.22s` thermal pacing; `27.71 s/step` worst-case on longest `~763`-token sequences + eval every 2 steps)

## 2. Exact Pilot Configuration & Explicit Changes vs Canary
- **Model & initialization:** Pinned `Qwen/Qwen2.5-3B-Instruct` @ `aa8e72537993ba99e69dfaafa59ed015b17504d1`, **fresh LoRA adapters** (`init_from_base_fresh_adapter: true`, `canary_adapter_reused: false`).
- **Dataset:** `data/training_v4/v4_4` (`1,092/1,092` train rows untruncated at `max_length=768`, `138` val rows, `134` test rows).
- **Precision & optimizer:** NF4 double quantization, BF16 autocast forward, mathematically exact masked-supervised-token-only FP32 cross-entropy, `bitsandbytes.optim.PagedAdamW8bit` (trainable adapter params only), `gradient_checkpointing=true`, `use_cache=false`, `expandable_segments=false`.
- **LoRA & optimization:** `r=16`, `alpha=32`, `dropout=0.05`, `lr=4e-5`, `batch_size=1`, `grad_accum=16`, `grad_clip_max_norm=1.0`, `seed=20270801`.

### Changes Explicitly Disclosed vs Canary
| Setting | Canary (`R10`) | Pilot (`R11`) | Reason |
| :--- | :--- | :--- | :--- |
| `authorized_operation` | `canary_gpu_8_steps` | `pilot_gpu_100_steps` | Separate approval isolation (canary approval rejected) |
| Optimizer steps | `8` | `100` (`~1.46` epochs) | Full pilot budget |
| Training order | Longest-first stress test | Seeded reproducible shuffle | Generalization & unbiased loss curve |
| Baseline val loss | None (`step 2` first) | Measured at `step 0` before step 1 | True pre-training reference |
| Eval cadence / size | Every `2` steps / `64` val rows | Every `10` steps / full `138` val rows | Lower-variance validation curve (`11` evals) |
| Checkpoints | Final adapter only | Every `20` steps (`trainer_state.pt` + adapter) | Recoverable checkpoints (`step_020..100`) |
| Best checkpoint | Final adapter only | Separate `best_adapter/` + `best_meta.json` | Protects best validation model |
| Live telemetry log | Summary at end | Per-step append to `metrics.jsonl` | Real-time loss, grad, speed, VRAM, RAM, temp |
| `max_wall_minutes` | `15.0` | `60.0` | 100 steps cannot fit within 15 min |
| Thermal limits | `78→70 °C` pacing, `85.0 °C` cutoff | **Unchanged (`78→70 °C`, `85.0 °C`)** | Proven safe in R10 canary |
| `candidate_model_tag` | `korusuke-companion-v4_4-canary:3b` | `korusuke-companion-v4_4-pilot:3b` | Unique, non-protected |
| `output_run_dir` | `v4_2_canary_<ts>` | `v4_4_pilot_<ts>` | Preserves canary & existing models |

## 3. Code, Dataset & Holdout Hashes
- **Trainer code (`scripts/train_v4_2_qlora.py`, `train_v4_2_qlora_r11_pilot_v1`):** `f4699d461d1de1b57970608e937b08dc769cc18d18dfb7931272e99cce30e996`
- **Dataset (`v4_4` LF SHA-256):**
  - `train.jsonl`: `47c357660bcf42193f8f3aa9e3a602bcada09eb3f1bc035beed9aabc03326a8f`
  - `val.jsonl`: `0644f8c91deeba4af2866903d75ec10637cd787c94069dc490757a97cdc77d0f`
  - `test.jsonl`: `cc2503e372853bdca01a3939702d8d1d5724f113508193430b12f8e49764f064`
- **Frozen holdouts (LF SHA-256):**
  - `eval_v2_frozen`: `144fb57ea8d283bfd4aa521eeb72a617cd0425b4bb24ed244a97dc568934ea01`
  - `eval_v3_independent`: `dca68489b42c96f48008b5158d1ece504302a7644e459d3544ec5870d01bb819`
  - `eval_v4_realistic`: `b1d717fb2c3e754acf63ad5d3d88ab4b9eea18591b28120bd54780500e5a248e`
  - `eval_v5_acceptance`: `6bfbb36557e9781be74f3f7a6053b95c6b19806ca4f38f888c8d46bf57726ebc`

## 4. Runtime & Resource Estimate
- **Expected wall time:** **`22–35 min`** (shuffled `p50=258`-token batches, 11 full 138-row evals, 5 checkpoints, thermal pacing); worst-case **`45–52 min`** (within `60.0 min` watchdog).
- **Expected peak VRAM / RAM / Temp:** **`~5.8 GB` VRAM**, **`~10.2–10.6 GB` RAM**, **`~79 °C`**.
- **Preflight requirement:** **`>= 6,800 MiB` free VRAM**, **`>= 5.5 GB` free RAM**, no active Ollama GPU models.

## 5. Evaluation Caveat & Verification
- **Important:** Lower validation loss does **not** prove improved real-world intelligence, Hinglish fluency, or tool-use reliability. After pilot completion, R12 live evaluation against `qwen2.5:7b-instruct-q4_K_M` and `korusuke-companion-v3_1:3b` on frozen/unseen acceptance benchmarks is mandatory before any promotion decision.
- **CPU-only tests:** `14 passed` (`test_r11_pilot_proposal.py`, `test_r10_masked_ce_equivalence.py`, `test_r10_vram_optimization.py`, `test_r10_final_preflight.py`, `test_r7_r8_r9_readiness.py`).
- **Protected models:** All 5 existing Ollama models (`qwen2.5:7b-instruct-q4_K_M`, `korusuke-companion-v3_1:3b`, `korusuke-companion-v2_1:3b`, `qwen2.5:3b-instruct-q4_K_M`, `korusuke-hinglish:3b`) are explicitly blocked in `PROTECTED_TAGS`.
- **Gate check snapshot:** `gate_auto_passed: true`, `gate_strict_passed: false` (`missing_separate_owner_approval:pilot_approval.json`), `hardware_preflight_passed: false` (`6,228 MiB < 6,800 MiB` while Brave / NVIDIA Overlay / WidgetBoard / RadeonSoftware are open).
