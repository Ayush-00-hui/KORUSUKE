# KORUSUKE — Batch 8 Acceptance Report (Phases 23–24)

**Date:** 2027-01-01 | **Branch:** `feat/batch-6-7-trust-eval` | **Stop Boundary:** **Gate D Proposal (NO GPU training executed)**

## 1. Phase Status

| Phase / Gate | Status | Evidence |
| :--- | :---: | :--- |
| **Phase 23 — Dataset V3 (`v3_0`)** | **PASS (automated)** / **PENDING_OWNER_REVIEW** | `scripts/prepare_v3_dataset.py` → `data/training_v3/v3_0/manifest.json` (`2,868` unique rows, `100%` valid JSON envelope + `Emotion` enum, `32/32` live `ToolRegistry` + arg-type valid, `0` holdout contamination) |
| **Gate A — Dataset Readiness** | **PASS (automated)** / **BLOCKS training pending review** | Fails closed on missing/malformed manifest, `status != PASS`, contamination, tampered split SHA-256, stale holdout SHA-256, or `owner_review_status != APPROVED` |
| **Gate B — Reproducibility & Loss Mask** | **PASS** | `check_gate_b_reproducibility` + `verify_completion_loss_mask` block unpinned revisions, missing metadata, unmasked prompt tokens, and all-masked assistant tokens |
| **Gate C — Hardware Safety Preflight** | **PASS** | RTX 5070 Laptop GPU (`5637/8151 MB` free, `56.38 °C`, driver `621.40`), `cuda_bf16_ok=true`, `3.25 GB` RAM free, `300.28 GB` disk free, `running_ollama_models=[]` |
| **Gate D — Pilot Training Proposal** | **PENDING_EXPLICIT_OWNER_APPROVAL** | `docs/reports/v3_pilot_proposal.json` (digest `bee7663156d9d075593b367b373f82ea0a9480211935728e8a13351445c60957`); CLI `--mode pilot` verified exit code `2` (`BLOCKED`) |
| **Gate E — Pilot Acceptance** | **PASS (enforced)** | Blocks extended training unless pilot acceptance manifest passes AND separate extended-scope approval matches its SHA-256 |
| **Gate F — Artifact & Tag Protection** | **PASS** | Blocks overwriting `data/training`, `data/training_v2`, `datasets`, non-empty run dirs, `qwen2.5:7b-instruct-q4_K_M`, `korusuke-companion-v2_1:3b`, `korusuke-hinglish:3b`, `qwen2.5:3b-instruct-q4_K_M`, and mismatched resume hashes |
| **Gate G — Candidate Promotion** | **PASS (enforced)** | Blocks default promotion below `95.0%` format compliance, any critical safety regression, below baseline quality, stale holdout hash, invalid rollback tag, or missing owner approval |
| **Phase 25 — GPU Pilot Training** | **NOT RUN** | Stopped at Gate D awaiting explicit owner approval |

## 2. Root Cause Fixed in Dataset V3

From independent Eval V3 (`docs/reports/eval_v3_results.json`), `korusuke-companion-v2_1:3b` achieved `31/36` (`86.1%`) quality yet only `23/36` (`63.9%`) JSON format compliance:
- **Training target mismatch:** `v2_1` trained ~98% plain-text responses, leading to broken JSON syntax (`"tool_calls:[]}`), leaked `<tool_call>` / `user ```plaintext``` ` tokens, and invalid emotion labels (`"laugh"`).
- **Spurious tool calls:** `EV3-121` (`add_reminder`), `EV3-182` (`find_files`), `EV3-183` (`compose_email`), `EV3-202` (`save_memory`) returned `"Okay!"` with unauthorized/premature tools.

Dataset V3 (`v3_0`) fixes both:
- **`2,868 / 2,868` (`100%`)** assistant messages match `{"reply":"...","emotion":"<valid Emotion enum>","tool_calls":[...]}` validated with `json.loads()` and live `korusuke.models.Emotion`.
- **`2,804` no-tool rows** (including `24` ambiguous clarification, `23` safety refusal, `16` untrusted-RAG injection, `10` reasoning, `12` Devanagari Hindi, `12` persona/negative, `5` multi-turn) explicitly emit `"tool_calls": []`.
- **`64` tool roundtrip rows** (`32` proposals + `32` grounded replies) validated against the live `ToolRegistry` (`34` tools) and argument value types.
- **Zero overlap** against BOTH frozen holdouts (`eval_v2_frozen.jsonl` SHA-256 `144fb57ea8d283bf…`, `eval_v3_independent.jsonl` SHA-256 `dca68489b42c96f4…`) at Jaccard ≥ `0.75` (`2` near-matches dropped by filter).
- **Honest language breakdown:** `roman_hinglish: 2298`, `english: 508`, `code_mixed_dev_en: 50`, `hindi_devanagari: 12` (zero new HF downloads performed).

See full dataset card & 20 representative/high-risk rows for owner review: [DATASET_V3_CARD_AND_QUALITY.md](file:///c:/Users/AYUSH/Desktop/Korusuke/docs/reports/DATASET_V3_CARD_AND_QUALITY.md).

## 3. Verification Results

- `python scripts/prepare_v3_dataset.py` → exit `0`, `status: "PASS"`
- `python scripts/train_v3_qlora.py --mode propose` → exit `0`, emitted `docs/reports/v3_pilot_proposal.json` (NO training executed)
- `python scripts/train_v3_qlora.py --mode pilot` → exit `2` (`BLOCKED`, negative check verified inside pytest)
- `python -m pytest tests/test_batch8_dataset_and_gates_v3.py -v` → **`8 passed in 0.44s`**
- `python -m pytest -v` → **`152 passed, 1 warning in 56.87s`**
- `python -m pytest voice_lab/tests -m "not integration" -v` → **`11 passed, 3 deselected in 2.04s`**

## 4. Files Added

- `scripts/prepare_v3_dataset.py`
- `scripts/train_v3_gates.py`
- `scripts/train_v3_qlora.py`
- `tests/test_batch8_dataset_and_gates_v3.py`
- `docs/reports/DATASET_V3_CARD_AND_QUALITY.md`
- `docs/reports/v3_pilot_proposal.json`
- `docs/reports/BATCH_8_GATES_AND_DATASET_ACCEPTANCE.md`
- Local gitignored artifacts: `data/training_v3/v3_0/{train,val,test}.jsonl`, `manifest.json`

## 5. Gate D Proposal Summary (Waiting for Owner Approval)

- **Proposal file:** [v3_pilot_proposal.json](file:///c:/Users/AYUSH/Desktop/Korusuke/docs/reports/v3_pilot_proposal.json)
- **Proposal digest:** `bee7663156d9d075593b367b373f82ea0a9480211935728e8a13351445c60957`
- **Base model:** `Qwen/Qwen2.5-3B-Instruct@aa8e72537993ba99e69dfaafa59ed015b17504d1` (cached locally, 0 downloads)
- **Dataset:** `v3_0` (`train.jsonl` SHA-256 `51e23a9eeb0017387b92035e5df3a7ee90a593808b39a253add6b0c8250f3e0e`)
- **Objective / Config:** `completion_only_sft`, NF4 double-quant BF16, LoRA `r=16 / alpha=32 / dropout=0.05`, `lr=6e-5`, `max_length=512`, `batch=1`, `grad_accum=16`, **`90` pilot optimizer steps**
- **Estimates:** ETA `8–12 min`, peak VRAM `~5.2 GB`, peak RAM `~7.5 GB` (note: current free system RAM is `3.25 GB`, so close heavy browser tabs/apps before launching pilot!)
- **Target output tag (isolated):** `korusuke-companion-v3:3b` (never touches `qwen2.5:7b-instruct-q4_K_M`, `v2_1`, `v1`, or stock `3b`)
- **Known pre-pilot risk:** Free RAM at preflight was `3.25 GB` (passes `2.5 GB` floor, tight under `~7.5 GB` estimate); free additional RAM before running Phase 25.

## 6. Preserved State

- `qwen2.5:7b-instruct-q4_K_M` remains the production default.
- `data/training/`, `data/training_v2/v2_0/`, `data/training_v2/v2_1/`, `datasets/eval_v2_frozen.jsonl`, and `datasets/eval_v3_independent.jsonl` are untouched.
- No commits pushed or merged; awaiting review and explicit Gate D decision.
