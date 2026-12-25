# KORUSUKE Future Fine-Tuning Plan (LoRA / QLoRA)

## 1. Guiding Constraint
Per `docs/MASTER_ROADMAP.md`, KORUSUKE does **not** perform automatic self-training, source self-modification, or premature weight fine-tuning. All customization during Phase 3 occurs cleanly through:
- Prompt/persona structuring (`PersonalityEngine`)
- Categorized long-term memory & approved RAG (`MemoryManager`, `LocalKnowledgeBase`)
- Explicit procedural trigger rules (`FeedbackManager`)
- Curated opt-in interaction logs (`feedback_dataset` table in SQLite)

## 2. Opt-In Dataset Curation (`feedback_dataset`)
Table schema added in `src/korusuke/memory.py` (`schema_migrations v2`):
- `user_request`: sanitized user utterance (`redact_secrets` applied)
- `model_response`: assistant reply
- `selected_tools`: JSON list of invoked allowlisted tools
- `verified_outcome`: post-execution verification status (`ActionVerifier`)
- `user_correction`: explicit correction or style feedback (`"I prefer shorter answers"`, `"That answer was wrong"`)
- `expected_behavior`: target correction summary
- `opted_in`: integer flag (`0` by default; export scripts filter strictly `WHERE opted_in = 1`)

## 3. Future Offline Fine-Tuning Pipeline (Recommended Target: DGX Spark or Cloud-Isolated Export)
1. **Export & Scrub**: Export `opted_in = 1` samples to JSONL after running a second secret/PII audit pass (`redact_secrets` + `is_sensitive_memory` filter).
2. **Dataset Split**: Reserve deterministic holdout split covering English, Hindi, Hinglish, tool-calling JSON conformance, and refusal behavior (`>= 500` vetted examples minimum).
3. **Training Method**: QLoRA (`4-bit` NF4 base `Qwen2.5-7B-Instruct` or `Qwen2.5-3B-Instruct`, rank `r=16`, `alpha=32`, target `q_proj,v_proj,k_proj,o_proj`) using TRL `SFTTrainer` (or Unsloth) — NOT on an 8 GB laptop GPU while interactive voice/desktop workloads are running.
4. **Export & GGUF Quantization**: Merge LoRA adapter -> convert to `Q4_K_M` GGUF -> register Modelfile cleanly in Ollama (`korusuke-qwen2.5:7b-q4_K_M`).
5. **Promotion Gate**: Must beat the baseline `qwen2.5:7b-instruct-q4_K_M` measurably on `ModelEvaluator` + `qa_phase3_eval_200.py` + `tests/test_phase3_2_memory_rag_security.py` prompt-injection & tool-safety checks before becoming the default model profile.
