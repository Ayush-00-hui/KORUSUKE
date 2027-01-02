# KORUSUKE — R19.9 Evidence-Driven Training Decision

**Date:** 2027-01-02 · **Status:** **`NO TRAINING LAUNCHED — OWNER DECISION REQUIRED`**

## 1. Evidence Summary

- Both fine-tuned 3B models (`v3_1:3b`: **`41.7%`**, `v4_4:3b`: **`43.3%`**) trail unmodified `qwen2.5:7b-instruct-q4_K_M` (**`71.7%`**) by **`28.4–30.0 percentage points`** on the new 120-case independent suite (`datasets/eval_r19_9_120.jsonl`).
- The largest deficit is **not formatting** (`v4_4:3b` achieved **`10/10`** on `exact_tool_args`), it is **over-tooling bias** on `negation` (`0/10`), `ambiguity` (`0/10`), and `tool_abstention` (`0–1/10`).

## 2. Recommendation

1. **Primary recommendation (zero training cost, immediate `+30 pp` gain):** Evaluate making `qwen2.5:7b-instruct-q4_K_M` the sticky primary model (keeping deterministic `< 2 ms` fast paths and `1,311 MiB` free VRAM headroom on RTX 5070 8 GB) instead of fine-tuning another 3B adapter right now.
2. **Optional future 3B QLoRA proposal (NOT launched, NOT approved):** If a lower-VRAM 3B footprint is later required alongside heavy GPU apps, curate a balanced hard-negative dataset specifically targeting `negation` (EN/Hinglish/Hindi), `ambiguity` clarification, and `tool_abstention` (at least 40% non-tool responses), preserving frozen V2–V6 benchmarks and verifying exact/group contamination before requesting a digest-bound 8-step canary approval.

No model training, dataset overwrite, weight download, or promotion was executed.
