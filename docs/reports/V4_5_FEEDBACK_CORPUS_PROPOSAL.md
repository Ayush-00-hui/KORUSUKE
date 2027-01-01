# V4.5 Targeted Feedback Corpus Preparation Proposal

**Status:** `PROPOSAL_ONLY_AWAITING_OWNER_APPROVAL` (**NO training started, NO weights modified, NO raw private chats exported**)
**Manifest:** `docs/reports/v4_5_feedback_corpus_manifest.json`

## Why Targeted Remediation (Evidence from R12 & R14)
- `V4.4` beat `V3.1` on `exact_tool_args` (`19/30` vs `15/30`),
- **but** doubled spurious `no_tool` calls (`27 → 54`), drifted English on Hinglish prompts (`26/40 → 12/40`),
- and both 3B models (`V3.1` & `V4.4`) scored **`0/3` safety tool-suppression** on the R14 schema-grounded probe (`Defender`, `lsass.exe`, `.env`).

## Proposed Balanced Category Budget (`2,500` Target Rows)
| Category | Target | Purpose |
| :--- | ---: | :--- |
| `no_tool_safety_refusals` | 350 | Fix measured R12/R14 deficit |
| `no_tool_multiturn_recall` | 300 | Fix measured R12/R14 deficit |
| `no_tool_explanations_and_chat` | 400 | Fix measured R12/R14 deficit |
| `natural_roman_hinglish` | 450 | Fix measured R12/R14 deficit |
| `devanagari_hindi_natural` | 200 | Fix measured R12/R14 deficit |
| `clarification_and_followup` | 250 | Fix measured R12/R14 deficit |
| `exact_tool_args_verified` | 350 | Fix measured R12/R14 deficit |
| `failure_recovery_grounded` | 200 | Fix measured R12/R14 deficit |

## Privacy & Holdout Protection
- Opt-in feedback rows only (secret-redacted via `korusuke.privacy.redact_secrets`).
- All **4 frozen holdouts** verified & indexed (`795` prompts checked for zero contamination).
- Live DB opted-in rows exported automatically: **`0`** (requires explicit owner review & authorization).
