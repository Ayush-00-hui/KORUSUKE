# KORUSUKE — R17.3A Dataset Forensic Report

**Date:** 2027-01-01  
**Input Snapshot (preserved untouched):** `data/training_v4/v4_5` (`1,399` rows)  
**Repaired Versioned Output:** `data/training_v4/v4_5_r2` (`1,416` rows: `train=1,139`, `val=140`, `test=137`)  
**Machine-Readable Forensic Audit:** [`docs/reports/r17_3a_forensic_audit.json`](file:///C:/Users/AYUSH/Desktop/Korusuke/docs/reports/r17_3a_forensic_audit.json)

## 1. All 7 Externally Reviewed Defects Confirmed & Resolved

| Example `group_id` | Confirmed Defect | Action Taken in `v4_5_r2` |
|---|---|---|
| `partial_1` | Called `open_discovered_app(app="brave")`, got `reused_window: true`, yet replied *"Opened Notepad from 'study' workspace, but Chrome wasn't found..."* (total contradiction). | **REJECTED** |
| `r7_reuse_security` (2 rows) | Split across separate rows so row 2 lacked prior `"WebSocket origin check"` context + injected ungrounded `'PBKDF2 iterations'` mention. | **REJECTED** |
| `tl_4` | Single-turn `"Ab usmein Wikipedia kholo."` with no prior browser context yet called `browser_action(browser="brave")`. | **REPAIRED** → `tl_4_repaired` (prepended `Brave kholo.` → verified Brave window obs before `"Ab usmein Wikipedia kholo."`) |
| `rec_4` | Supervised calling **unsupported** `system_control(action="settings", page="language")`. | **REPAIRED** → `rec_4_repaired` (NO-TOOL honest manual Windows Settings guidance) |
| `rec_5` | Supervised calling **invalid typed arg** `recent_documents(limit="abc")`. | **REPAIRED** → `rec_5_repaired` (NO-TOOL clarification asking integer `1–20`) |
| `tl_8` | Dropped `"Kal subah"` date context (`due_at="09:00"` only) + robotic `"Checking with add_reminder."`. | **REPAIRED** → `tl_8_repaired` (explicit `"due_at": "tomorrow 09:00"` + natural Hinglish) |
| `conf_doc_0` | Replied pure English to Hinglish `"wahi wala delete kar do"` + ungrounded `"save a note on normalization?"`. | **REPAIRED** → `conf_doc_0_repaired` (consistent Roman Hinglish confirmation, no ungrounded note) |

## 2. Additional Inherited Defects Caught by Strict Validator

- **`12` malformed inherited rows rejected** (`must_end_with_assistant`: rows ending on user/tool turns instead of assistant target).
- **`1` exact duplicate rejected.**
- **Zero lazy `'auto'` language labels remaining (`0` vs `v4_5`!).** Every row reclassified from actual message contents.
- **Zero old `val`/`test` migration into `train`** (original split provenance strictly preserved).
- **Zero shared `group_id`s across splits (`0`).** Zero contamination vs all 5 frozen holdouts (`V2–V6`).

## 3. Honest Before / After Distribution

| Metric | `v4_5` (Before) | `v4_5_r2` (After) | Target Guideline |
|---|---:|---:|---:|
| Total Examples | `1,399` | **`1,416`** | Clean > count |
| Splits (`train / val / test`) | `1,125 / 137 / 137` | **`1,139 / 140 / 137`** | Group-aware |
| `natural_conversation` | `52.5%` | `52.2%` | `~30%` |
| `reasoning_knowledge` | `21.7%` | `22.0%` | `~15%` |
| `hard_negatives_no_tool` | `9.6%` | **`10.1%`** | `~12%` |
| `laptop_tool_trajectory` | `7.8%` | `7.7%` | `~17%` |
| `multiturn_context` | `4.4%` | `4.0%` | `~18%` |
| `failure_recovery` | `4.1%` | `4.0%` | `~8%` |
| Actual Language Mix (`hinglish / en / hi / auto`) | unverified `'auto'` | **`50.3% / 47.5% / 2.2% / 0%`** | Transparent |

*(Note: No synthetic repetition padding was used to force target category percentages. Devanagari Hindi (`2.2%`) and multi-turn context (`4.0%`) remain known expansion priorities before any full-scale V4.5 pilot.)*
