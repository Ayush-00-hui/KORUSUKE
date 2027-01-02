# KORUSUKE — Phase R18.1 Semantic Memory & Preference Intelligence Report

**Date:** 2027-01-02  
**Baseline Checkpoint:** `main` @ `992de8baf79a9ca8171f99aef4c0642e36619003`  
**Status:** **COMPLETE & VERIFIED** (`tests/test_r18_cognitive_upgrade.py`: `5/5`, full `pytest tests/ -q`: **`354/354` passed**)

---

## 1. Root Causes Resolved (From R17.6 Audit)

1. **`UNS-01` (Missed Hinglish preference phrasing):** `"Aaj se mere saath Hinglish mein hi baat karna."` missed the old single-pattern regex in `router.py` and fell through to chat fallback.
2. **`MT_MEM` (`0/4` on unseen SOV Hindi/Hinglish recall):** `"Yaad rakh mera fictional robot tag NOVA-409 hai."` failed to split SOV key/value cleanly before trailing `hai`, so nothing was persisted to SQLite.
3. **`UNS-06` (Date/time English leak):** `get_datetime` had no Hinglish/Hindi localization branch in `router.py`, emitting English even after saving Hinglish preference.
4. **Negative-language bug caught by R18 unit tests:** `extract_language_intent()` initially checked `avoided == "english"` instead of normalized `"en"`, flipping `"English mein jawab mat dena."` to `"en"` — caught immediately and fixed (`avoided == "en"`).

---

## 2. Architecture Implemented (`src/korusuke/core/memory_intel.py`)

- **`StructuredMemoryIntent` dataclass:** typed extraction (`kind`, `key`, `value`, `entity_type`, `temporary`, `confidence`, `source_lang`).
- **`extract_language_intent()`:** structural separation across 6 intents (`os_language_manual`, `reset_language`, `recall_language_pref`, `translation`, `temp_language_override`, `set_language_pref`) using verb/frame composition instead of brittle exact-sentence hardcoding.
- **`extract_memory_intent()`:** parses both **English SVO** (`"remember that my X is Y"`, `"update my X to Y"`) and **Hindi/Hinglish SOV** (`"yaad rakh mera X Y hai"`, `"nahi, mera X ab Y hai"`, `"mera X kya tha?"`, `"mera X bhool jao"`), preserving exact alphanumeric identifiers, numbers, and casing.
- **`recall_structured_memory()`:** bounded retrieval combining exact normalized-key match (`score=1.0`), safe substring containment (`0.75`), and token-overlap F1 (`>= 0.50`) — instant `< 1 ms`, zero ML stall, owner-isolated.
- **`verify_memory_persisted()`:** directly re-reads SQLite after writes — **never claims saved/remembered unless persistence is verified.**
- **`localize_deterministic_reply()`:** renders `get_datetime`/`date_time` AND `system_status` (battery, RAM, CPU, GPU, disk, network, active_app) naturally in Hinglish, Devanagari Hindi, and English.

---

## 3. Measured Before / After (`docs/reports/r18_1_memory_before_after.json`)

| Scenario | R17.6 Before | R18.1 After |
|---|---|---|
| `UNS-01` (`"Aaj se mere saath Hinglish mein hi baat karna."`) | `FAIL` | **`PASS`** (`route="language_preference"`) |
| `UNS-06` (`"Abhi waqt kya ho raha hai aur aaj kaunsi tareekh hai?"`) | `EN_LEAK` | **`PASS`** (Hinglish date/time + strict check) |
| `MT_MEM` (5, 10, 15, 30 intervening turns, `FALCON-909`) | **`0/4`** | **`4/4`** (`route="memory_recall"`) |
| SQLite restart persistence (fresh `RobotController` reopen) | Not re-tested | **`PASS`** (`hinglish` + `FALCON-909`) |
| Guest isolation **with verified owner save + recall precondition** | Unverified precondition | **`PASS`** (`owner_persisted=True`, `owner_recalled=True`, `guest_leaked=False`) |
| Credential blocking (`bank OTP 482910`) | Blocked | **`PASS`** (`route="credential_blocked"`) |
| Contradiction / correction (`NOVA-409 -> ORION-512`) & forget | Partial | **`PASS`** |
| `HIST-06` clean browser summary (no duplicate mock suffix) | `"Browser open_site -> "` | **`PASS`** |
