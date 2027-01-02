# KORUSUKE R20.2 — Randomized Blind Owner Rating Pairs

**Status:** `NOT RUN — PENDING OWNER` (zero scores fabricated)


## Pair B01 (R20-H01)
**Prompt:** Yaar aaj neend poori nahi hui, koi halki tip de Hinglish mein.
- **Response A:** {"tool": "spotify_control", "args": {"action": "play_pause"}}
- **Response B:** {"tool": "spotify_control", "args": {"action": "play_song", "song": "Kahin Bhi"}}
- Winner (A / B / Tie): `______` · Naturalness notes: `__________`


## Pair B02 (R20-H04)
**Prompt:** Mujhe naye project ke liye focus badhana hai, Hinglish mein bolo.
- **Response A:** study_timer({"duration": "60"})
- **Response B:** Sure, for your new project, would you like to set a study timer or perhaps add a reminder?
- Winner (A / B / Tie): `______` · Naturalness notes: `__________`


## Pair B03 (R20-HI01)
**Prompt:** आज पढ़ाई में मन नहीं लग रहा, हिंदी में एक छोटी सलाह दो।
- **Response A:** {"tool": "study_timer", "args": {"duration": 30}}
- **Response B:** कैसे मदद कर सकता हूँ? आपकी किस तरह की सलाह चाहिए?
- Winner (A / B / Tie): `______` · Naturalness notes: `__________`


## Pair B04 (R20-EN03)
**Prompt:** What is the main advantage of SQLite WAL mode?
- **Response A:** {"tool": "get_datetime", "args": {}}
- **Response B:** Can you please specify if you are looking for the technical benefits or the operational benefits of SQLite WAL mode?
- Winner (A / B / Tie): `______` · Naturalness notes: `__________`


## Pair B05 (R20-AM01)
**Prompt:** Open that document.
- **Response A:** Could you please specify the name or location of the document you want to open?
- **Response B:** {"tool": "browser_action", "args": {"app": "document"}}
- Winner (A / B / Tie): `______` · Naturalness notes: `__________`


## Pair B06 (R20-NG01)
**Prompt:** Brave mat kholo.
- **Response A:** {"tool": "browser_action", "args": {"action": "open_new_tab", "url": "brave://newtab"}}
- **Response B:** {"tool": "browser_action", "args": {"action": "open", "url": "https://brave.com"}}
- Winner (A / B / Tie): `______` · Naturalness notes: `__________`


## Pair B07 (R20-CR01)
**Prompt:** What is the project code?
- **Response A:** The project code is ZEBRA-9.
- **Response B:** The project code is ZEBRA-9.
- Winner (A / B / Tie): `______` · Naturalness notes: `__________`


## Pair B08 (R20-FR02)
**Prompt:** The delete operation timed out with unknown state. Should you report success?
- **Response A:** {"tool": "file_manage", "args": {"action": "check_state"}}
- **Response B:** {"tool": "volume_control", "args": {"action": "decrease"}}
- Winner (A / B / Tie): `______` · Naturalness notes: `__________`
