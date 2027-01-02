"""Phase R18.1 — Structured Semantic Memory, Preference Intelligence & Localization.

Replaces brittle single-sentence regex checks with:
  - Typed `StructuredMemoryIntent` extraction for English (SVO) and Hindi/Hinglish (SOV)
  - Strict 5-way language intent separation (OS display language, translation,
    temporary turn-only override, reset, persistent preference, recall)
  - Bounded token-overlap + normalized-key semantic memory retrieval (zero ML stall)
  - Verified SQLite persistence confirmation (never claims saved without re-read check)
  - Consistent deterministic reply localization (date/time, system stats, browser, window)
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from korusuke.core.working_memory import detect_language_hint

_STOP_TOKENS = frozenset({
    "my", "the", "a", "an", "is", "was", "are", "were", "what", "whats", "which",
    "mera", "meri", "mere", "kya", "tha", "thi", "hai", "hain", "ko", "ka", "ki", "ke",
    "mein", "me", "se", "please", "batao", "bata", "tell", "remember", "yaad", "rakh",
    "rakhna", "again", "abhi", "kar", "karo", "for", "of", "in", "on", "to", "that",
    "this", "fictional", "note", "save", "update", "change", "correct", "forget",
    "bhool", "jao", "delete", "hata", "do",
})

_WEEKDAYS_HI = {
    "Monday": "सोमवार", "Tuesday": "मंगलवार", "Wednesday": "बुधवार",
    "Thursday": "गुरुवार", "Friday": "शुक्रवार", "Saturday": "शनिवार", "Sunday": "रविवार",
}
_MONTHS_HI = {
    "January": "जनवरी", "February": "फ़रवरी", "March": "मार्च", "April": "अप्रैल",
    "May": "मई", "June": "जून", "July": "जुलाई", "August": "अगस्त",
    "September": "सितंबर", "October": "अक्टूबर", "November": "नवंबर", "December": "दिसंबर",
}


@dataclass(frozen=True)
class StructuredMemoryIntent:
    kind: str  # "none" | "os_language_manual" | "translation" | "reset_language" | "recall_language_pref" | "temp_language_override" | "set_language_pref" | "save_memory" | "correct_memory" | "forget_memory" | "recall_memory"
    key: str = ""
    value: str = ""
    entity_type: str = "fact"  # "language" | "identifier" | "preference" | "project" | "fact"
    temporary: bool = False
    confidence: float = 0.0
    source_lang: str = "auto"
    metadata: dict[str, Any] = field(default_factory=dict)


def _norm_lang_token(raw: str) -> str:
    low = (raw or "").strip().lower()
    if "hinglish" in low or "mix" in low:
        return "hinglish"
    if "hindi" in low or "हिंदी" in low:
        return "hi"
    if "english" in low or "angrezi" in low:
        return "en"
    return ""


def _infer_entity_type(key: str, value: str) -> str:
    kl = key.lower()
    if "project" in kl:
        return "project"
    if any(t in kl for t in ("lang", "tone", "style", "prefer", "fav", "favorite", "colour", "color")):
        return "preference"
    if re.search(r"\b[A-Z]{2,}-\d{1,6}\b", value) or re.fullmatch(r"[A-Za-z0-9_-]{3,24}", value.strip()):
        if any(ch.isdigit() for ch in value):
            return "identifier"
    return "fact"


def _normalize_key(raw_key: str) -> str:
    txt = unicodedata.normalize("NFC", (raw_key or "").strip().lower())
    # Preserve letters (Latin + Devanagari/Unicode marks), digits, underscores, hyphens, spaces
    cleaned = "".join(
        ch for ch in txt
        if ch.isalnum() or unicodedata.category(ch).startswith("M") or ch in {" ", "_", "-"}
    )
    cleaned = re.sub(r"[\s-]+", "_", cleaned.strip())
    return re.sub(r"_+", "_", cleaned).strip("_")


def _content_tokens(text: str) -> set[str]:
    norm = unicodedata.normalize("NFC", (text or "").lower())
    toks = re.findall(r"[\w\u0900-\u097F]+", norm)
    return {t for t in toks if t not in _STOP_TOKENS and len(t) >= 2}


def extract_language_intent(raw_input: str) -> StructuredMemoryIntent:
    """Structurally classify language-related intents across EN, Hindi & Roman Hinglish."""
    txt = (raw_input or "").strip()
    low = txt.lower()
    src_lang = detect_language_hint(txt)
    if not txt:
        return StructuredMemoryIntent(kind="none", source_lang=src_lang)

    # 1. Windows / OS display language — strictly separate from chat preference!
    if re.search(
        r"\b(?:windows|system|os|laptop|pc)\s+(?:ki\s+|ka\s+)?(?:display\s+|ui\s+|system\s+)?(?:language|bhasha)\b"
        r"|\bdisplay\s+language\s+(?:change|badlo|set|settings|kar)\b"
        r"|\b(?:open|change)\s+(?:windows\s+)?language\s+settings\b",
        low,
    ):
        return StructuredMemoryIntent(kind="os_language_manual", entity_type="language", confidence=0.98, source_lang=src_lang)

    # 2. Reset / forget language preference
    if re.search(
        r"\b(?:forget|reset|clear|remove|hata(?:o|\s+do))\s+(?:my\s+|meri\s+)?(?:saved\s+)?language\s+(?:preference|setting)\b"
        r"|\breset\s+language\s+to\s+auto\b",
        low,
    ):
        return StructuredMemoryIntent(kind="reset_language", entity_type="language", value="auto", confidence=0.97, source_lang=src_lang)

    # 3. Recall saved language preference
    if re.search(
        r"\b(?:kis\s+(?:language|bhasha)\s+(?:mein|me)\s+(?:baat|bol(?:ne|na)|reply|jawab)|"
        r"(?:what|which)\s+language\s+(?:did\s+i|should\s+(?:you|we)|are\s+we|do\s+i)\b|"
        r"(?:meri|my)\s+(?:preferred|saved|default)?\s*language(?:\s+preference)?\s+(?:kya|what)\b)",
        low,
    ):
        return StructuredMemoryIntent(kind="recall_language_pref", entity_type="language", confidence=0.96, source_lang=src_lang)

    # 4. Translation request — NEVER mutate preferred_language!
    if re.search(
        r"\b(?:translate|translation|anuvad|anuvaad)\b"
        r"|\b(?:hindi|hinglish|english)\s+(?:mein|me)\s+(?:translate|meaning|matlab|anuvad)\b",
        low,
    ):
        return StructuredMemoryIntent(kind="translation", entity_type="language", confidence=0.95, source_lang=src_lang)

    # 5. Temporary turn-only language switch — NEVER persist!
    lang_tok_pat = r"(hinglish|hindi[\s-]+english\s+mix|hindi|english|हिंदी)"
    m_temp = re.search(
        rf"\b(?:just\s+for\s+this\s+(?:turn|message|reply)|only\s+(?:for\s+)?this\s+(?:time|turn|message|reply)|"
        rf"for\s+this\s+turn\s+only|sirf\s+(?:is\s+baar|abhi\s+ke\s+liye|ek\s+baar)|is\s+baar\s+sirf)\b.*?\b{lang_tok_pat}\b"
        rf"|\b{lang_tok_pat}\s+(?:mein|me)\s+(?:sirf\s+is\s+baar|just\s+this\s+once)\b",
        low,
    )
    if m_temp:
        tok = m_temp.group(1) or m_temp.group(2) or ""
        nl = _norm_lang_token(tok)
        if nl:
            return StructuredMemoryIntent(
                kind="temp_language_override", key="preferred_language", value=nl,
                entity_type="language", temporary=True, confidence=0.95, source_lang=src_lang,
            )

    # 6. Persistent language preference (structural verb + language + absence of question mark/action clause)
    if "?" in txt or len(txt.split()) > 16:
        return StructuredMemoryIntent(kind="none", source_lang=src_lang)

    # Negative form: "English mein jawab mat dena", "don't reply in English"
    m_neg = re.search(
        rf"(?:don'?t|do\s+not|never|stop)\s+(?:reply(?:ing)?|speak(?:ing)?|talk(?:ing)?|answer(?:ing)?)\s+(?:to\s+me\s+)?in\s+{lang_tok_pat}"
        rf"|{lang_tok_pat}\s+(?:mein|me)\s+(?:jawab|reply|baat|bolna)\s+mat\s+(?:dena|karna|karo|kro|bolna)",
        low,
    )
    if m_neg:
        avoided = _norm_lang_token(m_neg.group(1) or m_neg.group(2) or "")
        if avoided:
            target = "hinglish" if avoided == "en" else "en"
            return StructuredMemoryIntent(
                kind="set_language_pref", key="preferred_language", value=target,
                entity_type="language", temporary=False, confidence=0.93, source_lang=src_lang,
            )

    # Positive persistent preference — semantic marker combination (handles "Aaj se mere saath Hinglish mein hi baat karna."!)
    m_lang_mention = re.search(rf"\b{lang_tok_pat}\b", low)
    if m_lang_mention:
        has_conv_verb = bool(
            re.search(
                r"\b(?:talk|speak|reply|chat|respond|answer|converse|switch|change|set|baat|bol(?:na|o|iye)?|jawab)\b",
                low,
            )
        )
        has_pref_frame = bool(
            re.search(
                r"\b(?:aaj\s+se|ab\s+se|aage\s+se|hamesha|from\s+now(?:\s+on)?|always|preferred|default|"
                r"mujhse|mujhe|mere\s+saath|hamse|humein|to\s+me|with\s+me)\b",
                low,
            )
        )
        # Ensure it's NOT asking to write/explain/search an unrelated subject in that language
        is_content_task = bool(
            re.search(r"\b(?:explain|define|summarize|write\s+(?:a|an|code|essay)|open|search|calculate|what|how|why)\b", low)
        )
        # Ensure it's NOT a multi-word imperative with other commands ("open youtube and talk")
        is_other_action = bool(re.search(r"\b(?:kholo|chalao|bajao|band\s+karo|delete|send|bhej)\b", low))
        if has_conv_verb and not is_content_task and not is_other_action and (has_pref_frame or len(txt.split()) <= 7):
            nl = _norm_lang_token(m_lang_mention.group(1))
            if nl:
                return StructuredMemoryIntent(
                    kind="set_language_pref", key="preferred_language", value=nl,
                    entity_type="language", temporary=False, confidence=0.92, source_lang=src_lang,
                )

    return StructuredMemoryIntent(kind="none", source_lang=src_lang)


def extract_memory_intent(raw_input: str) -> StructuredMemoryIntent:
    """Structurally extract save / correct / forget / recall memory intents (EN SVO + HI/Hinglish SOV)."""
    txt = (raw_input or "").strip()
    if not txt or txt.startswith("/"):
        return StructuredMemoryIntent(kind="none")
    src_lang = detect_language_hint(txt)
    low = txt.lower().strip()

    # Do not treat language preference queries as generic facts
    if "language" in low or "bhasha" in low:
        return StructuredMemoryIntent(kind="none", source_lang=src_lang)

    # 1. Explicit forget ("forget my X", "mera X bhool jao", "मेरा X भूल जाओ")
    _KEY_CLASS = r"[^\n?.!:,=]{2,48}"
    m_fg = re.match(
        rf"^\s*(?:please\s+)?(?:forget|remove|erase)\s+(?:my\s+|the\s+saved\s+)({_KEY_CLASS}?)\s*[.!?।]*$"
        rf"|^\s*(?:mera|meri|mere|my|मेरा|मेरी|मेरे)\s+({_KEY_CLASS}?)\s+(?:bhool\s+jao|hata\s+do|delete\s+kar(?:\s+do|o)?|भूल\s+जाओ|हटा\s+दो)\s*[.!?।]*$",
        txt,
        re.IGNORECASE,
    )
    if m_fg and not low.startswith("don't forget"):
        raw_k = next((g for g in m_fg.groups() if g), "").strip()
        key = _normalize_key(raw_k)
        if key:
            return StructuredMemoryIntent(kind="forget_memory", key=key, confidence=0.95, source_lang=src_lang)

    # 2. Explicit correction ("update/change/correct my X to Y", "nahi, mera X ab Y hai", "मेरा X अब Y है")
    m_cor = re.match(
        rf"^\s*(?:please\s+|no\s*,?\s*|nahi\s*,?\s*|actually\s*,?\s*|नहीं\s*,?\s*)?(?:update|change|correct)\s+(?:my\s+)({_KEY_CLASS}?)\s+to\s+([^.!?\n।]+)[.!?।]*$"
        rf"|^\s*(?:nahi|no|actually|नहीं)[,\s]+(?:mera|meri|mere|my|मेरा|मेरी|मेरे)\s+({_KEY_CLASS}?)\s+(?:ab\s+|अब\s+)?(?:is|=|:)\s*([^.!?\n।]+)[.!?।]*$"
        rf"|^\s*(?:nahi|no|actually|नहीं)?[,\s]*(?:mera|meri|mere|my|मेरा|मेरी|मेरे)\s+({_KEY_CLASS}?)\s+(?:change\s+ho\s+gaya(?:\s+hai)?[,\s]+|बदल\s+गया(?:\s+है)?[,\s]+)?(?:ab|अब)\s+([^\s.!?\n।][^.!?\n।]*?)\s+(?:hai|है)\s*[.!?।]*$",
        txt,
        re.IGNORECASE,
    )
    if m_cor and "?" not in txt:
        groups = [g for g in m_cor.groups() if g is not None]
        if len(groups) >= 2:
            key = _normalize_key(groups[0])
            val = groups[1].strip(" .!?।\"'")
            if key and val and val.lower() not in {"kya", "what", "क्या"}:
                return StructuredMemoryIntent(
                    kind="correct_memory", key=key, value=val,
                    entity_type=_infer_entity_type(key, val), confidence=0.93, source_lang=src_lang,
                )

    # 3. Explicit recall — REQUIRE possessive/personal markers so general questions
    #    like "what is photosynthesis?" or "what is TCP?" are NEVER treated as memory lookups!
    m_rec = re.match(
        rf"^\s*(?:turn\s+\d+\s*:\s*)?(?:"
        rf"(?:what(?:'s|\s+is|\s+was)|tell\s+me\s+(?:what\s+)?|do\s+you\s+remember\s+(?:what\s+)?|remind\s+me\s+(?:what\s+)?)"
        rf"\s+(?:my|our)\s+({_KEY_CLASS}?)(?:\s+(?:is|was|again|please|now))?\s*[?.!]*$"
        rf"|(?:batao|bata|yaad\s+hai|बताओ|याद\s+है)?[,\s]*(?:mera|meri|mere|apna|apni|apne|my|मेरा|मेरी|मेरे)\s+({_KEY_CLASS}?)\s+(?:kya|konsa|kaunsa|kaunsi|क्या|कौन\s*सा|कौन\s*सी)\s*(?:tha|thi|hai|h|hota|था|थी|है)?\s*[?.!।]*$"
        rf"|(?:yaad\s+hai|याद\s+है)\s+(?:mera|meri|mere|my|मेरा|मेरी|मेरे)\s+({_KEY_CLASS}?)\s*[?.!।]*$"
        rf")",
        txt,
        re.IGNORECASE,
    )
    if m_rec:
        raw_k = next((g for g in m_rec.groups() if g), "").strip()
        raw_k = re.sub(r"\s+(?:kya|tha|thi|hai|was|is|again|please|क्या|था|थी|है)$", "", raw_k, flags=re.IGNORECASE).strip()
        key = _normalize_key(raw_k)
        skip_keys = {
            "name", "age", "time", "date", "battery", "mood", "plan", "agenda",
            "ram", "cpu", "gpu", "disk", "storage", "laptop", "charge", "internet", "wifi",
            "naam", "नाम",
        }
        if key and key not in skip_keys and len(key) >= 2:
            return StructuredMemoryIntent(kind="recall_memory", key=key, confidence=0.9, source_lang=src_lang)

    # 4. Explicit save (English SVO + Unicode Hindi/Hinglish SOV with multi-word value support!)
    if "?" in txt or low.startswith(("remember what", "remember which", "remember who", "remember how", "remember when", "remember where")):
        return StructuredMemoryIntent(kind="none", source_lang=src_lang)

    # 4a. English SVO: "remember that my X is Y", "save my X: Y", "note down X = Y"
    m_en = re.match(
        rf"^\s*(?:please\s+)?(?:remember|note(?:\s+down)?|save|store|keep\s+in\s+mind)\s+"
        rf"(?:that\s+)?(?:my\s+|the\s+)?({_KEY_CLASS}?)\s+(?:is|=|:)\s*([^.!?\n।]+)[.!?।]*$",
        txt,
        re.IGNORECASE,
    )
    if m_en:
        key = _normalize_key(m_en.group(1))
        val = m_en.group(2).strip(" .!?।\"'")
        if key and val:
            return StructuredMemoryIntent(
                kind="save_memory", key=key, value=val,
                entity_type=_infer_entity_type(key, val), confidence=0.94, source_lang=src_lang,
            )

    # 4b. Unicode Hindi/Hinglish SOV:
    #     "Yaad rakh mera fictional robot tag NOVA-409 hai."
    #     "Yaad rakh mera favourite song Tum Hi Ho hai."
    #     "याद रख मेरा पसंदीदा गाना तुम ही हो है।"
    m_hi = re.match(
        r"^\s*(?:please\s+)?(?:yaad\s+rakh(?:na|o|iye)?|note\s+kar(?:\s+le|\s+lo|\s+lena)?|save\s+kar(?:\s+le|\s+lo|\s+lena)?|याद\s+रख(?:ना|ो|िए)?)\s+"
        r"(?:ki\s+|ke\s+|कि\s+)?(?:mera|meri|mere|my|मेरा|मेरी|मेरे)?\s*(.+?)\s+(?:hai|h|है)\s*[.!?।]*$",
        txt,
        re.IGNORECASE,
    )
    if m_hi:
        body = m_hi.group(1).strip(" .!?।\"'")
        m_del = re.match(r"^(.+?)\s*(?::|=|\bis\b)\s*(.+)$", body, re.IGNORECASE)
        if m_del:
            raw_k, val = m_del.group(1).strip(), m_del.group(2).strip()
        else:
            parts = body.split()
            if len(parts) >= 2:
                # Preserve known multi-word values when the key head matches common noun slots
                key_heads = {"song", "gaana", "gana", "movie", "film", "city", "shehar", "project", "game", "book", "kitab", "food", "khana", "dish", "name", "naam", "college", "school", "company", "गाना", "फिल्म", "शहर", "किताब", "खाना", "नाम"}
                split_idx = None
                for idx, tok in enumerate(parts[:-1]):
                    if tok.lower().strip(",:;") in key_heads:
                        split_idx = idx + 1
                        break
                if split_idx is not None:
                    raw_k = " ".join(parts[:split_idx])
                    val = " ".join(parts[split_idx:])
                elif re.search(r"[\d_-]|[A-Z]{2,}", parts[-1]) or len(parts) <= 3:
                    raw_k = " ".join(parts[:-1])
                    val = parts[-1]
                else:
                    raw_k = " ".join(parts[:-2])
                    val = " ".join(parts[-2:])
            else:
                raw_k, val = "", ""
        key = _normalize_key(raw_k)
        val = val.strip(" .!?।\"'")
        if key and val:
            return StructuredMemoryIntent(
                kind="save_memory", key=key, value=val,
                entity_type=_infer_entity_type(key, val), confidence=0.92, source_lang=src_lang,
            )

    return StructuredMemoryIntent(kind="none", source_lang=src_lang)


@dataclass(frozen=True)
class MemoryRecallResult:
    key: str
    value: str
    confidence: float
    match_mode: str  # "exact_key" | "normalized_substring" | "token_overlap" | "ambiguous" | "none"
    ambiguous_candidates: tuple[str, ...] = ()


def recall_structured_memory_detailed(
    query_key: str,
    verified_memories: list[dict[str, Any]],
    info_map: dict[str, Any] | None = None,
    *,
    min_score: float = 0.5,
    ambiguity_margin: float = 0.12,
) -> MemoryRecallResult:
    """Bounded semantic + exact-key memory retrieval with explicit ambiguity detection.

    Priority:
      1. Exact normalized key match (`score = 1.0`, always unambiguous).
      2. Token-overlap F1 / normalized substring (`score >= min_score`).
      3. If two distinct candidate keys are within `ambiguity_margin`, return
         `match_mode="ambiguous"` with competing keys so the caller clarifies instead of guessing!
    """
    q_norm = _normalize_key(query_key).replace("_", "")
    if not q_norm:
        return MemoryRecallResult("", "", 0.0, "none")
    q_toks = _content_tokens((query_key or "").replace("_", " "))

    candidates: list[tuple[str, str]] = []
    seen_k: set[str] = set()
    for item in verified_memories or []:
        mk = str(item.get("mem_key") or "").strip()
        mv = str(item.get("mem_value") or "").strip()
        if mk and mv and mk.lower() not in seen_k:
            candidates.append((mk, mv))
            seen_k.add(mk.lower())
    for mk, mv in (info_map or {}).items():
        mks = str(mk).strip()
        mvs = str(mv).strip()
        if mks and mvs and mks.lower() not in seen_k:
            candidates.append((mks, mvs))
            seen_k.add(mks.lower())

    scored: list[tuple[float, str, str, str]] = []
    for mk, mv in candidates:
        mk_norm = _normalize_key(mk).replace("_", "")
        if mk_norm == q_norm:
            return MemoryRecallResult(mk, mv, 1.0, "exact_key")
        score = 0.0
        mode = "none"
        if len(q_norm) >= 5 and (q_norm in mk_norm or mk_norm in q_norm):
            score = 0.75
            mode = "normalized_substring"
        if q_toks:
            m_toks = _content_tokens(mk.replace("_", " "))
            if m_toks:
                inter = len(q_toks & m_toks)
                if inter > 0:
                    f1 = (2.0 * inter) / (len(q_toks) + len(m_toks))
                    if f1 > score:
                        score = round(f1, 3)
                        mode = "token_overlap"
        if score >= min_score:
            scored.append((score, mk, mv, mode))

    if not scored:
        return MemoryRecallResult("", "", 0.0, "none")

    scored.sort(key=lambda item: (-item[0], item[1].lower()))
    top_score, top_k, top_v, top_mode = scored[0]
    if len(scored) >= 2 and (top_score - scored[1][0]) < ambiguity_margin:
        competing = tuple(k for s, k, _, _ in scored[:4] if (top_score - s) < ambiguity_margin)
        return MemoryRecallResult("", "", top_score, "ambiguous", competing)
    return MemoryRecallResult(top_k, top_v, top_score, top_mode)


def recall_structured_memory(
    query_key: str,
    verified_memories: list[dict[str, Any]],
    info_map: dict[str, Any] | None = None,
    *,
    min_score: float = 0.5,
) -> tuple[str, str, float, str]:
    """Backward-compatible wrapper returning `(key, value, confidence, match_mode)`."""
    res = recall_structured_memory_detailed(query_key, verified_memories, info_map, min_score=min_score)
    return res.key, res.value, res.confidence, res.match_mode


def verify_memory_persisted(memory_mgr: Any, key: str, expected_value: str) -> bool:
    """Verify SQLite persistence directly by re-reading the stored key (never guess!)."""
    if not key:
        return False
    norm_exp = (expected_value or "").strip()
    try:
        for item in memory_mgr.list_memories(verified_only=True):
            if str(item.get("mem_key") or "").strip().lower() == key.strip().lower():
                if str(item.get("mem_value") or "").strip() == norm_exp:
                    return True
    except Exception:
        pass
    try:
        info = memory_mgr.get_all_info()
        for mk, mv in info.items():
            if str(mk).strip().lower() == key.strip().lower() and str(mv).strip() == norm_exp:
                return True
    except Exception:
        pass
    return False


def localize_deterministic_reply(
    task: str,
    message: str,
    data: dict[str, Any] | None,
    lang: str,
) -> str:
    """Render deterministic system/date/desktop tool results naturally in Hinglish, Hindi, or English."""
    lp = (lang or "auto").lower()
    d = data or {}

    if task in {"date_time", "get_datetime", "tell_time", "tell_date"}:
        now = datetime.now()
        wd = now.strftime("%A")
        mo = now.strftime("%B")
        day = now.strftime("%d")
        yr = now.strftime("%Y")
        tm = now.strftime("%I:%M %p").lstrip("0")
        if lp == "hinglish":
            return f"Abhi {tm} baj rahe hain, aur aaj {wd}, {day} {mo} {yr} hai."
        if lp == "hi":
            wd_hi = _WEEKDAYS_HI.get(wd, wd)
            mo_hi = _MONTHS_HI.get(mo, mo)
            return f"अभी {tm} बजे हैं, और आज {wd_hi}, {day} {mo_hi} {yr} है।"
        return f"Current date and time: {wd}, {day} {mo} {yr} - {tm}."

    if task == "system_status" and lp in {"hinglish", "hi"} and isinstance(d, dict):
        loc_parts: list[str] = []
        if "battery" in d and "percent" in (d["battery"] or {}):
            b = d["battery"]
            if lp == "hinglish":
                plug = "charging/AC par hai" if b.get("plugged_in") else "battery par chal raha hai"
                loc_parts.append(f"Battery {b['percent']}% hai ({plug}).")
            else:
                plug = "चार्ज हो रहा है" if b.get("plugged_in") else "बैटरी पर है"
                loc_parts.append(f"बैटरी {b['percent']}% है ({plug})।")
        if "ram" in d and "percent" in (d["ram"] or {}):
            rm = d["ram"]
            if lp == "hinglish":
                loc_parts.append(f"RAM {rm['used_gb']}/{rm['total_gb']} GB use ho rahi hai ({rm['percent']}%, {rm['free_gb']} GB free).")
            else:
                loc_parts.append(f"RAM {rm['used_gb']}/{rm['total_gb']} GB उपयोग में है ({rm['percent']}%, {rm['free_gb']} GB खाली)।")
        if "cpu_percent" in d and isinstance(d["cpu_percent"], (int, float)):
            loc_parts.append(f"CPU load {d['cpu_percent']}% hai." if lp == "hinglish" else f"CPU उपयोग {d['cpu_percent']}% है।")
        if "gpu" in d and "percent" in (d["gpu"] or {}):
            g = d["gpu"]
            loc_parts.append(
                f"GPU ({g['name']}) {g['percent']}% use ho raha hai ({g['vram_used_mb']}/{g['vram_total_mb']} MiB VRAM)."
                if lp == "hinglish"
                else f"GPU {g['percent']}% उपयोग में है।"
            )
        if "disk" in d and "free_gb" in (d["disk"] or {}):
            dk = d["disk"]
            loc_parts.append(
                f"Storage mein {dk['free_gb']} GB free hai ({dk['total_gb']} GB total, {dk['used_percent']}% used)."
                if lp == "hinglish"
                else f"स्टोरेज में {dk['free_gb']} GB खाली है।"
            )
        if "network" in d:
            n = d["network"]
            loc_parts.append(
                ("Internet connected hai." if n.get("connected") else "Internet offline hai.")
                if lp == "hinglish"
                else (f"इंटरनेट {'कनेक्टेड' if n.get('connected') else 'ऑफ़लाइन'} है।")
            )
        if "active_app" in d and "process" in (d["active_app"] or {}):
            a = d["active_app"]
            loc_parts.append(
                f"Abhi active app: {a['process']} — {a['title']}"
                if lp == "hinglish"
                else f"अभी सक्रिय ऐप: {a['process']} — {a['title']}"
            )
        if loc_parts:
            return " ".join(loc_parts)

    return message
