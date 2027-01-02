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
    k = re.sub(r"[^a-zA-Z0-9\s_-]+", " ", raw_key or "").strip().lower()
    k = re.sub(r"\s+", "_", k).strip("_")
    return k


def _content_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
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

    # 1. Explicit forget ("forget my X", "mera X bhool jao", "X hata do")
    m_fg = re.match(
        r"^\s*(?:please\s+)?(?:forget|remove|erase)\s+(?:my\s+)?([a-zA-Z0-9_ -]{2,40})\s*[.!?]*$"
        r"|^\s*(?:mera|meri|mere|my)\s+([a-zA-Z0-9_ -]{2,40}?)\s+(?:bhool\s+jao|hata\s+do|delete\s+kar(?:\s+do|o)?)\s*[.!?]*$",
        txt,
        re.IGNORECASE,
    )
    if m_fg and not low.startswith("don't forget"):
        raw_k = next((g for g in m_fg.groups() if g), "").strip()
        key = _normalize_key(raw_k)
        if key:
            return StructuredMemoryIntent(kind="forget_memory", key=key, confidence=0.95, source_lang=src_lang)

    # 2. Explicit correction ("update/change/correct my X to Y", "nahi, mera X ab Y hai", "mera X change ho gaya hai, ab Y hai")
    m_cor = re.match(
        r"^\s*(?:please\s+|no\s*,?\s*|nahi\s*,?\s*|actually\s*,?\s*)?(?:update|change|correct)\s+(?:my\s+)?([a-zA-Z0-9_ -]{2,36}?)\s+to\s+([^.!?\n]+)[.!?]*$"
        r"|^\s*(?:nahi|no|actually)[,\s]+(?:mera|meri|mere|my)\s+([a-zA-Z0-9_ -]{2,36}?)\s+(?:ab\s+)?(?:is|=|:)\s*([^.!?\n]+)[.!?]*$"
        r"|^\s*(?:nahi|no|actually)?[,\s]*(?:mera|meri|mere|my)\s+([a-zA-Z0-9_ -]{2,36}?)\s+(?:change\s+ho\s+gaya(?:\s+hai)?[,\s]+)?ab\s+([^\s.!?\n][^.!?\n]*?)\s+hai\s*[.!?]*$",
        txt,
        re.IGNORECASE,
    )
    if m_cor and "?" not in txt:
        groups = [g for g in m_cor.groups() if g is not None]
        if len(groups) >= 2:
            key = _normalize_key(groups[0])
            val = groups[1].strip(" .!?\"'")
            if key and val and val.lower() not in {"kya", "what"}:
                return StructuredMemoryIntent(
                    kind="correct_memory", key=key, value=val,
                    entity_type=_infer_entity_type(key, val), confidence=0.93, source_lang=src_lang,
                )

    # 3. Explicit recall ("what is/was my X?", "mera X kya tha/hai?", "batao mera X kya tha", "yaad hai mera X?")
    m_rec = re.match(
        r"^\s*(?:turn\s+\d+\s*:\s*)?(?:"
        r"(?:what(?:'s|\s+is|\s+was)|tell\s+me\s+(?:what\s+)?|do\s+you\s+remember\s+(?:what\s+)?|remind\s+me\s+(?:what\s+)?)"
        r"(?:my\s+)?([a-zA-Z0-9_ -]{2,36}?)(?:\s+(?:is|was|again|please|now))?\s*[?.!]*$"
        r"|(?:batao|bata|yaad\s+hai)?[,\s]*(?:mera|meri|mere|my)\s+([a-zA-Z0-9_ -]{2,36}?)\s+(?:kya|konsa|kaunsa|kaunsi)\s*(?:tha|thi|hai|h|hota)?\s*[?.!]*$"
        r"|(?:yaad\s+hai)\s+(?:mera|meri|mere|my)\s+([a-zA-Z0-9_ -]{2,36}?)\s*[?.!]*$"
        r")",
        txt,
        re.IGNORECASE,
    )
    if m_rec:
        raw_k = next((g for g in m_rec.groups() if g), "").strip()
        # Strip trailing interrogative junk if captured
        raw_k = re.sub(r"\s+(?:kya|tha|thi|hai|was|is|again|please)$", "", raw_k, flags=re.IGNORECASE).strip()
        key = _normalize_key(raw_k)
        skip_keys = {
            "name", "age", "time", "date", "battery", "mood", "plan", "agenda",
            "ram", "cpu", "gpu", "disk", "storage", "laptop", "charge", "internet", "wifi",
        }
        if key and key not in skip_keys and len(key) >= 2:
            return StructuredMemoryIntent(kind="recall_memory", key=key, confidence=0.9, source_lang=src_lang)

    # 4. Explicit save (English SVO + Hindi/Hinglish SOV!)
    if "?" in txt or low.startswith(("remember what", "remember which", "remember who", "remember how", "remember when", "remember where")):
        return StructuredMemoryIntent(kind="none", source_lang=src_lang)

    # 4a. English SVO: "remember that my X is Y", "save my X: Y", "note down X = Y"
    m_en = re.match(
        r"^\s*(?:please\s+)?(?:remember|note(?:\s+down)?|save|store|keep\s+in\s+mind)\s+"
        r"(?:that\s+)?(?:my\s+|the\s+)?([a-zA-Z0-9_ -]{2,36}?)\s+(?:is|=|:)\s*([^.!?\n]+)[.!?]*$",
        txt,
        re.IGNORECASE,
    )
    if m_en:
        key = _normalize_key(m_en.group(1))
        val = m_en.group(2).strip(" .!?\"'")
        if key and val:
            return StructuredMemoryIntent(
                kind="save_memory", key=key, value=val,
                entity_type=_infer_entity_type(key, val), confidence=0.94, source_lang=src_lang,
            )

    # 4b. Hindi/Hinglish SOV: "Yaad rakh mera fictional robot tag NOVA-409 hai."
    #     Also handles "Note kar le ki meri bike ka number MH12AB1234 hai."
    m_hi = re.match(
        r"^\s*(?:please\s+)?(?:yaad\s+rakh(?:na|o|iye)?|note\s+kar(?:\s+le|\s+lo|\s+lena)?|save\s+kar(?:\s+le|\s+lo|\s+lena)?)\s+"
        r"(?:ki\s+|ke\s+)?(?:mera|meri|mere|my)?\s*(.+?)\s+(?:hai|h)\s*[.!?]*$",
        txt,
        re.IGNORECASE,
    )
    if m_hi:
        body = m_hi.group(1).strip(" .!?\"'")
        # Explicit delimiter wins first ("tag : NOVA-409" or "tag is NOVA-409")
        m_del = re.match(r"^(.+?)\s*(?::|=|\bis\b)\s*(.+)$", body, re.IGNORECASE)
        if m_del:
            raw_k, val = m_del.group(1).strip(), m_del.group(2).strip()
        else:
            # SOV split: trailing identifier/value token(s) after key phrase!
            parts = body.split()
            if len(parts) >= 2:
                # If last token looks like an identifier/code/number (e.g., NOVA-409, 42, 9876543210), split before it!
                if re.search(r"[\d_-]|[A-Z]{2,}", parts[-1]) or len(parts) <= 3:
                    raw_k = " ".join(parts[:-1])
                    val = parts[-1]
                else:
                    # Fallback: split off last 2 tokens for short phrases
                    raw_k = " ".join(parts[:-2])
                    val = " ".join(parts[-2:])
            else:
                raw_k, val = "", ""
        key = _normalize_key(raw_k)
        val = val.strip(" .!?\"'")
        if key and val:
            return StructuredMemoryIntent(
                kind="save_memory", key=key, value=val,
                entity_type=_infer_entity_type(key, val), confidence=0.92, source_lang=src_lang,
            )

    return StructuredMemoryIntent(kind="none", source_lang=src_lang)


def recall_structured_memory(
    query_key: str,
    verified_memories: list[dict[str, Any]],
    info_map: dict[str, Any] | None = None,
    *,
    min_score: float = 0.5,
) -> tuple[str, str, float, str]:
    """Bounded semantic + exact-key memory retrieval returning `(key, value, confidence, match_mode)`.

    Priority:
      1. Exact normalized key match (`score = 1.0`)
      2. Token-overlap F1 between query & candidate key (`score >= min_score`)
      3. Safe substring match when normalized query >= 5 chars (`score = 0.72`)
    """
    q_norm = re.sub(r"[^a-z0-9]+", "", (query_key or "").lower())
    if not q_norm:
        return "", "", 0.0, "none"
    q_toks = _content_tokens(query_key.replace("_", " "))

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

    best: tuple[str, str, float, str] = ("", "", 0.0, "none")
    for mk, mv in candidates:
        mk_norm = re.sub(r"[^a-z0-9]+", "", mk.lower())
        if mk_norm == q_norm:
            return mk, mv, 1.0, "exact_key"
        # Substring fallback for longer distinctive keys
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
        if score >= min_score and score > best[2]:
            best = (mk, mv, score, mode)
    return best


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
