"""Lightweight deterministic Roman Hinglish -> Devanagari normalizer.

Purpose:
  Chatterbox Multilingual has no native Roman Hinglish `language_id`.
  Batch 2 showed Devanagari transliteration (`lang_id="hi"`) eliminated
  token/alignment repetition warnings on the tested subset.

Design rules:
  - Pure Devanagari or pure English text passes through UNTOUCHED.
  - Preserves technical tokens, acronyms, model names, numbers, and app names
    (e.g., `RTX 5070`, `Python`, `CUDA`, `VS Code`, `Brave`, `Chrome`, `Spotify`).
  - Zero external APIs, zero LLM calls, 100% deterministic.
  - Always record BOTH original input text and transformed output separately.
"""

from __future__ import annotations

import re

# High-confidence Roman Hindi vocabulary -> Devanagari mapping (lowercase lookup)
_HINGLISH_LEXICON: dict[str, str] = {
    # Greetings / particles / discourse markers
    "namaste": "नमस्ते",
    "namaskar": "नमस्कार",
    "arey": "अरे",
    "arre": "अरे",
    "wah": "वाह",
    "waah": "वाह",
    "yaar": "यार",
    "bhai": "भाई",
    "bhaiya": "भैया",
    "didi": "दीदी",
    "dost": "दोस्त",
    "hehe": "हेहे",
    "haan": "हाँ",
    "han": "हाँ",
    "nahi": "नहीं",
    "nahin": "नहीं",
    "na": "ना",
    "toh": "तो",
    "to": "तो",
    "bhi": "भी",
    "hi": "ही",
    "ji": "जी",
    "achha": "अच्छा",
    "accha": "अच्छा",
    "theek": "ठीक",
    "thik": "ठीक",
    "chalo": "चलो",
    "shukriya": "शुक्रिया",
    "dhanyawad": "धन्यवाद",
    "dhanyavaad": "धन्यवाद",
    "arrey": "अरे",
    # Pronouns & demonstratives
    "main": "मैं",
    "mein": "में",
    "mai": "मैं",
    "hum": "हम",
    "ham": "हम",
    "tum": "तुम",
    "tumse": "तुमसे",
    "tumhare": "तुम्हारे",
    "tumhari": "तुम्हारी",
    "tumhara": "तुम्हारा",
    "aap": "आप",
    "aapka": "आपका",
    "aapki": "आपकी",
    "aapke": "आपके",
    "aapko": "आपको",
    "mera": "मेरा",
    "meri": "मेरी",
    "mere": "मेरे",
    "mujhe": "मुझे",
    "mujhse": "मुझसे",
    "mujhko": "मुझको",
    "yeh": "यह",
    "ye": "ये",
    "woh": "वो",
    "wo": "वो",
    "iska": "इसका",
    "iski": "इसकी",
    "iske": "इसके",
    "isko": "इसको",
    "uska": "उसका",
    "uski": "उसकी",
    "uske": "उसके",
    "usko": "उसको",
    "koi": "कोई",
    "kuch": "कुछ",
    "sab": "सब",
    "apna": "अपना",
    "apni": "अपनी",
    "apne": "अपने",
    # Postpositions / conjunctions / question words
    "ka": "का",
    "ki": "की",
    "ke": "के",
    "ko": "को",
    "se": "से",
    "par": "पर",
    "pe": "पे",
    "tak": "तक",
    "aur": "और",
    "ya": "या",
    "lekin": "लेकिन",
    "magar": "मगर",
    "kyunki": "क्योंकि",
    "kya": "क्या",
    "kyun": "क्यों",
    "kyu": "क्यों",
    "kaise": "कैसे",
    "kaisa": "कैसा",
    "kaisi": "कैसी",
    "kab": "कब",
    "kahan": "कहाँ",
    "kaha": "कहा",
    "kaun": "कौन",
    "kitna": "कितना",
    "kitni": "कितनी",
    "kitne": "कितने",
    # Common verbs & auxiliaries
    "hai": "है",
    "hain": "हैं",
    "ho": "हो",
    "hoon": "हूँ",
    "hun": "हूँ",
    "tha": "था",
    "thi": "थी",
    "the": "थे",
    "raha": "रहा",
    "rahi": "रही",
    "rahe": "रहे",
    "kar": "कर",
    "karo": "करो",
    "karna": "करना",
    "karni": "करनी",
    "karne": "करने",
    "karenge": "करेंगे",
    "karega": "करेगा",
    "karegi": "करेगी",
    "karunga": "करूँगा",
    "karta": "करता",
    "karti": "करती",
    "karte": "करते",
    "kiya": "किया",
    "liya": "लिया",
    "diya": "दिया",
    "gaya": "गया",
    "gayi": "गयी",
    "gaye": "गये",
    "aaya": "आया",
    "aayi": "आयी",
    "aaye": "आये",
    "hua": "हुआ",
    "hui": "हुई",
    "hue": "हुए",
    "nikla": "निकला",
    "nikli": "निकली",
    "milega": "मिलेगा",
    "bata": "बता",
    "batao": "बताओ",
    "banao": "बनाओ",
    "banane": "बनाने",
    "khol": "खोल",
    "kholo": "खोलो",
    "band": "बंद",
    "bajao": "बजाओ",
    "sunao": "सुनाओ",
    "suno": "सुनो",
    "dekho": "देखो",
    "dhundhte": "ढूँढते",
    "dhundo": "ढूँढो",
    "samajh": "समझ",
    "samjha": "समझा",
    "samjhe": "समझे",
    "padh": "पढ़",
    "likh": "लिख",
    "ruko": "रुको",
    "ruk": "रुक",
    "chal": "चल",
    "chala": "चला",
    "chalao": "चलाओ",
    "aaj": "आज",
    "kal": "कल",
    "abhi": "अभी",
    "ab": "अब",
    "phir": "फिर",
    "fir": "फिर",
    "baad": "बाद",
    "pehle": "पहले",
    "subah": "सुबह",
    "shaam": "शाम",
    "raat": "रात",
    "din": "दिन",
    "waqt": "वक्त",
    "kaam": "काम",
    "baat": "बात",
    "kamaal": "कमाल",
    "kamal": "कमाल",
    "bahut": "बहुत",
    "bohot": "बहुत",
    "zyada": "ज़्यादा",
    "jada": "ज़्यादा",
    "thoda": "थोड़ा",
    "thodi": "थोड़ी",
    "thode": "थोड़े",
    "dheere": "धीरे",
    "jaldi": "जल्दी",
    "naya": "नया",
    "nayi": "नयी",
    "naye": "नये",
    "purana": "पुराना",
    "bada": "बड़ा",
    "chhota": "छोटा",
    "chota": "छोटा",
    "sabse": "सबसे",
    "mazedaar": "मज़ेदार",
    "badhiya": "बढ़िया",
    "mast": "मस्त",
    "zaroor": "ज़रूर",
    "bilkul": "बिल्कुल",
    "shayad": "शायद",
    "ek": "एक",
    "do": "दो",
    "teen": "तीन",
    "char": "चार",
    "paanch": "पाँच",
    "ayush": "आयुष",
    "korusuke": "कोरूसुके",
    "solve": "सॉल्व",
    "problem": "प्रॉब्लम",
    "setup": "सेटअप",
    "check": "चेक",
    "smart": "स्मार्ट",
    "minute": "मिनट",
}

# Distinct Hindi markers (excludes ambiguous English words like 'hi', 'do', 'to', 'main', 'is', 'he', 'are')
_HINGLISH_MARKERS = {
    "arey", "arre", "wah", "waah", "yaar", "bhai", "bhaiya", "didi", "nahi", "nahin",
    "toh", "hai", "hain", "hoon", "hun", "aaj", "kal", "kya", "kyun", "kyu", "kaise",
    "kaam", "baat", "gaya", "gayi", "gaye", "aaya", "aayi", "aaye", "karo", "kar",
    "karna", "karenge", "kholo", "band", "suno", "sunao", "batao", "bata", "dheere",
    "zyada", "bahut", "bohot", "raat", "subah", "phir", "fir", "mujhe", "aap", "aapka",
    "aapki", "aapke", "aapko", "mera", "meri", "mere", "tum", "tumse", "samajh",
    "kamaal", "kamal", "nikla", "bhi", "aur", "tha", "thi", "the", "raha", "rahi",
    "rahe", "liya", "diya", "chalo", "achha", "accha", "theek", "thik", "namaste",
    "hehe", "dhundhte", "jaldi", "banao", "banane", "hum", "ham", "ka", "ki", "ke",
    "ko", "se", "mein", "pe", "yeh", "ye", "woh", "wo", "iska", "iski", "iske",
    "isko", "uska", "uski", "uske", "usko", "koi", "kuch", "sab",
}

_PROTECTED_TOKENS = {
    "rtx", "cpu", "gpu", "ram", "vram", "cuda", "api", "llm", "tts", "stt", "usb", "ai",
    "python", "ollama", "qwen", "brave", "chrome", "spotify", "youtube", "whatsapp",
    "vscode", "discord", "steam", "windows", "linux", "github", "git", "onnx", "pytorch",
    "indra", "dbms", "html", "css", "json", "yaml", "http", "localhost", "ok", "wifi",
    "fastapi", "sqlite", "webgl", "docker", "whisper", "kokoro", "piper", "chatterbox",
    "raspberry", "gpio", "hdmi", "ssd", "nvme", "fps", "pdf", "csv", "sql", "rag",
    "bm25", "lora", "qlora", "bf16", "gguf", "buddy",
}

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_WORD_RE = re.compile(r"[A-Za-z]+|\d+|[^\w\s]+|\s+")


def contains_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text))


def is_likely_roman_hinglish(text: str) -> bool:
    """Return True if Latin text contains at least 2 distinct Roman Hindi marker words."""
    if not text or contains_devanagari(text):
        return False
    words = [m.group(0).lower() for m in re.finditer(r"[A-Za-z]+", text)]
    hits = {w for w in words if w in _HINGLISH_MARKERS}
    return len(hits) >= 2


def normalize_hinglish_to_devanagari(text: str, *, force: bool = False) -> tuple[str, bool, int]:
    """Convert Roman Hinglish words to Devanagari while preserving English tech tokens.

    Returns `(normalized_text, was_transformed, converted_word_count)`.
    """
    if not text or contains_devanagari(text):
        return text, False, 0
    if not force and not is_likely_roman_hinglish(text):
        return text, False, 0

    parts: list[str] = []
    converted = 0
    for m in _WORD_RE.finditer(text):
        tok = m.group(0)
        low = tok.lower()
        # Preserve protected tech words, ALL-CAPS acronyms (>=2 chars), and numbers
        if low in _PROTECTED_TOKENS or (tok.isalpha() and len(tok) >= 2 and tok.isupper()) or tok.isdigit():
            parts.append(tok)
            continue
        if low in _HINGLISH_LEXICON:
            parts.append(_HINGLISH_LEXICON[low])
            converted += 1
        else:
            parts.append(tok)

    out = "".join(parts)
    if converted == 0:
        return text, False, 0
    return out, True, converted
