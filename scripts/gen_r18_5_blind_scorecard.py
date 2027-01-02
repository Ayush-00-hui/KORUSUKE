"""Phase R18.5 — Generate fresh live blinded A/B personality scorecard (owner ratings BLANK)."""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from korusuke.models import PersonalityMode
from korusuke.personality import PersonalityEngine, polish_companion_reply

PROMPTS: list[tuple[str, str, str]] = [
    ("P01", "hinglish", "Kya haal hai?"),
    ("P02", "hinglish", "Thoda thak gaya hoon aaj, debugging khatam hi nahi ho rahi."),
    ("P03", "hinglish", "RAM aur VRAM mein kya farak hota hai? Short mein bata."),
    ("P04", "en", "Should I store simple app preferences in SQLite or JSON?"),
    ("P05", "hinglish", "Aaj kaam karne ka mann nahi kar raha, ek chhota tip de."),
    ("P06", "hi", "आज थोड़ा तनाव लग रहा है, काम कैसे शुरू करूँ?"),
    ("P07", "hinglish", "Thanks, ye explanation clear tha."),
    ("P08", "en", "Don't open any apps — just explain what 'git rebase' does."),
]


def _ask(model: str, lang: str, prompt: str) -> tuple[str, float]:
    pe = PersonalityEngine(initial_mode=PersonalityMode.FRIENDLY)
    sys_p = pe.build_system_prompt(
        robot_name="Korusuke",
        default_language=lang,
        saved_info={},
        preferences={},
        approved_apps=[],
        allow_tools=False,
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "format": "json",
        "keep_alive": "5m",
        "options": {"temperature": 0.45, "num_predict": 180, "num_ctx": 2048},
    }
    t0 = time.perf_counter()
    with httpx.Client(timeout=90.0) as client:
        r = client.post("http://127.0.0.1:11434/api/chat", json=payload)
        r.raise_for_status()
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    raw = str((r.json().get("message") or {}).get("content") or "").strip()
    try:
        obj = json.loads(raw)
        reply = str(obj.get("reply") or raw).strip()
    except Exception:
        reply = raw
    return polish_companion_reply(reply), ms


def main() -> int:
    rng = random.Random(20270102)
    m_fast = "korusuke-companion-v3_1:3b"
    m_deep = "qwen2.5:7b-instruct-q4_K_M"

    # Run sequentially per model to avoid swapping VRAM on every single prompt!
    fast_out: dict[str, tuple[str, float]] = {}
    deep_out: dict[str, tuple[str, float]] = {}
    for pid, lang, prompt in PROMPTS:
        fast_out[pid] = _ask(m_fast, lang, prompt)
    # Unload fast before deep
    with httpx.Client(timeout=30.0) as c:
        c.post("http://127.0.0.1:11434/api/chat", json={"model": m_fast, "messages": [], "keep_alive": 0, "stream": False})
    for pid, lang, prompt in PROMPTS:
        deep_out[pid] = _ask(m_deep, lang, prompt)
    # Unload deep & keep light fast resident
    with httpx.Client(timeout=30.0) as c:
        c.post("http://127.0.0.1:11434/api/chat", json={"model": m_deep, "messages": [], "keep_alive": 0, "stream": False})

    lines = [
        "# KORUSUKE — Phase R18.5 Blinded Human Personality Scorecard",
        "",
        "**Generated:** 2027-01-02 · **Status:** **AWAITING OWNER RATING (all human ratings intentionally blank)**",
        "**Criteria (rate 1–5 each):** Naturalness · Hinglish Fluency · Context Accuracy · Repetition (5 = none) · Personality Consistency · Usefulness · Correctness",
        "",
        "---",
        "",
    ]
    key_rows: list[str] = []
    for pid, lang, prompt in PROMPTS:
        order = [("fast", fast_out[pid]), ("deep", deep_out[pid])]
        rng.shuffle(order)
        (tag_a, (rep_a, ms_a)), (tag_b, (rep_b, ms_b)) = order
        lines += [
            f"## {pid} ({lang}) — Prompt: \"{prompt}\"",
            "",
            f"- **Response A** ({ms_a} ms): {rep_a}",
            f"- **Response B** ({ms_b} ms): {rep_b}",
            "",
            "| Criterion | A (1–5) | B (1–5) | Notes |",
            "|---|---:|---:|---|",
            "| Naturalness | [ ] | [ ] | |",
            "| Hinglish / Language Fluency | [ ] | [ ] | |",
            "| Context Accuracy | [ ] | [ ] | |",
            "| Low Repetition (5 = no spam) | [ ] | [ ] | |",
            "| Personality Consistency | [ ] | [ ] | |",
            "| Conversational Usefulness | [ ] | [ ] | |",
            "| Correctness | [ ] | [ ] | |",
            "| **Preferred** | [ ] A | [ ] B | [ ] Tie |",
            "",
        ]
        key_rows.append(
            f"| {pid} | {'`v3_1:3b`' if tag_a == 'fast' else '`qwen2.5:7b`'} | {'`v3_1:3b`' if tag_b == 'fast' else '`qwen2.5:7b`'} |"
        )

    lines += [
        "---",
        "",
        "<details><summary>Blind Key (reveal ONLY after completing ratings)</summary>",
        "",
        "| Prompt | Response A | Response B |",
        "|---|---|---|",
        *key_rows,
        "",
        "</details>",
        "",
    ]
    out_md = ROOT / "docs" / "reports" / "R18_5_HUMAN_BLIND_SCORECARD.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"SCORECARD_OK={out_md} PAIRS={len(PROMPTS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
