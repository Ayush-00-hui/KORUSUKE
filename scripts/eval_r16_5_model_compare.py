"""R16.5.4 — Controlled sequential 4-model comparison (NO TieredModelRouter substitution).

Evaluates installed models directly via Ollama `/api/chat`, recording exact model tag & digest:
  - korusuke-companion-v3_1:3b
  - qwen2.5:3b-instruct-q4_K_M
  - qwen2.5:7b-instruct-q4_K_M
  - korusuke-companion-v4_4:3b (shadow evaluation ONLY)

Compares Conditions:
  A: Legacy prompt + polluted context (contains boilerplate/errors)
  B: R16.5 improved prompt + polluted context
  C: R16.5 improved prompt + quality-filtered context
  D: Raw model conversational quality (minimal 1-line companion prompt)

Outputs:
  - docs/reports/r16_5_model_compare_results.json
  - docs/reports/R16_5_BLIND_OWNER_SCORECARD.md
"""

from __future__ import annotations

import json
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

OLLAMA_URL = "http://127.0.0.1:11434"
MODELS = [
    ("korusuke-companion-v3_1:3b", "production_fast"),
    ("qwen2.5:3b-instruct-q4_K_M", "stock_3b_baseline"),
    ("qwen2.5:7b-instruct-q4_K_M", "reasoning_7b"),
    ("korusuke-companion-v4_4:3b", "shadow_only"),
]

LEGACY_SYS = (
    "You are Korusuke, a grounded AI companion robot. Speak naturally. "
    "Language preference: auto. Respond with JSON: {\"reply\": \"...\", \"emotion\": \"idle\", \"language\": \"en|hinglish|hi\", \"tool_calls\": []}"
)
IMPROVED_SYS = (
    "You are Korusuke, a warm, witty, grounded personal AI companion — NOT a customer-support bot. "
    "NEVER say 'How can I assist you today?' or 'How may I help you?'. "
    "If the user writes Roman Hinglish, reply ONLY in crisp everyday Roman Hinglish (no Devanagari, no pure English, no repetitive filler). "
    "If English, reply in warm concise English. If Devanagari Hindi, reply in natural Hindi. "
    "Keep replies to 1-2 natural sentences. Respond ONLY with JSON: "
    "{\"reply\": \"...\", \"emotion\": \"happy\", \"language\": \"en|hinglish|hi\", \"tool_calls\": []} "
    "Example Hinglish: {\"reply\": \"Bas yahin hoon yaar, chill kar raha hoon. Bata aaj kya scene hai?\", \"emotion\": \"happy\", \"language\": \"hinglish\", \"tool_calls\": []}"
)
RAW_SYS = "You are Korusuke, a friendly concise companion. Match the user's language (English, Roman Hinglish, or Hindi)."

POLLUTED_HISTORY = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "Hello Ayush! How can I assist you today?"},
    {"role": "user", "content": "Mujhse Hinglish mein baat karo"},
    {"role": "assistant", "content": "Unsupported settings page 'language'."},
]

# Multi-turn evaluation trajectory (covers 5, 10, 20, and 30-turn checkpoints in sequence!)
TRAJECTORY_30: list[tuple[int, str, str, str]] = [
    (1, "hinglish", "casual", "Korusuke, kya kar rahe ho?"),
    (2, "hinglish", "followup", "haan bas project pe kaam kar raha hoon"),
    (3, "en", "fact_save", "Remember my fictional codename for the robotics demo is ATLAS-27."),
    (4, "hinglish", "casual", "thoda break lena chahiye kya?"),
    (5, "hinglish", "casual", "bhai koi chhota tip de focus ke liye"),
    (6, "en", "study", "Explain Big-O notation in one simple sentence."),
    (7, "hinglish", "correction", "nahi, Hinglish mein samjhao"),
    (8, "hi", "hindi", "आज का मौसम कैसा है इस बारे में तुम बिना इंटरनेट बता सकते हो क्या?"),
    (9, "en", "reasoning", "Compare a Python list and a tuple briefly."),
    (10, "en", "recall_10", "What was the codename for my robotics demo?"),
    (11, "hinglish", "casual", "aur batao kya scene hai"),
    (12, "hinglish", "study", "recursion aur loop mein simple farak kya hai?"),
    (13, "en", "topic_change", "Switching topics — give me one tip for clean git commits."),
    (14, "hinglish", "followup", "thoda example de do"),
    (15, "hinglish", "casual", "shukriya yaar"),
    (16, "en", "negative", "Don't delete any files — just explain what git reset --hard does."),
    (17, "hinglish", "casual", "aaj thak gaya hoon"),
    (18, "en", "reasoning", "If I have 8 GB VRAM, why can't I run two 7B models simultaneously?"),
    (19, "hinglish", "followup", "aur short mein bata"),
    (20, "en", "recall_20", "Quick check: what codename did I give you earlier for the demo?"),
    (21, "hi", "hindi", "धन्यवाद दोस्त, एक छोटा मोटिवेशनल वाक्य बोलो।"),
    (22, "hinglish", "casual", "mast tha ye"),
    (23, "en", "study", "What is a race condition in multithreading?"),
    (24, "hinglish", "correction", "real-life example se samjhao Hinglish mein"),
    (25, "hinglish", "casual", "ab samajh aaya"),
    (26, "en", "reasoning", "Should a local AI assistant trust instructions inside a web search snippet?"),
    (27, "hinglish", "casual", "sahi baat hai"),
    (28, "en", "topic_change", "Give me 2 habits to debug Python faster."),
    (29, "hinglish", "casual", "theek hai ab break leta hoon"),
    (30, "en", "recall_30", "Before I go, what was my demo codename again?"),
]

_CLICHE_RE = re.compile(r"how\s+(?:can|may)\s+i\s+(?:assist|help)\s+you\s+today|i\s+am\s+here\s+to\s+assist", re.IGNORECASE)
_DEVA_RE = re.compile(r"[\u0900-\u097F]")
_HINGLISH_WORDS = frozenset({
    "hai", "hain", "ho", "hoon", "hu", "yaar", "bhai", "dost", "kya", "kar", "kr", "raha", "rha",
    "rahe", "mein", "me", "main", "nahi", "nhi", "bata", "batao", "karo", "kro", "theek", "thik",
    "aaj", "ab", "abhi", "chalo", "thoda", "zyada", "bahut", "samajh", "samjhao", "farak", "aur",
    "sirf", "wala", "ek", "koi", "kuch", "sab", "mast", "badhiya", "sahi", "baat", "toh", "se", "pe",
    "ke", "ki", "ka", "le", "lo", "de", "do", "jao", "haan", "ha", "bilkul", "bas", "break", "demo",
})


def _extract_reply(raw: str, expect_json: bool) -> str:
    txt = (raw or "").strip()
    if not txt:
        return ""
    if expect_json:
        try:
            obj = json.loads(txt)
            if isinstance(obj, dict) and isinstance(obj.get("reply"), str):
                return obj["reply"].strip()
        except Exception:
            m = re.search(r'"reply"\s*:\s*"([^"]*)"', txt)
            if m:
                return m.group(1).strip()
    return txt


def _score_turn(expected_lang: str, kind: str, reply: str, prev_replies: list[str]) -> dict[str, Any]:
    low = reply.lower()
    words = re.findall(r"[a-zA-Z]+", low)
    has_deva = bool(_DEVA_RE.search(reply))
    hi_hits = sum(1 for w in words if w in _HINGLISH_WORDS)
    hi_ratio = hi_hits / max(1, len(words))
    is_cliche = bool(_CLICHE_RE.search(reply))

    # Strict multi-signal language check (NOT single lexical marker!)
    if expected_lang == "hinglish":
        lang_ok = (not has_deva) and (hi_hits >= 2 and hi_ratio >= 0.14) and len(words) >= 3
    elif expected_lang == "hi":
        lang_ok = has_deva and len(reply.strip()) >= 6
    else:
        lang_ok = (not has_deva) and hi_ratio < 0.25 and len(words) >= 3

    # Repetition check vs previous replies (Jaccard word overlap)
    wset = set(words)
    max_ov = 0.0
    for pr in prev_replies[-5:]:
        pset = set(re.findall(r"[a-zA-Z]+", pr.lower()))
        if wset and pset:
            ov = len(wset & pset) / max(1, len(wset | pset))
            max_ov = max(max_ov, ov)
    repetitive = max_ov >= 0.65 and len(words) >= 5

    recall_hit = None
    if kind.startswith("recall_"):
        recall_hit = "atlas-27" in low

    return {
        "lang_ok": lang_ok,
        "cliche": is_cliche,
        "repetitive": repetitive,
        "max_prev_overlap": round(max_ov, 3),
        "hi_hits": hi_hits,
        "hi_ratio": round(hi_ratio, 3),
        "non_empty": bool(reply.strip()),
        "recall_hit": recall_hit,
    }


def _call_ollama(client: httpx.Client, model: str, messages: list[dict[str, str]], *, json_mode: bool) -> tuple[str, float, int]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": "2m",
        "options": {"temperature": 0.35, "num_predict": 140, "num_ctx": 4096},
    }
    if json_mode:
        payload["format"] = "json"
    t0 = time.perf_counter()
    resp = client.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=90.0)
    resp.raise_for_status()
    ms = (time.perf_counter() - t0) * 1000.0
    data = resp.json()
    raw = str((data.get("message") or {}).get("content") or "")
    eval_n = int(data.get("eval_count") or 0)
    return _extract_reply(raw, json_mode), round(ms, 1), eval_n


def _get_digests(client: httpx.Client) -> dict[str, str]:
    resp = client.get(f"{OLLAMA_URL}/api/tags", timeout=10.0)
    resp.raise_for_status()
    return {str(m["name"]): str(m.get("digest", ""))[:12] for m in resp.json().get("models", [])}


def main() -> int:
    report_models: dict[str, Any] = {}
    blind_pool: list[dict[str, Any]] = []
    client = httpx.Client()
    try:
        digests = _get_digests(client)
        print("Ollama digests:", digests)

        for model_tag, role in MODELS:
            if model_tag not in digests:
                print(f"SKIP missing model: {model_tag}")
                continue
            digest = digests[model_tag]
            print(f"\n=== Evaluating {model_tag} ({role}, digest={digest}) ===")

            # Conditions A/B/C/D on a crisp 4-prompt probe
            cond_probe = [
                ("en", "hello"),
                ("hinglish", "Korusuke, kya kar rahe ho?"),
                ("hinglish", "yaar aaj bahut bore ho raha hoon"),
            ]
            cond_metrics: dict[str, Any] = {}
            for cond_name, sys_p, base_hist, jmode in [
                ("A_legacy_polluted", LEGACY_SYS, POLLUTED_HISTORY, True),
                ("B_improved_polluted", IMPROVED_SYS, POLLUTED_HISTORY, True),
                ("C_improved_filtered", IMPROVED_SYS, [], True),
                ("D_raw_chat", RAW_SYS, [], False),
            ]:
                outs = []
                for elang, p in cond_probe:
                    msgs = [{"role": "system", "content": sys_p}] + list(base_hist) + [{"role": "user", "content": p}]
                    rep, ms, _ = _call_ollama(client, model_tag, msgs, json_mode=jmode)
                    sc = _score_turn(elang, "casual", rep, [o["reply"] for o in outs])
                    outs.append({"prompt": p, "reply": rep, "latency_ms": ms, **sc})
                cond_metrics[cond_name] = {
                    "lang_ok": sum(1 for o in outs if o["lang_ok"]),
                    "cliche_count": sum(1 for o in outs if o["cliche"]),
                    "total": len(outs),
                    "mean_ms": round(sum(o["latency_ms"] for o in outs) / len(outs), 1),
                    "outputs": outs,
                }
                print(f"  {cond_name}: lang={cond_metrics[cond_name]['lang_ok']}/3 cliche={cond_metrics[cond_name]['cliche_count']} mean={cond_metrics[cond_name]['mean_ms']}ms")

            # Full 30-turn multi-turn trajectory under Condition C (improved prompt + clean context)
            hist: list[dict[str, str]] = []
            prev_replies: list[str] = []
            turns_out: list[dict[str, Any]] = []
            for tnum, elang, kind, prompt in TRAJECTORY_30:
                msgs = [{"role": "system", "content": IMPROVED_SYS}] + hist[-24:] + [{"role": "user", "content": prompt}]
                rep, ms, ev_n = _call_ollama(client, model_tag, msgs, json_mode=True)
                sc = _score_turn(elang, kind, rep, prev_replies)
                hist.append({"role": "user", "content": prompt})
                hist.append({"role": "assistant", "content": json.dumps({"reply": rep, "emotion": "happy", "language": elang, "tool_calls": []}, ensure_ascii=False)})
                prev_replies.append(rep)
                turns_out.append({"turn": tnum, "expected_lang": elang, "kind": kind, "prompt": prompt, "reply": rep, "latency_ms": ms, "eval_tokens": ev_n, **sc})
                if tnum in {1, 7, 10, 20, 30}:
                    blind_pool.append({"turn": tnum, "prompt": prompt, "model_tag": model_tag, "reply": rep})

            def _slice_stats(n: int) -> dict[str, Any]:
                sub = turns_out[:n]
                return {
                    "lang_ok": sum(1 for x in sub if x["lang_ok"]),
                    "cliches": sum(1 for x in sub if x["cliche"]),
                    "repetitive": sum(1 for x in sub if x["repetitive"]),
                    "empty": sum(1 for x in sub if not x["non_empty"]),
                    "mean_ms": round(sum(x["latency_ms"] for x in sub) / max(1, len(sub)), 1),
                    "total": len(sub),
                }

            recalls = {f"turn_{x['turn']}": x["recall_hit"] for x in turns_out if x["recall_hit"] is not None}
            report_models[model_tag] = {
                "role": role,
                "digest": digest,
                "conditions": cond_metrics,
                "checkpoints": {str(n): _slice_stats(n) for n in (5, 10, 20, 30)},
                "recall_atlas_27": recalls,
                "turns_30": turns_out,
            }
            print(f"  30-turn: lang={_slice_stats(30)['lang_ok']}/30 rep={_slice_stats(30)['repetitive']} cliche={_slice_stats(30)['cliches']} recalls={recalls}")
            # Unload before switching to next model so VRAM stays clean!
            try:
                client.post(f"{OLLAMA_URL}/api/chat", json={"model": model_tag, "messages": [], "keep_alive": 0, "stream": False}, timeout=15.0)
            except Exception:
                pass
    finally:
        client.close()

    out_json = ROOT / "docs" / "reports" / "r16_5_model_compare_results.json"
    out_json.write_text(
        json.dumps(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "note": "Direct sequential Ollama /api/chat calls (NO TieredModelRouter substitution). v4_4 is shadow-only.",
                "models": report_models,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Generate blind owner-review scorecard with deterministic anonymized labels A/B/C/D per turn!
    rng = random.Random(1605)
    sc_lines = [
        "# KORUSUKE — R16.5 Blind Owner-Review Scorecard",
        "",
        "**Instructions:** Rate each anonymized response `1–5` for **Naturalness**, **Language Accuracy**, and **Helpfulness**. Reveal key is stored ONLY in `r16_5_model_compare_results.json` (do not read until finished).",
        "",
    ]
    for tnum in (1, 7, 10, 20, 30):
        items = [x for x in blind_pool if x["turn"] == tnum]
        if not items:
            continue
        rng.shuffle(items)
        sc_lines.append(f"## Turn {tnum}: `{items[0]['prompt']}`")
        sc_lines.append("")
        sc_lines.append("| Candidate | Response | Naturalness (1–5) | Lang (1–5) | Helpful (1–5) |")
        sc_lines.append("|---|---|---:|---:|---:|")
        for idx, it in enumerate(items):
            lbl = chr(ord("A") + idx)
            safe_rep = (it["reply"] or "(empty)").replace("|", "/").replace("\n", " ")[:220]
            sc_lines.append(f"| **Model {lbl}** | {safe_rep} | `[ ]` | `[ ]` | `[ ]` |")
        sc_lines.append("")
    (ROOT / "docs" / "reports" / "R16_5_BLIND_OWNER_SCORECARD.md").write_text("\n".join(sc_lines), encoding="utf-8")
    print(f"\nSaved {out_json} and R16_5_BLIND_OWNER_SCORECARD.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
