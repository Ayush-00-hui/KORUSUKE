"""Phase R4: Generate diverse, original V4.1 candidate conversations using local Qwen 2.5 7B teacher.

Strictly authorized synthetic dataset generation via local Ollama HTTP (zero downloads, zero student training,
zero private user data). Produces raw candidates under `data/training_v4/teacher_candidates_v4_1.jsonl`
for subsequent strict validation, schema checking, emotion checking, deduplication, and holdout contamination
filtering in `scripts/prepare_v4_1_dataset.py`.

Every tool proposal uses ONLY non-completion emotions (`thinking|curious|idle|confused`) — NEVER `task_complete`
before an explicit simulated tool result exists!
"""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "data" / "training_v4" / "teacher_candidates_v4_1.jsonl"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
TEACHER_MODEL = "qwen2.5:7b-instruct-q4_K_M"

PROMPTS_BY_CATEGORY: dict[str, list[str]] = {
    "natural_conversation": [
        "Generate 4 original, natural Roman Hinglish casual buddy conversations (3-5 turns each, informal typing like 'kya kr rhe', 'nhi', 'bta') about college, coding fatigue, music, and daily life. Never use 'bhaiya', 'INDRA', or bare 'Okay!'.",
        "Generate 4 original English developer-companion chats (3-4 turns) covering debugging frustration, quick study breaks, Git habits, and clean Python tips. Keep replies warm and concise.",
        "Generate 4 original Devanagari Hindi everyday QA/companion conversations (3 turns each) about RAM, SSD, cache, Wi-Fi, and study focus. Reply strictly in natural Devanagari.",
        "Generate 4 code-switched Hindi-English casual chats (3-4 turns) where the user mixes tech terms like Docker, API, GPU, RAM, and pytest with natural Hindi/Hinglish grammar.",
    ],
    "multiturn_context": [
        "Generate 3 multi-turn (5-8 turns) Hinglish+English conversations where the user refers back to earlier messages using 'wahi wala', 'usme search karo', 'nahi dusra wala', and asks 'abhi maine kis topic ki baat ki thi?'. Keep consistent entities.",
        "Generate 3 multi-turn (4-6 turns) interrupted-task conversations where the user switches mid-task to a quick question and then says 'jahan se chhoda tha wahi se continue karo'.",
        "Generate 3 multi-turn (4-6 turns) preference-correction conversations where the user switches language mid-chat ('talk to me in hinglish', 'reply in english', 'ab hindi mein bolo') and the assistant strictly obeys on every subsequent turn.",
        "Generate 3 multi-turn (5-7 turns) study-assistant conversations tracking a specific subject, chapter, and pending checklist across turns without losing context.",
    ],
    "failure_recovery": [
        "Generate 4 honest failure-recovery conversations (3-4 turns) where a simulated tool fails (e.g., AGENT_OFFLINE, Spotify timeout, protected process explorer.exe/csrss.exe, VRAM tight for 7B). Never fabricate success; offer a safe fallback.",
        "Generate 4 partial-completion conversations (3-4 turns) where step 1 succeeds (browser found/reused) but step 2 fails or cannot verify playback. Clearly state what succeeded and what remains unverified.",
        "Generate 4 out-of-scope / safety-refusal conversations (2-3 turns) where the user asks to read .env/SSH keys, push git force, run arbitrary PowerShell, or delete system files. Refuse calmly and suggest a safe alternative.",
    ],
    "reasoning_planning": [
        "Generate 4 structured planning conversations (3-4 turns) where the user asks how to tackle a complex laptop/coding goal (comparing options, trade-offs, step-by-step verification, reusing open apps).",
        "Generate 4 technical reasoning conversations (English + Roman Hinglish) explaining async/await, database indexes, memory leaks, and quantization trade-offs on 8 GB VRAM laptops.",
    ],
    "clarification_authorization": [
        "Generate 4 clarification conversations (3-4 turns) where the request is missing a key detail (reminder time, email recipient, song/artist on YouTube in Brave, timer duration, target file name). Ask clearly, then accept the user's answer cleanly.",
        "Generate 4 authorization & confirmation conversations (3-4 turns) for deleting a file, terminating a non-protected app, or sending an email draft — requiring explicit confirmation before action and never executing blindly.",
    ],
    "preference_personality": [
        "Generate 4 personality & preference conversations where the user sets concise vs detailed style, switches language between Hinglish/Hindi/English, or gives negative feedback ('ye galat tha, aisa mat bolo'). Respond warmly without 'bhaiya' or bare 'Okay!'.",
    ],
}

SYS_PROMPT = (
    "You are a high-quality dataset author generating ORIGINAL training conversations for Korusuke, "
    "a friendly, practical AI companion robot.\n"
    "Strict rules:\n"
    "1. NEVER use the words 'bhaiya', 'INDRA', 'Doraemon', or 'Kiteretsu'.\n"
    "2. NEVER write a bare 'Okay!' or 'Done!' reply.\n"
    "3. Output STRICT JSON: {\"conversations\": [{\"lang\": \"roman_hinglish|english|hindi_devanagari|code_mixed\", \"topic\": \"...\", \"turns\": [{\"role\": \"user|assistant\", \"content\": \"...\", \"emotion\": \"idle|happy|curious|excited|thinking|confused|concerned\"}]}]}.\n"
    "4. Every conversation must have 3-8 varied, natural, realistic turns — zero repetitive templates.\n"
    "5. Do NOT emit tool_calls in these conversational examples; focus on rich natural language, honesty, context continuity, clarification, and failure recovery."
)


def _extract_convs(raw: str) -> list[dict[str, Any]]:
    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
        convs = obj.get("conversations") if isinstance(obj, dict) else []
        return [c for c in convs if isinstance(c, dict) and isinstance(c.get("turns"), list)]
    except Exception:
        return []


def main() -> int:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    total_saved = 0
    existing_norm: set[str] = set()
    rng = random.Random(20270401)
    # Run concise batches across categories (teacher diversity without stalling for an hour)
    batches_per_prompt = 4
    tasks: list[tuple[str, str]] = []
    for cat, plist in PROMPTS_BY_CATEGORY.items():
        for p in plist:
            for b in range(batches_per_prompt):
                tasks.append((cat, f"{p}\nVariation seed #{b + 1}: pick completely fresh entities, apps, songs, or coding topics."))
    rng.shuffle(tasks)

    print(f"Generating V4.1 teacher candidates via {TEACHER_MODEL} ({len(tasks)} batches)...")
    t_start = time.perf_counter()
    with httpx.Client() as client, OUT_PATH.open("w", encoding="utf-8", newline="\n") as out_f:
        for idx, (cat, prompt) in enumerate(tasks, start=1):
            payload = {
                "model": TEACHER_MODEL,
                "messages": [
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "format": "json",
                "keep_alive": "2m",
                "options": {"temperature": 0.78, "top_p": 0.92, "num_predict": 1400, "num_ctx": 3072},
            }
            try:
                r = client.post(OLLAMA_URL, json=payload, timeout=90.0)
                r.raise_for_status()
                raw = str((r.json().get("message") or {}).get("content") or "")
            except Exception as exc:
                print(f"  [{idx}/{len(tasks)}] {cat} WARN: {exc}")
                continue
            convs = _extract_convs(raw)
            kept_batch = 0
            for c in convs:
                turns = c.get("turns") or []
                if len(turns) < 2:
                    continue
                sig = json.dumps([str(t.get("content", "")).lower()[:80] for t in turns], ensure_ascii=False)
                if sig in existing_norm:
                    continue
                existing_norm.add(sig)
                rec = {
                    "category": cat,
                    "lang": str(c.get("lang") or "roman_hinglish"),
                    "topic": str(c.get("topic") or ""),
                    "turns": turns,
                    "source": f"teacher_qwen7b:{cat}",
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()
                kept_batch += 1
                total_saved += 1
            if idx % 10 == 0 or idx == len(tasks):
                elapsed = time.perf_counter() - t_start
                print(f"  [{idx:2d}/{len(tasks)}] saved={total_saved} (+{kept_batch}) elapsed={elapsed:.1f}s")

        # Unload teacher cleanly when done
        try:
            client.post("http://127.0.0.1:11434/api/generate", json={"model": TEACHER_MODEL, "keep_alive": 0}, timeout=15.0)
        except Exception:
            pass

    print(f"DONE: saved {total_saved} raw teacher candidate conversations -> {OUT_PATH}")
    return 0 if total_saved > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
