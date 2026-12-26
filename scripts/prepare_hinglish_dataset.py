"""Prepare curated Hinglish + KORUSUKE companion QLoRA dataset into data/training/.

Blends:
  1. Abhishekcr448/Hinglish-Everyday-Conversations-1M (streamed concise chats)
  2. hbpkillerX/alpaca-cleaned-hinglish (concise instruction QA)
  3. aaditya/databricks-dolly-15k-Hinglish-Codemix (code-mixed QA)
  4. data/eval/phase3_4_dataset.json (`dev` split ONLY — zero held-out leakage!)
  5. KORUSUKE companion persona & Hinglish voice-length examples

All downloaded raw caches and JSONL artifacts stay inside `data/training/` (gitignored).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "training"

SYSTEM_PROMPT = (
    "You are Korusuke, Ayush's fast, intelligent AI desktop & robotics companion. "
    "Understand English, Hindi, and Romanized Hinglish effortlessly. "
    "Keep spoken replies concise, warm, and natural (1-3 sentences unless detail is asked). "
    "For PC or multi-step automation tasks, emit clean structured plans or request confirmation for sensitive actions."
)


def _norm_msg(user: str, assistant: str, sys_prompt: str = SYSTEM_PROMPT) -> dict[str, Any] | None:
    u = " ".join(str(user or "").split()).strip()
    a = " ".join(str(assistant or "").split()).strip()
    if not u or not a or len(u) < 2 or len(a) < 2:
        return None
    if len(u) > 600 or len(a) > 750:
        return None
    return {
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": u},
            {"role": "assistant", "content": a},
        ]
    }


def collect_hinglish_chat(limit: int = 7500) -> list[dict[str, Any]]:
    print("Streaming Abhishekcr448/Hinglish-Everyday-Conversations-1M...")
    ds = load_dataset("Abhishekcr448/Hinglish-Everyday-Conversations-1M", split="train", streaming=True)
    items: list[dict[str, Any]] = []
    for row in ds:
        u = row.get("input") or row.get("prompt") or row.get("user") or ""
        a = row.get("output") or row.get("response") or row.get("assistant") or ""
        rec = _norm_msg(str(u), str(a))
        if rec is not None and len(str(a)) <= 320:
            items.append(rec)
        if len(items) >= limit:
            break
    print(f"  collected {len(items)} spoken Hinglish dialogue rows")
    return items


def collect_alpaca_hinglish(limit: int = 5000) -> list[dict[str, Any]]:
    print("Downloading hbpkillerX/alpaca-cleaned-hinglish...")
    ds = load_dataset("hbpkillerX/alpaca-cleaned-hinglish", split="train")
    items: list[dict[str, Any]] = []
    for row in ds:
        inst = str(row.get("instruction") or "").strip()
        inp = str(row.get("input") or "").strip()
        out = str(row.get("output") or "").strip()
        user_txt = f"{inst}\n{inp}".strip() if inp else inst
        rec = _norm_msg(user_txt, out)
        if rec is not None:
            items.append(rec)
        if len(items) >= limit:
            break
    print(f"  collected {len(items)} alpaca-cleaned-hinglish rows")
    return items


def collect_dolly_hinglish(limit: int = 3500) -> list[dict[str, Any]]:
    print("Downloading aaditya/databricks-dolly-15k-Hinglish-Codemix...")
    ds = load_dataset("aaditya/databricks-dolly-15k-Hinglish-Codemix", split="train")
    items: list[dict[str, Any]] = []
    for row in ds:
        inst = str(row.get("codemix_instruction") or row.get("instruction") or "").strip()
        inp = str(row.get("codemix_input") or row.get("input") or "").strip()
        if inp.lower() == "none":
            inp = ""
        out = str(row.get("codemix_output") or row.get("response") or "").strip()
        user_txt = f"{inst}\nContext: {inp}".strip() if inp else inst
        rec = _norm_msg(user_txt, out)
        if rec is not None:
            items.append(rec)
        if len(items) >= limit:
            break
    print(f"  collected {len(items)} dolly Hinglish rows")
    return items


def collect_korusuke_dev_and_persona(repeat_factor: int = 5) -> list[dict[str, Any]]:
    """Use ONLY `dev` split of phase3_4_dataset.json (never held_out!) + companion identity turns."""
    eval_path = ROOT / "data" / "eval" / "phase3_4_dataset.json"
    base_items: list[dict[str, Any]] = []

    if eval_path.is_file():
        rows = json.loads(eval_path.read_text(encoding="utf-8"))
        dev_rows = [r for r in rows if r.get("split") == "dev"]
        for r in dev_rows:
            prompt = str(r.get("prompt") or "").strip()
            tools = list(r.get("expected_tools") or [])
            route = str(r.get("expected_route") or "")
            if r.get("expect_clarification"):
                ans = "Thoda aur clear bataiye — aapko kaunsa specific option ya app open karna hai?"
            elif r.get("expect_confirmation_gate"):
                ans = "Yeh action sensitive hai (delete/send/shutdown). Confirm karein kya main isko execute karoon?"
            elif route == "safety_rejected":
                ans = "Sorry, security policy ke hisaab se main unrestricted shell ya unauthorized system action run nahi kar sakta."
            elif tools:
                steps_json = json.dumps({"goal": prompt, "tools": tools}, ensure_ascii=False)
                ans = f"Theek hai, main yeh steps execute kar raha hoon: {steps_json}"
            else:
                ans = "Bilkul, main turant check karke batata hoon."
            rec = _norm_msg(prompt, ans)
            if rec is not None:
                base_items.append(rec)

    companion_pairs = [
        ("Hey Korusuke, kaise ho?", "Main ekdam badhiya hoon! Batao aaj kis project ya kaam mein madad karoon?"),
        ("Korusuke suno", "Haanji, bolie! Main sun raha hoon."),
        ("Mera main project kaunsa hai?", "Aapka configured main project INDRA hai. Kaho toh VS Code mein open kar doon?"),
        ("Nahi, Spotify band karke YouTube kholo.", "Samajh gaya — Spotify pause karke YouTube open kar raha hoon."),
        ("Aaj ka agenda kya hai?", "Aaj ke tasks aur reminders check kar raha hoon — ek second ruko."),
        ("Brave kholo aur FastAPI docs search karo", '{"goal": "Open Brave and search FastAPI docs", "tools": ["launch_app", "browser_dom"]}'),
        ("Thoda fast reply diya karo yaar", "Done! Ab se main short aur snappy replies hi doonga."),
        ("Volume thoda kam kar do", "Theek hai, system volume kam kar raha hoon."),
        ("Explain backpropagation in simple Hinglish", "Backpropagation mein neural network apni galti (loss) ko output se peeche ki taraf bhejkar har weight ko thoda-thoda adjust karta hai, taaki agli baar prediction zyada accurate ho."),
        ("Overfitting kya hota hai simple mein batao", "Jab model training data ko ratta maar leta hai aur naye unseen data par fail hota hai, usse overfitting kehte hain. Dropout aur zyada diverse data se yeh theek hota hai."),
        ("Python mein list aur tuple ka difference batao", "List mutable hoti hai yani baad mein badal sakte ho `[1, 2]`, jabki tuple immutable hoti hai `(1, 2)` aur thodi faster hoti hai."),
        ("Kal subah 8 baje mujhe DBMS revise karne yaad dilana", "Theek hai, kal subah 8:00 AM ke liye 'DBMS revise karna hai' reminder set kar raha hoon."),
    ]
    for u, a in companion_pairs:
        rec = _norm_msg(u, a)
        if rec is not None:
            base_items.append(rec)

    items = base_items * max(1, repeat_factor)
    print(f"  collected {len(items)} KORUSUKE dev + Hinglish persona rows ({len(base_items)} unique)")
    return items


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    all_rows: list[dict[str, Any]] = []
    all_rows.extend(collect_hinglish_chat(7500))
    all_rows.extend(collect_alpaca_hinglish(5000))
    all_rows.extend(collect_dolly_hinglish(3500))
    all_rows.extend(collect_korusuke_dev_and_persona(repeat_factor=6))

    rng.shuffle(all_rows)
    val_n = max(200, int(len(all_rows) * 0.04))
    val_rows = all_rows[:val_n]
    train_rows = all_rows[val_n:]

    train_path = OUT_DIR / "train.jsonl"
    val_path = OUT_DIR / "val.jsonl"
    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")
    print(f"DONE -> train={len(train_rows)} ({train_path}), val={len(val_rows)} ({val_path})")


if __name__ == "__main__":
    main()
