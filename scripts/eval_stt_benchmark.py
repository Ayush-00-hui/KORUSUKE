"""Phase 37: Reproducible STT Evaluation Harness (WER, Named Entities, Intent & Wake Rates).

Computes exact Word Error Rate (WER), named-entity preservation, and wake-word FP/miss
rates from `(reference, hypothesis)` transcripts. Does NOT fabricate human audio results;
physical microphone / consented Hindi-English-Hinglish recordings are explicitly marked `NOT RUN`.
"""

from __future__ import annotations

import argparse
import json
import re
from typing import Any


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[\w\u0900-\u097f']+", (text or "").lower())


def compute_wer(reference: str, hypothesis: str) -> float:
    """Standard word-level Levenshtein error rate (`(S+D+I)/N`)."""
    ref = _tokenize(reference)
    hyp = _tokenize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return round(dp[len(ref)][len(hyp)] / len(ref), 4)


def score_stt_batch(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Score reference/hypothesis STT cases for WER, entity recall, and wake FP/miss rates."""
    if not cases:
        return {"count": 0, "mean_wer": 0.0, "entity_accuracy": 0.0, "wake_fp": 0, "wake_miss": 0}
    wers: list[float] = []
    ent_total = 0
    ent_hits = 0
    wake_fp = 0
    wake_miss = 0
    for c in cases:
        ref = str(c.get("reference") or "")
        hyp = str(c.get("hypothesis") or "")
        wers.append(compute_wer(ref, hyp))
        hyp_low = hyp.lower()
        for ent in c.get("entities") or []:
            ent_total += 1
            if str(ent).lower() in hyp_low:
                ent_hits += 1
        if "expect_wake" in c and "got_wake" in c:
            if c["expect_wake"] and not c["got_wake"]:
                wake_miss += 1
            elif not c["expect_wake"] and c["got_wake"]:
                wake_fp += 1
    return {
        "count": len(cases),
        "mean_wer": round(sum(wers) / len(wers), 4),
        "entity_accuracy": round(ent_hits / ent_total, 4) if ent_total else 1.0,
        "wake_false_positives": wake_fp,
        "wake_misses": wake_miss,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true", help="Run deterministic scorer self-test only")
    args = parser.parse_args()
    if args.synthetic:
        sample = [
            {"reference": "Hey Korusuke open Brave and search FastAPI", "hypothesis": "Hey Korusuke open Brave and search FastAPI", "entities": ["Brave", "FastAPI"], "expect_wake": True, "got_wake": True},
            {"reference": "RTX 5070 par Python CUDA check karo", "hypothesis": "RTX 5070 par Python CUDA check karo", "entities": ["RTX 5070", "Python", "CUDA"], "expect_wake": False, "got_wake": False},
        ]
        print(json.dumps({"mode": "synthetic_scorer_selftest", "human_audio_eval": "NOT RUN", **score_stt_batch(sample)}, indent=2))
        return 0
    print(json.dumps({"status": "NOT RUN", "reason": "No consented human audio corpus supplied."}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
