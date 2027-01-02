"""Phase R19.2 — ExperienceStore Retrieval Benchmark (100, 1,000, and 10,000 records)."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from korusuke.core.experience_store import ExperienceStore
from korusuke.memory import MemoryManager


def main() -> int:
    results = {}
    for count in (100, 1000, 10000):
        with tempfile.TemporaryDirectory() as td:
            mem = MemoryManager(Path(td) / "bench.db")
            try:
                es = ExperienceStore(mem)
                rows_main = []
                rows_fts = []
                ts = "2027-01-02T00:00:00+00:00"
                for i in range(count):
                    eid = f"exp_{i}"
                    intent = f"Open project alpha_{i % 50} and check brave browser status" if i % 7 == 0 else f"Routine task number {i} misc note"
                    rows_main.append((eid, "owner", intent, "{}", "[]", "verified", "", "Prefer brave" if i % 7 == 0 else "", "", 0.85, "bench", 1, ts, "", ""))
                    rows_fts.append((eid, "owner", intent))
                with mem._lock:
                    mem._conn.executemany(
                        "INSERT INTO experience_records VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows_main
                    )
                    if es._fts_enabled:
                        mem._conn.executemany(
                            "INSERT INTO experience_fts(experience_id, session_owner, search_text) VALUES (?,?,?)", rows_fts
                        )
                    mem._conn.commit()
                # Warm + 20 timed queries
                es.retrieve_relevant_experiences("brave browser alpha_1", session_owner="owner", limit=5)
                lats = []
                for q in ("brave browser alpha_7", "project alpha_14", "open brave", "status check") * 5:
                    t0 = time.perf_counter()
                    hits = es.retrieve_relevant_experiences(q, session_owner="owner", limit=5)
                    lats.append((time.perf_counter() - t0) * 1000.0)
                lats.sort()
                results[str(count)] = {
                    "fts_enabled": es._fts_enabled,
                    "p50_ms": round(lats[len(lats) // 2], 2),
                    "p95_ms": round(lats[int(len(lats) * 0.95) - 1], 2),
                    "hits_sample": len(hits),
                }
            finally:
                mem.close()

    out = ROOT / "docs" / "reports" / "r19_2_experience_bench.json"
    out.write_text(json.dumps({"schema": "korusuke_r19_2_experience_bench", "results": results}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
