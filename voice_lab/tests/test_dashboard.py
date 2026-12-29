"""Functional, security, and validation tests for the local-only Voice Lab dashboard."""

from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

LAB_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_ROOT))

from dashboard import server as dash_server


def _http(base: str, path: str, method: str = "GET", payload: dict | None = None) -> tuple[int, bytes, str]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, resp.read(), resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as err:
        return err.code, err.read(), err.headers.get("Content-Type", "")


@pytest.fixture()
def live_dashboard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Isolate persistent human-evaluation files so tests never inject fake scores into real reports/
    eval_dir = tmp_path / "human_evaluations"
    eval_dir.mkdir()
    monkeypatch.setattr(dash_server, "EVAL_DIR", eval_dir)
    monkeypatch.setattr(dash_server, "SCORECARD_FILE", eval_dir / "scorecard.json")
    monkeypatch.setattr(dash_server, "AB_VOTES_FILE", eval_dir / "ab_votes.jsonl")

    srv = dash_server.create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_dashboard_refuses_public_bind() -> None:
    with pytest.raises(ValueError):
        dash_server.create_server("0.0.0.0", 0)


def test_dashboard_static_health_corpus_and_catalog(live_dashboard: str) -> None:
    code, body, ctype = _http(live_dashboard, "/")
    assert code == 200 and "text/html" in ctype and b"KORUSUKE" in body

    code, _, _ = _http(live_dashboard, "/static/app.js")
    assert code == 200
    code, _, _ = _http(live_dashboard, "/static/styles.css")
    assert code == 200

    code, body, _ = _http(live_dashboard, "/api/health")
    h = json.loads(body)
    assert code == 200 and h["bind_host"] == "127.0.0.1"
    assert h["kokoro"]["supports"]["exaggeration"] is False
    assert h["chatterbox"]["supports"]["speed"] is False

    code, body, _ = _http(live_dashboard, "/api/corpus")
    assert code == 200 and len(json.loads(body)["utterances"]) == 12

    code, body, _ = _http(live_dashboard, "/api/catalog")
    cat = json.loads(body)
    assert code == 200 and isinstance(cat["historical_count"], int)
    if (LAB_ROOT / "samples" / "kokoro_hf_alpha_neutral_hi.wav").is_file():
        assert cat["historical_count"] == 22
        assert "neutral_hi" in cat["paired_by_utterance"]
        assert "happy_hinglish" in cat["hinglish_ablations"]
        assert "neutral_hi" in cat["emotion_group_b"]


def test_dashboard_security_path_traversal_and_invalid_inputs(live_dashboard: str) -> None:
    code, _, _ = _http(live_dashboard, "/api/audio?path=../../README.md")
    assert code == 403
    code, _, _ = _http(live_dashboard, "/api/audio?path=samples/../../README.md")
    assert code == 404
    code, _, _ = _http(live_dashboard, "/static/../engines/base.py")
    assert code == 404

    for bad in [
        {"engine": "invalid", "text": "hi"},
        {"engine": "kokoro", "text": "   "},
        {"engine": "kokoro", "text": "hi", "speed": 9.9},
        {"engine": "chatterbox", "text": "hi", "exaggeration": 5.0},
    ]:
        code, _, _ = _http(live_dashboard, "/api/generate", method="POST", payload=bad)
        assert code == 400

    # Cross-origin browser POST must be rejected with 403
    req = urllib.request.Request(
        live_dashboard + "/api/unload",
        data=b"{}",
        headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req, timeout=10)
    assert exc_info.value.code == 403


def test_dashboard_scorecard_and_ab_vote_validation(live_dashboard: str) -> None:
    # Starts completely blank
    code, body, _ = _http(live_dashboard, "/api/scorecard")
    assert code == 200 and json.loads(body)["entries"] == []

    # Reject invalid scores
    code, _, _ = _http(live_dashboard, "/api/scorecard", method="POST", payload={"candidate": "x", "scores": {"hindi_naturalness": 6}})
    assert code == 400
    code, _, _ = _http(live_dashboard, "/api/scorecard", method="POST", payload={"candidate": "x", "scores": {"hindi_naturalness": "abc"}})
    assert code == 400

    # Accept partial blank entry
    code, body, _ = _http(
        live_dashboard,
        "/api/scorecard",
        method="POST",
        payload={"candidate": "test-profile", "scores": {"hindi_naturalness": 4, "english_naturalness": None}, "notes": "qa"},
    )
    assert code == 200 and json.loads(body)["total_entries"] == 1

    # AB vote validation
    code, _, _ = _http(live_dashboard, "/api/ab-votes", method="POST", payload={"utterance_id": "neutral_hi", "label_a": "A", "label_b": "B", "winner": "Z"})
    assert code == 400
    code, body, _ = _http(live_dashboard, "/api/ab-votes", method="POST", payload={"utterance_id": "neutral_hi", "label_a": "A", "label_b": "B", "winner": "tie", "blind": True})
    assert code == 200 and json.loads(body)["saved"]["winning_label"] == "tie"


@pytest.mark.integration
def test_dashboard_kokoro_generate_and_level_match(live_dashboard: str) -> None:
    code, body, _ = _http(
        live_dashboard,
        "/api/generate",
        method="POST",
        payload={"engine": "kokoro", "voice": "af_heart", "language": "en-us", "text": "Dashboard QA test.", "speed": 1.0},
    )
    assert code == 200
    d = json.loads(body)
    assert d["wav_relpath"].startswith("samples/runs/ui_kokoro_")
    assert d["ttfa_ms"] == "N/A (full-utterance)"
    assert d["is_raw"] is True

    raw_path = LAB_ROOT / d["wav_relpath"]
    assert raw_path.is_file()
    raw_bytes_before = raw_path.read_bytes()

    code, abody, ctype = _http(live_dashboard, f"/api/audio?path={d['wav_relpath']}")
    assert code == 200 and "audio/wav" in ctype and len(abody) > 1000

    # Level-matched copy leaves raw file untouched
    code, lm_body, _ = _http(live_dashboard, "/api/level-match", method="POST", payload={"wav_relpath": d["wav_relpath"], "target_dbfs": -18.0})
    assert code == 200
    lm = json.loads(lm_body)
    assert lm["is_raw"] is False and lm["matched_relpath"].startswith("samples/level_matched/")
    assert raw_path.read_bytes() == raw_bytes_before

    # Clean up temporary QA test WAVs
    lm_path = LAB_ROOT / lm["matched_relpath"]
    if lm_path.is_file():
        lm_path.unlink()
    for p in (raw_path, raw_path.with_suffix(".json")):
        if p.is_file():
            p.unlink()
    if raw_path.parent.is_dir():
        raw_path.parent.rmdir()
