"""Desktop Agent authentication, replay protection, rate limiting, audit log, and emergency stop."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import secrets
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from korusuke.agent.schemas import AgentCommandName, AgentRequest
from korusuke.privacy import redact_secrets

logger = logging.getLogger(__name__)


def default_token_path() -> Path:
    """Store agent auth token strictly OUTSIDE the Git repository."""
    if sys.platform.startswith("win"):
        base = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.getenv("XDG_CONFIG_HOME") or (Path.home() / ".config"))
    return (base / "Korusuke" / "agent_token").resolve()


def load_or_create_token(token_path: Path | None = None) -> tuple[str, Path]:
    """Load existing secret token outside Git, or generate a 32-byte random hex token."""
    path = (token_path or default_token_path()).resolve()
    if path.is_file():
        token = path.read_text(encoding="utf-8").strip()
        if len(token) >= 32:
            return token, path

    path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(32)
    path.write_text(token, encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    logger.info("Generated new Desktop Agent token outside repo at %s", path)
    return token, path


def compute_request_signature(secret_token: str, req: AgentRequest) -> str:
    """Compute HMAC-SHA256 signature over canonical request fields."""
    canonical_args = json.dumps(req.args, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    payload = f"{req.request_id}|{req.nonce}|{req.timestamp:.3f}|{req.command.value}|{canonical_args}"
    return hmac.new(
        secret_token.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


class AgentAuthManager:
    """Verifies HMAC auth, expiry, replay nonces, rate limit, and emergency-stop state."""

    def __init__(
        self,
        secret_token: str,
        max_skew_seconds: float = 60.0,
        rate_limit_per_minute: int = 60,
        nonce_ttl_seconds: float = 180.0,
    ) -> None:
        if len(secret_token) < 16:
            raise ValueError("Agent secret token must be at least 16 characters.")
        self._token = secret_token
        self._max_skew = max(5.0, max_skew_seconds)
        self._rate_limit = max(1, rate_limit_per_minute)
        self._nonce_ttl = max(30.0, nonce_ttl_seconds)

        self._lock = threading.RLock()
        self._seen_nonces: dict[str, float] = {}
        self._seen_ids: dict[str, float] = {}
        self._request_times: deque[float] = deque()
        self._emergency_stopped = False

    @property
    def is_emergency_stopped(self) -> bool:
        with self._lock:
            return self._emergency_stopped

    def engage_emergency_stop(self) -> None:
        with self._lock:
            self._emergency_stopped = True
        logger.warning("Desktop Agent EMERGENCY STOP engaged.")

    def reset_emergency_stop(self) -> None:
        with self._lock:
            self._emergency_stopped = False
        logger.info("Desktop Agent emergency stop cleared.")

    def sign(self, req: AgentRequest) -> AgentRequest:
        req.signature = compute_request_signature(self._token, req)
        return req

    def verify(self, req: AgentRequest, now: float | None = None) -> tuple[bool, str]:
        """Verify HMAC signature, finite timestamp freshness, replay protection, rate limit, and e-stop."""
        ts_now = time.time() if now is None else now
        if not (isinstance(ts_now, (int, float)) and math.isfinite(ts_now)):
            return False, "Non-finite server clock timestamp rejected."
        if not (isinstance(req.timestamp, (int, float)) and math.isfinite(req.timestamp)):
            return False, "Non-finite request timestamp rejected."

        # 1. Constant-time HMAC verification (fail fast on unauthenticated requests).
        expected = compute_request_signature(self._token, req)
        if not req.signature or not hmac.compare_digest(expected, req.signature):
            return False, "Authentication failed: invalid signature."

        # 2. Request expiry window.
        if abs(ts_now - req.timestamp) > self._max_skew:
            return False, "Request expired or clock skew too large."

        with self._lock:
            # 3. Replay protection (unique request_id + nonce within TTL).
            self._prune_locked(ts_now)
            if req.nonce in self._seen_nonces or req.request_id in self._seen_ids:
                return False, "Replay detected: request_id or nonce already used."

            # 4. Sliding-window rate limiting (60s).
            window_start = ts_now - 60.0
            while self._request_times and self._request_times[0] < window_start:
                self._request_times.popleft()
            if len(self._request_times) >= self._rate_limit:
                return False, f"Rate limit exceeded ({self._rate_limit}/min)."

            # 5. Emergency stop blocks all commands except HEALTH and EMERGENCY_STOP.
            if self._emergency_stopped and req.command not in {
                AgentCommandName.HEALTH,
                AgentCommandName.EMERGENCY_STOP,
            }:
                return False, "EMERGENCY_STOP"

            self._seen_nonces[req.nonce] = ts_now + self._nonce_ttl
            self._seen_ids[req.request_id] = ts_now + self._nonce_ttl
            self._request_times.append(ts_now)
            return True, "OK"

    def _prune_locked(self, now: float) -> None:
        expired_nonces = [k for k, exp in self._seen_nonces.items() if exp <= now]
        for k in expired_nonces:
            del self._seen_nonces[k]
        expired_ids = [k for k, exp in self._seen_ids.items() if exp <= now]
        for k in expired_ids:
            del self._seen_ids[k]


class AgentAuditLogger:
    """Append-only JSONL audit log with automatic secret redaction."""

    def __init__(self, log_path: Path | None = None) -> None:
        self.log_path = (log_path or (Path.cwd() / "logs" / "desktop_agent_audit.jsonl")).resolve()
        self._lock = threading.RLock()

    def record(
        self,
        request_id: str,
        command: str,
        ok: bool,
        status: str,
        permission: str,
        message: str,
        args: dict[str, Any] | None = None,
    ) -> None:
        safe_msg, _ = redact_secrets(message[:300])
        safe_args: dict[str, Any] = {}
        for k, v in (args or {}).items():
            if isinstance(v, str):
                clean, _ = redact_secrets(v[:200])
                safe_args[k] = clean
            else:
                safe_args[k] = v

        entry = {
            "ts": round(time.time(), 3),
            "request_id": request_id,
            "command": command,
            "ok": ok,
            "status": status,
            "permission": permission,
            "args": safe_args,
            "message": safe_msg,
        }
        line = json.dumps(entry, ensure_ascii=True)
        with self._lock:
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError as exc:
                logger.warning("Failed writing audit log: %s", exc)


def is_loopback_host(host: str) -> bool:
    return host.strip().lower() in {"127.0.0.1", "localhost", "::1"}
