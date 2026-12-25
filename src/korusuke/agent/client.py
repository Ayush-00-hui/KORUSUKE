"""Robot-side authenticated client communicating with the localhost Desktop Agent."""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from korusuke.agent.schemas import (
    AgentCommandName,
    AgentHealthResponse,
    AgentRequest,
    AgentResponse,
)
from korusuke.agent.security import compute_request_signature, load_or_create_token
from korusuke.models import PermissionLevel

logger = logging.getLogger(__name__)


class DesktopAgentClient:
    """Signs requests with HMAC-SHA256 and handles agent disconnects gracefully."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8765",
        secret_token: str | None = None,
        token_path: Path | None = None,
        timeout_seconds: float = 5.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if secret_token is not None:
            self._token = secret_token
        else:
            self._token, _ = load_or_create_token(token_path)
        # Localhost agent traffic must never route through HTTP_PROXY/HTTPS_PROXY env vars.
        self._client = httpx.Client(timeout=timeout_seconds, trust_env=False)
        self._last_health_ok: bool = False
        self._last_emergency_stop: bool = False
        self._last_health_at: float = 0.0

    def status_label(self) -> str:
        if self._last_emergency_stop:
            return "stop"
        return "on" if self._last_health_ok else "off"

    def health(self, force: bool = False) -> AgentHealthResponse | None:
        now = time.monotonic()
        if not force and (now - self._last_health_at) < 2.5:
            return None
        self._last_health_at = now
        try:
            resp = self._client.get(f"{self.base_url}/health")
            if resp.status_code == 200:
                parsed = AgentHealthResponse.model_validate(resp.json())
                self._last_health_ok = True
                self._last_emergency_stop = parsed.emergency_stopped
                return parsed
        except Exception:
            pass
        self._last_health_ok = False
        return None

    def execute(
        self,
        command: AgentCommandName,
        args: dict[str, Any] | None = None,
        source: str = "user",
    ) -> AgentResponse:
        req = AgentRequest(
            request_id=uuid.uuid4().hex,
            nonce=uuid.uuid4().hex,
            timestamp=time.time(),
            command=command,
            args=dict(args or {}),
            source=source,  # type: ignore[arg-type]
        )
        req.signature = compute_request_signature(self._token, req)
        try:
            resp = self._client.post(f"{self.base_url}/v1/command", json=req.model_dump(mode="json"))
            if not resp.content or resp.status_code >= 502:
                raise httpx.ConnectError(f"Empty or gateway response (HTTP {resp.status_code}) from {self.base_url}")
            data = resp.json()
            self._last_health_ok = True
            parsed = AgentResponse.model_validate(data)
            self._last_emergency_stop = parsed.status == "emergency_stopped"
            return parsed
        except httpx.TimeoutException:
            self._last_health_ok = False
            return AgentResponse(
                ok=False,
                request_id=req.request_id,
                command=command.value,
                status="failed",
                permission=PermissionLevel.LOW_RISK,
                message="Desktop Agent timed out responding.",
                error="AGENT_TIMEOUT",
            )
        except (httpx.RequestError, ValueError):
            self._last_health_ok = False
            return AgentResponse(
                ok=False,
                request_id=req.request_id,
                command=command.value,
                status="failed",
                permission=PermissionLevel.LOW_RISK,
                message=f"Desktop Agent is offline ({self.base_url}). Start it with 'python run_agent.py' or '/agent start'.",
                error="AGENT_OFFLINE",
            )
        except Exception as exc:
            return AgentResponse(
                ok=False,
                request_id=req.request_id,
                command=command.value,
                status="failed",
                permission=PermissionLevel.LOW_RISK,
                message=f"Desktop Agent request error: {exc}",
                error=str(exc),
            )

    def emergency_stop(self) -> AgentResponse:
        return self.execute(AgentCommandName.EMERGENCY_STOP)

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
