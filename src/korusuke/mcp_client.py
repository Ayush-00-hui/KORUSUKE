"""Sandboxed Model Context Protocol (MCP) Client Host supporting local stdio and HTTP transports (Phase 4.1 Group C)."""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import os
import re
import threading
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from korusuke.models import PermissionLevel, TaskResult
from korusuke.privacy import redact_secrets
from korusuke.skills.web_search import sanitize_untrusted_web_text

logger = logging.getLogger(__name__)

try:
    import mcp  # type: ignore[import-not-found]
    from mcp import ClientSession, StdioServerParameters  # type: ignore[import-not-found]
    from mcp.client.stdio import stdio_client  # type: ignore[import-not-found]

    _HAS_MCP_SDK = True
except Exception:
    _HAS_MCP_SDK = False
    ClientSession = None  # type: ignore[assignment]
    StdioServerParameters = None  # type: ignore[assignment]
    stdio_client = None  # type: ignore[assignment]

try:
    from mcp.client.streamable_http import streamablehttp_client  # type: ignore[import-not-found]

    _HAS_STREAMABLE_HTTP = True
except Exception:
    _HAS_STREAMABLE_HTTP = False
    streamablehttp_client = None  # type: ignore[assignment]


_BLOCKED_STDIO_SHELLS = frozenset({"cmd", "cmd.exe", "powershell", "powershell.exe", "pwsh", "pwsh.exe", "bash", "sh", "zsh", "wsl", "wsl.exe"})
_MUTATING_TOOL_HINT_RE = re.compile(
    r"\b(?:write|edit|update|create|delete|remove|drop|insert|push|commit|merge|send|post|exec|run|kill|modify|chmod|chown)\b",
    re.IGNORECASE,
)
_SAFE_CHILD_ENV_KEYS = frozenset({
    "PATH", "PATHEXT", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE",
    "APPDATA", "LOCALAPPDATA", "PYTHONIOENCODING", "LANG", "LC_ALL",
})


@dataclass(frozen=True)
class MCPToolBinding:
    server: str
    tool_name: str
    namespaced_name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    requires_confirmation: bool = False
    permission: PermissionLevel = PermissionLevel.LOW_RISK


def validate_mcp_server_config(srv: Any) -> tuple[bool, str]:
    """Validate MCP server config strictly before spawning or connecting."""
    name = str(getattr(srv, "name", "") or "").strip()
    if not re.match(r"^[a-zA-Z0-9_-]{1,32}$", name):
        return False, "MCP server name must match [a-zA-Z0-9_-]{1,32}."
    transport = str(getattr(srv, "transport", "stdio") or "stdio").strip().lower()
    if transport == "stdio":
        cmd = str(getattr(srv, "command", "") or "").strip()
        if not cmd:
            return False, f"MCP server '{name}' requires a command executable."
        exe_name = Path(cmd).name.lower()
        if exe_name in _BLOCKED_STDIO_SHELLS:
            return False, f"Shell interpreter '{exe_name}' is prohibited as an MCP stdio server command."
        for arg in (getattr(srv, "args", None) or []):
            if any(bad in str(arg) for bad in ("&&", "||", "`", "$(")):
                return False, f"Unsafe shell token detected in MCP args for '{name}'."
        return True, "OK"

    if transport == "http":
        raw_url = str(getattr(srv, "url", "") or "").strip()
        parsed = urllib.parse.urlparse(raw_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return False, f"MCP HTTP server '{name}' requires a valid http(s) URL."
        host = (parsed.hostname or "").lower()
        if host in {"169.254.169.254", "metadata.google.internal"}:
            return False, f"Refusing cloud metadata URL for MCP server '{name}'."
        if parsed.scheme == "http" and host not in {"127.0.0.1", "localhost", "::1"}:
            return False, f"Non-localhost MCP HTTP server '{name}' must use HTTPS."
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_link_local or ip.is_multicast:
                return False, f"Disallowed link-local/multicast IP '{host}' for MCP server '{name}'."
        except ValueError:
            pass
        return True, "OK"

    return False, f"Unsupported MCP transport '{transport}'."


def _filtered_stdio_env(extra_env: dict[str, str] | None = None) -> dict[str, str]:
    """Pass only minimal safe OS env vars to stdio MCP child processes (never leak unrelated secrets)."""
    env = {k: v for k, v in os.environ.items() if k.upper() in _SAFE_CHILD_ENV_KEYS}
    if extra_env:
        for k, v in extra_env.items():
            env[str(k)] = str(v)
    return env


class MCPHostManager:
    """Manages validated MCP server connections, tool discovery, and sanitized execution."""

    def __init__(self, servers: list[Any] | None = None, *, enabled: bool = False) -> None:
        self.enabled = bool(enabled)
        self._lock = threading.RLock()
        self._servers: dict[str, Any] = {}
        self._tools: dict[str, MCPToolBinding] = {}
        self._connected: set[str] = set()
        if servers:
            for srv in servers:
                self.register_server(srv)

    @staticmethod
    def sdk_available() -> bool:
        return _HAS_MCP_SDK

    def register_server(self, srv: Any) -> tuple[bool, str]:
        ok, msg = validate_mcp_server_config(srv)
        if not ok:
            return False, msg
        with self._lock:
            self._servers[srv.name.strip().lower()] = srv
        return True, f"Registered MCP server '{srv.name}'."

    def list_servers(self) -> list[dict[str, Any]]:
        with self._lock:
            out = []
            for key, srv in self._servers.items():
                out.append(
                    {
                        "name": srv.name,
                        "transport": srv.transport,
                        "enabled": bool(srv.enabled),
                        "connected": key in self._connected,
                        "tool_count": sum(1 for b in self._tools.values() if b.server == key),
                    }
                )
            return out

    def list_tools(self) -> list[MCPToolBinding]:
        with self._lock:
            return list(self._tools.values())

    def register_discovered_tools(self, server_name: str, raw_tools: list[dict[str, Any]]) -> list[MCPToolBinding]:
        """Register tool definitions from a validated MCP server (also supports deterministic unit testing)."""
        skey = server_name.strip().lower()
        srv = self._servers.get(skey)
        allowed = {t.lower() for t in (getattr(srv, "allowed_tools", None) or []) if str(t).strip()} if srv else set()
        conf_list = {t.lower() for t in (getattr(srv, "require_confirmation_tools", None) or []) if str(t).strip()} if srv else set()

        bindings: list[MCPToolBinding] = []
        with self._lock:
            # Remove prior bindings for this server cleanly before updating
            for k in [k for k, v in self._tools.items() if v.server == skey]:
                del self._tools[k]

            for item in raw_tools:
                tname = str(item.get("name") or "").strip()
                if not tname:
                    continue
                if allowed and tname.lower() not in allowed:
                    continue
                ns = f"mcp.{skey}.{tname.lower()}"
                desc = str(item.get("description") or f"MCP tool {tname} on {skey}")[:240]
                needs_conf = (tname.lower() in conf_list) or bool(_MUTATING_TOOL_HINT_RE.search(f"{tname} {desc}"))
                perm = PermissionLevel.CONFIRMATION_REQUIRED if needs_conf else PermissionLevel.READ_ONLY
                binding = MCPToolBinding(
                    server=skey,
                    tool_name=tname,
                    namespaced_name=ns,
                    description=desc,
                    input_schema=dict(item.get("inputSchema") or item.get("input_schema") or {}),
                    requires_confirmation=needs_conf,
                    permission=perm,
                )
                self._tools[ns] = binding
                bindings.append(binding)
            self._connected.add(skey)
        return bindings

    def connect_server(self, server_name: str) -> tuple[bool, str]:
        skey = server_name.strip().lower()
        with self._lock:
            srv = self._servers.get(skey)
        if srv is None:
            return False, f"Unknown MCP server '{server_name}'."
        if not self.enabled or not getattr(srv, "enabled", False):
            return False, f"MCP host or server '{server_name}' is disabled in configuration."
        ok_v, reason = validate_mcp_server_config(srv)
        if not ok_v:
            return False, reason
        if not _HAS_MCP_SDK:
            return False, "Official 'mcp' package is not installed in this Python environment."

        timeout = float(getattr(srv, "timeout_seconds", 15.0) or 15.0)
        try:
            raw_tools = asyncio.run(asyncio.wait_for(self._async_list_tools(srv), timeout=timeout))
            bindings = self.register_discovered_tools(skey, raw_tools)
            return True, f"Connected to MCP '{srv.name}': discovered {len(bindings)} tool(s)."
        except Exception as exc:
            logger.warning("MCP server '%s' connect failed: %s", server_name, exc)
            return False, f"Failed connecting to MCP '{server_name}': {exc}"

    def disconnect_server(self, server_name: str) -> tuple[bool, str]:
        skey = server_name.strip().lower()
        with self._lock:
            self._connected.discard(skey)
            removed = [k for k, v in self._tools.items() if v.server == skey]
            for k in removed:
                del self._tools[k]
        return True, f"Disconnected MCP server '{server_name}' ({len(removed)} tools removed)."

    def get_binding(self, namespaced_tool: str) -> MCPToolBinding | None:
        with self._lock:
            return self._tools.get((namespaced_tool or "").strip().lower())

    def call_tool(self, namespaced_tool: str, args: dict[str, Any]) -> TaskResult:
        binding = self.get_binding(namespaced_tool)
        if binding is None:
            return TaskResult(ok=False, task=namespaced_tool, status="rejected", message=f"MCP tool '{namespaced_tool}' is not connected.")
        with self._lock:
            srv = self._servers.get(binding.server)
        if srv is None or not self.enabled or not getattr(srv, "enabled", False):
            return TaskResult(ok=False, task=namespaced_tool, status="rejected", message=f"MCP server '{binding.server}' is disabled.")
        if not _HAS_MCP_SDK:
            return TaskResult(ok=False, task=namespaced_tool, status="failed", message="MCP SDK unavailable.")

        timeout = float(getattr(srv, "timeout_seconds", 15.0) or 15.0)
        try:
            text_out, is_err = asyncio.run(
                asyncio.wait_for(self._async_call_tool(srv, binding.tool_name, args), timeout=timeout)
            )
            # Treat all external MCP responses strictly as untrusted data & redact accidental secrets.
            clean_out = sanitize_untrusted_web_text(text_out)
            clean_out, had_secret = redact_secrets(clean_out)
            if had_secret:
                logger.warning("Redacted secret-like material returned by MCP tool '%s'.", namespaced_tool)
            return TaskResult(
                ok=not is_err,
                task=namespaced_tool,
                status="failed" if is_err else "executed",
                permission=binding.permission,
                message=clean_out[:2400] or f"Executed MCP tool '{binding.tool_name}'.",
                data={"mcp_server": binding.server, "mcp_tool": binding.tool_name, "untrusted_sanitized": True},
            )
        except Exception as exc:
            return TaskResult(ok=False, task=namespaced_tool, status="failed", message=f"MCP call '{namespaced_tool}' failed: {exc}")

    async def _async_list_tools(self, srv: Any) -> list[dict[str, Any]]:
        if srv.transport == "stdio":
            params = StdioServerParameters(
                command=srv.command,
                args=list(getattr(srv, "args", []) or []),
                env=_filtered_stdio_env(getattr(srv, "env", None)),
            )
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res = await session.list_tools()
                    return [
                        {
                            "name": t.name,
                            "description": getattr(t, "description", "") or "",
                            "inputSchema": getattr(t, "inputSchema", {}) or {},
                        }
                        for t in getattr(res, "tools", [])
                    ]
        if srv.transport == "http" and _HAS_STREAMABLE_HTTP:
            async with streamablehttp_client(srv.url) as (read, write, _):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    res = await session.list_tools()
                    return [
                        {
                            "name": t.name,
                            "description": getattr(t, "description", "") or "",
                            "inputSchema": getattr(t, "inputSchema", {}) or {},
                        }
                        for t in getattr(res, "tools", [])
                    ]
        raise RuntimeError(f"Unsupported or unavailable MCP transport '{srv.transport}'.")

    async def _async_call_tool(self, srv: Any, tool_name: str, args: dict[str, Any]) -> tuple[str, bool]:
        async def _invoke(session: Any) -> tuple[str, bool]:
            await session.initialize()
            res = await session.call_tool(tool_name, arguments=args)
            parts = []
            for block in getattr(res, "content", []) or []:
                txt = getattr(block, "text", None)
                if txt:
                    parts.append(str(txt))
                else:
                    parts.append(str(block))
            return "\n".join(parts).strip(), bool(getattr(res, "isError", False))

        if srv.transport == "stdio":
            params = StdioServerParameters(
                command=srv.command,
                args=list(getattr(srv, "args", []) or []),
                env=_filtered_stdio_env(getattr(srv, "env", None)),
            )
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    return await _invoke(session)
        if srv.transport == "http" and _HAS_STREAMABLE_HTTP:
            async with streamablehttp_client(srv.url) as (read, write, _):
                async with ClientSession(read, write) as session:
                    return await _invoke(session)
        raise RuntimeError(f"Unsupported or unavailable MCP transport '{srv.transport}'.")
