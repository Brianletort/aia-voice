"""Obsidian / Markdown Context Compiler MCP Server (`vault-context-mcp`).

Exposes low-latency, pre-compiled working-set tools (`context_today_brief`,
`context_last_meeting`, `context_upcoming_meeting`, `context_commitments`,
`context_search`, `context_capture_note`) over Streamable HTTP (`/mcp`).
"""
from __future__ import annotations

import hmac
import ipaddress
import os
import pathlib
import sys
from typing import Any, Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from compiler import DeviceTrust, Sensitivity, VaultContextCompiler  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
VAULT_PATH = pathlib.Path(os.environ.get("VAULT_PATH", str(REPO_ROOT / "sample-vault")))
USER_DISPLAY_NAME = os.environ.get("USER_DISPLAY_NAME", "me")
MCP_TOKEN = os.environ.get("VAULT_MCP_TOKEN", "").strip()
ALLOW_LAN_CLIENTS = os.environ.get("ALLOW_LAN_CLIENTS", "false").strip().lower() in ("1", "true", "yes")

COMPILER = VaultContextCompiler(VAULT_PATH, user_name=USER_DISPLAY_NAME)

mcp = FastMCP(
    "vault-context",
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


@mcp.tool()
def context_today_brief(
    date_iso: str = "",
    device_trust: Literal["private", "shared"] = "private",
) -> dict[str, Any]:
    """Return a pre-compiled working-set brief for today: meeting count, meetings list, recent notes, and top open commitments."""
    return COMPILER.compile_today_brief(today_iso=date_iso.strip() or None, device_trust=device_trust)


@mcp.tool()
def context_last_meeting(
    device_trust: Literal["private", "shared"] = "private",
    max_chars: int = 3200,
) -> dict[str, Any]:
    """Load the most recent meeting or wearable transcript, attendees, headings, and action items for conversational debrief."""
    return COMPILER.compile_last_meeting(device_trust=device_trust, max_chars=max(400, min(max_chars, 12000)))


@mcp.tool()
def context_upcoming_meeting(
    now_iso: str = "",
    device_trust: Literal["private", "shared"] = "private",
) -> dict[str, Any]:
    """Build a pre-meeting briefing for the next scheduled meeting with attendee and topic history."""
    return COMPILER.compile_upcoming_meeting(now_iso=now_iso.strip() or None, device_trust=device_trust)


@mcp.tool()
def context_commitments(
    direction: Literal["all", "by_me", "to_me"] = "all",
    device_trust: Literal["private", "shared"] = "private",
    limit: int = 12,
) -> dict[str, Any]:
    """Return deduplicated, due-date-ranked open commitments with shared-device sensitivity filtering."""
    return COMPILER.compile_commitments(device_trust=device_trust, direction=direction, limit=max(1, min(limit, 30)))


@mcp.tool()
def context_search(
    query: str,
    device_trust: Literal["private", "shared"] = "private",
    limit: int = 8,
) -> dict[str, Any]:
    """Full-text search across the Markdown / Obsidian vault with automatic sensitivity redaction on shared devices."""
    return COMPILER.search(query=query, device_trust=device_trust, limit=max(1, min(limit, 25)))


@mcp.tool()
def context_capture_note(
    title: str,
    summary: str,
    decisions: list[str] | None = None,
    commitments: list[str] | None = None,
    sensitivity: Sensitivity = "private",
) -> dict[str, Any]:
    """Save a structured Markdown debrief note with decisions and open tasks into `debriefs/`."""
    return COMPILER.capture_debrief_note(
        title=title,
        summary=summary,
        decisions=decisions,
        commitments=commitments,
        sensitivity=sensitivity,
    )


def _is_allowed_peer(host: str) -> bool:
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_loopback or (ip in ipaddress.ip_network("100.64.0.0/10")):
            return True
        if ALLOW_LAN_CLIENTS and ip.is_private:
            return True
        return False
    except ValueError:
        return host in ("localhost", "testclient")


mcp_http_app = mcp.streamable_http_app()
app = FastAPI(title="AIA Vault Context Compiler MCP", lifespan=mcp_http_app.router.lifespan_context)


@app.middleware("http")
async def _auth_middleware(request: Request, call_next):
    client_host = request.client.host if request.client else ""
    if not _is_allowed_peer(client_host):
        return JSONResponse({"detail": "Tailnet, loopback, or permitted LAN peer required"}, status_code=403)
    if request.url.path == "/health":
        return await call_next(request)
    if MCP_TOKEN:
        auth = request.headers.get("authorization", "")
        if not hmac.compare_digest(auth.encode(), f"Bearer {MCP_TOKEN}".encode()):
            return JSONResponse({"detail": "Invalid or missing Bearer token"}, status_code=401)
    return await call_next(request)


@app.get("/health")
async def health() -> dict[str, Any]:
    COMPILER.refresh()
    return {
        "ok": True,
        "service": "vault-context-mcp",
        "vault_path": str(COMPILER.vault_path),
        "indexed_notes": len(COMPILER._notes),
    }


app.mount("/", mcp_http_app)
