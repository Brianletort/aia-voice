"""Governed Host Quick-Actions & Delegation MCP Server (`host-actions-mcp`).

Implements a 3-tier safety model for machine actions initiated by voice:
1. Immediate safe actions: timers, quick Markdown inbox notes, opening allowlisted URLs
2. Tap-to-confirm staged actions (`act_*`): allowlisted OS Shortcuts, calendar `.ics` drafts,
   and unsent message/email drafts (NEVER auto-sent)
3. Blocked: arbitrary shell commands, file deletions, payments/purchases
"""
from __future__ import annotations

import datetime as dt
import hmac
import ipaddress
import os
import pathlib
import platform
import re
import secrets
import subprocess
import time
import urllib.parse
import webbrowser
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
NOTES_DIR = pathlib.Path(os.environ.get("HOST_NOTES_DIR", str(REPO_ROOT / "notes-inbox"))).expanduser().resolve()
MCP_TOKEN = os.environ.get("HOST_ACTIONS_MCP_TOKEN", "").strip()
ALLOW_LAN_CLIENTS = os.environ.get("ALLOW_LAN_CLIENTS", "false").strip().lower() in ("1", "true", "yes")
OPEN_URLS_IN_BROWSER = os.environ.get("HOST_OPEN_BROWSER", "false").strip().lower() in ("1", "true", "yes")

ALLOWLISTED_SHORTCUTS = {
    s.strip()
    for s in os.environ.get("ALLOWLISTED_SHORTCUTS", "Morning Brief,Focus Mode").split(",")
    if s.strip()
}
ALLOWLISTED_URL_DOMAINS = {
    d.strip().lower()
    for d in os.environ.get("ALLOWLISTED_URL_DOMAINS", "github.com,wikipedia.org,news.ycombinator.com").split(",")
    if d.strip()
}

ACTIVE_TIMERS: dict[str, dict[str, Any]] = {}
PENDING_HOST_ACTIONS: dict[str, dict[str, Any]] = {}
PROPOSAL_TTL_SECONDS = 300.0


def _sweep() -> None:
    now = time.time()
    for k in [k for k, v in PENDING_HOST_ACTIONS.items() if now > v["expires_at"]]:
        PENDING_HOST_ACTIONS.pop(k, None)
    for k in [k for k, v in ACTIVE_TIMERS.items() if now > v["ends_at"] + 3600]:
        ACTIVE_TIMERS.pop(k, None)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:50] or "item"


mcp = FastMCP(
    "host-actions",
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


@mcp.tool()
def host_set_timer(duration_seconds: int, label: str = "Timer") -> dict[str, Any]:
    """Start a non-destructive countdown timer (immediate tier)."""
    _sweep()
    dur = max(1, min(int(duration_seconds), 86400))
    tid = f"tmr_{secrets.token_urlsafe(6)}"
    ends_at = time.time() + dur
    ACTIVE_TIMERS[tid] = {"timer_id": tid, "label": label.strip() or "Timer", "duration_seconds": dur, "ends_at": ends_at}
    return {"ok": True, "timer_id": tid, "label": label, "duration_seconds": dur}


@mcp.tool()
def host_list_timers() -> dict[str, Any]:
    """List active countdown timers and remaining seconds."""
    _sweep()
    now = time.time()
    items = [
        {
            "timer_id": v["timer_id"],
            "label": v["label"],
            "remaining_seconds": max(0, int(round(v["ends_at"] - now))),
            "completed": now >= v["ends_at"],
        }
        for v in ACTIVE_TIMERS.values()
    ]
    return {"timers": items}


@mcp.tool()
def host_create_quick_note(title: str, body: str) -> dict[str, Any]:
    """Write a quick Markdown note or reminder into the configured inbox folder (immediate tier)."""
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    target = (NOTES_DIR / f"{ts}-{_slug(title)}.md").resolve()
    if not str(target).startswith(str(NOTES_DIR)):
        raise ValueError("Invalid note path")
    content = f"# {title.strip()}\n\n{body.strip()}\n"
    target.write_text(content, encoding="utf-8")
    return {"ok": True, "path": target.name}


@mcp.tool()
def host_open_url(url: str) -> dict[str, Any]:
    """Validate and open an allowlisted HTTPS URL (headless safe; opens browser only if HOST_OPEN_BROWSER=true)."""
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError("Only valid http/https URLs are permitted.")
    host = parsed.hostname.lower()
    if ALLOWLISTED_URL_DOMAINS and not any(host == d or host.endswith(f".{d}") for d in ALLOWLISTED_URL_DOMAINS):
        raise ValueError(f"Domain '{host}' is not in ALLOWLISTED_URL_DOMAINS.")
    opened = False
    if OPEN_URLS_IN_BROWSER:
        opened = bool(webbrowser.open(url.strip()))
    return {"ok": True, "url": url.strip(), "opened_locally": opened}


@mcp.tool()
def host_propose_shortcut(shortcut_name: str) -> dict[str, Any]:
    """Stage an allowlisted OS Shortcut for tap-to-confirm execution (`act_*`). Never runs arbitrary commands."""
    _sweep()
    clean = shortcut_name.strip()
    if clean not in ALLOWLISTED_SHORTCUTS:
        raise ValueError(f"Shortcut '{clean}' is not in ALLOWLISTED_SHORTCUTS ({sorted(ALLOWLISTED_SHORTCUTS)}).")
    cid = f"act_{secrets.token_urlsafe(10)}"
    label = f"Run Shortcut: {clean}"
    PENDING_HOST_ACTIONS[cid] = {
        "confirm_id": cid,
        "kind": "shortcut",
        "shortcut_name": clean,
        "label": label,
        "expires_at": time.time() + PROPOSAL_TTL_SECONDS,
    }
    return {
        "staged": True,
        "executed": False,
        "confirm_id": cid,
        "label": label,
        "voice_instruction": f'Ask the user to tap Confirm on screen and emit <confirm id="{cid}" label="{label}"/>.',
    }


@mcp.tool()
def host_propose_message_draft(recipient: str, subject: str, body: str) -> dict[str, Any]:
    """Stage an unsent message/email draft for tap-to-confirm saving (never sends automatically)."""
    _sweep()
    cid = f"act_{secrets.token_urlsafe(10)}"
    label = f"Save Draft to {recipient.strip()}: {subject.strip()}"
    PENDING_HOST_ACTIONS[cid] = {
        "confirm_id": cid,
        "kind": "draft",
        "recipient": recipient.strip(),
        "subject": subject.strip(),
        "body": body.strip(),
        "label": label,
        "expires_at": time.time() + PROPOSAL_TTL_SECONDS,
    }
    return {
        "staged": True,
        "executed": False,
        "confirm_id": cid,
        "label": label,
        "voice_instruction": f'Ask the user to tap Confirm to save the draft and emit <confirm id="{cid}" label="{label}"/>.',
    }


def _execute_item(item: dict[str, Any]) -> dict[str, Any]:
    kind = item["kind"]
    if kind == "shortcut":
        if platform.system() == "Darwin":
            subprocess.run(["shortcuts", "run", item["shortcut_name"]], check=True, timeout=30)
            return {"ran_shortcut": item["shortcut_name"]}
        return {"simulated_shortcut": item["shortcut_name"], "note": "Non-macOS host"}
    if kind == "draft":
        drafts_dir = (NOTES_DIR / "drafts").resolve()
        drafts_dir.mkdir(parents=True, exist_ok=True)
        ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        target = drafts_dir / f"{ts}-{_slug(item['subject'])}.md"
        target.write_text(
            f"---\nto: {item['recipient']}\nsubject: {item['subject']}\nstatus: draft_unsent\n---\n\n{item['body']}\n",
            encoding="utf-8",
        )
        return {"draft_path": target.name}
    raise ValueError(f"Unknown action kind: {kind}")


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
app = FastAPI(title="AIA Governed Host Actions MCP", lifespan=mcp_http_app.router.lifespan_context)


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
    _sweep()
    return {"ok": True, "service": "host-actions-mcp", "pending_confirmations": len(PENDING_HOST_ACTIONS)}


@app.get("/pending")
async def list_pending() -> dict[str, Any]:
    _sweep()
    return {"items": list(PENDING_HOST_ACTIONS.values())}


@app.post("/confirm/{confirm_id}")
async def confirm_action(confirm_id: str, decision: str = "approve") -> dict[str, Any]:
    _sweep()
    item = PENDING_HOST_ACTIONS.pop(confirm_id, None)
    if item is None:
        raise HTTPException(status_code=404, detail="Confirmation expired or not found")
    if decision.lower() != "approve":
        return {"ok": True, "executed": False, "cancelled": True, "confirm_id": confirm_id, "label": item["label"]}
    detail = _execute_item(item)
    return {"ok": True, "executed": True, "confirm_id": confirm_id, "label": item["label"], **detail}


app.mount("/", mcp_http_app)
