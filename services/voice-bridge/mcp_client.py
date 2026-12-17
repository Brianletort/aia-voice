"""Pluggable Streamable-HTTP MCP Tool Registry (`mcp_client.py`).

Connects `voice-bridge` directly to any combination of local or remote MCP servers
(`vault-context-mcp`, `homeassistant-mcp`, `host-actions-mcp`, or third-party Obsidian
/ search / context MCP servers) when using OpenAI-compatible or Anthropic models directly.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import re
from typing import Any

import httpx

log = logging.getLogger("aia-mcp-client")
_SSE_DATA_RE = re.compile(r"^data:\s*(\{.*\})\s*$", re.MULTILINE)


@dataclasses.dataclass
class MCPServerSpec:
    name: str
    url: str
    token: str = ""


@dataclasses.dataclass
class MCPToolBinding:
    public_name: str
    server: MCPServerSpec
    remote_name: str
    description: str
    input_schema: dict[str, Any]


def load_mcp_specs_from_env() -> list[MCPServerSpec]:
    specs: list[MCPServerSpec] = []
    vault_url = os.environ.get("VAULT_MCP_URL", "").strip()
    if vault_url:
        specs.append(MCPServerSpec("vault", vault_url, os.environ.get("VAULT_MCP_TOKEN", "").strip()))
    ha_url = os.environ.get("HA_MCP_URL", "").strip()
    if ha_url:
        specs.append(MCPServerSpec("homeassistant", ha_url, os.environ.get("HOMEASSISTANT_MCP_TOKEN", "").strip()))
    act_url = os.environ.get("HOST_ACTIONS_MCP_URL", "").strip()
    if act_url:
        specs.append(MCPServerSpec("host", act_url, os.environ.get("HOST_ACTIONS_MCP_TOKEN", "").strip()))

    extra_raw = os.environ.get("EXTRA_MCP_SERVERS", "").strip()
    if extra_raw:
        try:
            extra_list = json.loads(extra_raw)
            if isinstance(extra_list, list):
                for entry in extra_list:
                    if isinstance(entry, dict) and entry.get("name") and entry.get("url"):
                        specs.append(
                            MCPServerSpec(
                                name=str(entry["name"]),
                                url=str(entry["url"]),
                                token=str(entry.get("token") or ""),
                            )
                        )
        except ValueError:
            log.warning("Invalid JSON in EXTRA_MCP_SERVERS; ignoring.")
    return specs


def _parse_rpc_body(text: str) -> dict[str, Any]:
    m = _SSE_DATA_RE.search(text)
    if m:
        return json.loads(m.group(1))
    return json.loads(text)


class RemoteMCPRegistry:
    """Discovers and invokes tools across multiple Streamable-HTTP MCP servers."""

    def __init__(self, specs: list[MCPServerSpec] | None = None) -> None:
        self.specs = specs if specs is not None else load_mcp_specs_from_env()
        self.tools: dict[str, MCPToolBinding] = {}
        self._sessions: dict[str, str] = {}

    def _headers(self, spec: MCPServerSpec, sid: str | None = None) -> dict[str, str]:
        h = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        if spec.token:
            h["Authorization"] = f"Bearer {spec.token}"
        if sid:
            h["mcp-session-id"] = sid
        return h

    async def discover(self, client: httpx.AsyncClient | None = None) -> int:
        own_client = client is None
        http = client or httpx.AsyncClient(timeout=8.0)
        try:
            self.tools.clear()
            for spec in self.specs:
                try:
                    r_init = await http.post(
                        spec.url,
                        headers=self._headers(spec),
                        json={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {
                                "protocolVersion": "2025-03-26",
                                "capabilities": {},
                                "clientInfo": {"name": "aia-voice-bridge", "version": "0.1.0"},
                            },
                        },
                    )
                    r_init.raise_for_status()
                    sid = r_init.headers.get("mcp-session-id")
                    if sid:
                        self._sessions[spec.name] = sid
                        await http.post(
                            spec.url,
                            headers=self._headers(spec, sid),
                            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                        )
                    r_list = await http.post(
                        spec.url,
                        headers=self._headers(spec, sid),
                        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                    )
                    r_list.raise_for_status()
                    payload = _parse_rpc_body(r_list.text)
                    for t in (payload.get("result") or {}).get("tools", []):
                        rname = str(t["name"])
                        pub = rname if rname not in self.tools else f"{spec.name}__{rname}"
                        self.tools[pub] = MCPToolBinding(
                            public_name=pub,
                            server=spec,
                            remote_name=rname,
                            description=str(t.get("description") or ""),
                            input_schema=t.get("inputSchema") or {"type": "object", "properties": {}},
                        )
                except Exception as exc:
                    log.warning("MCP discovery skipped for %s (%s): %s", spec.name, spec.url, exc)
            return len(self.tools)
        finally:
            if own_client:
                await http.aclose()

    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": b.public_name,
                    "description": b.description[:1024],
                    "parameters": b.input_schema,
                },
            }
            for b in self.tools.values()
        ]

    def anthropic_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": b.public_name,
                "description": b.description[:1024],
                "input_schema": b.input_schema,
            }
            for b in self.tools.values()
        ]

    async def call_tool(self, public_name: str, arguments: dict[str, Any], client: httpx.AsyncClient) -> str:
        binding = self.tools.get(public_name)
        if binding is None:
            return json.dumps({"error": f"Unknown tool '{public_name}'"})
        sid = self._sessions.get(binding.server.name)
        r = await client.post(
            binding.server.url,
            headers=self._headers(binding.server, sid),
            json={
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": binding.remote_name, "arguments": arguments},
            },
            timeout=25.0,
        )
        r.raise_for_status()
        payload = _parse_rpc_body(r.text)
        result = payload.get("result", payload)
        if isinstance(result, dict) and isinstance(result.get("content"), list):
            texts = [str(c.get("text", "")) for c in result["content"] if isinstance(c, dict)]
            return "\n".join(t for t in texts if t)
        return json.dumps(result)
