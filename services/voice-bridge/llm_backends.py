"""Model-Agnostic Streaming LLM Backends (`openai_compatible`, `anthropic`, `opencode`).

Provides a single async-generator interface (`stream_turn`) yielding:
- `{"kind": "delta", "text": "..."}` for spoken/tag streaming
- `{"kind": "tool_call", "name": "..."}` when invoking an MCP tool mid-turn
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import pathlib
import time
from typing import Any, AsyncIterator

import httpx

from mcp_client import RemoteMCPRegistry
from turn_router import TurnMode

log = logging.getLogger("aia-llm")

DEFAULT_SYSTEM_PROMPT = """You are AIA, a calm, warm, direct, hyper-competent real-time voice counterpart.
Your reply is spoken aloud in real time:
- Speak ONLY natural, unhurried prose (1 to 3 concise sentences by default, bottom line first).
- Speak directly to the user in second person ("you"). NEVER narrate in third person ("the user seems...").
- NEVER narrate internal tool lookups ("Let me check", "Calling tool"); invoke tools silently and speak only the result.
- NEVER read markdown syntax, bullet symbols, tables, file paths, or URLs aloud.
- Place structured lists, links, citations, tables, code, or detailed notes at the very end inside <drawer>...</drawer> (shown silently in the visual drawer, never spoken).
- When a security or host-action tool stages a confirmation (`confirm_id`), ask the user in one short sentence to tap Confirm on screen and append <confirm id="..." label="..."/> at the end.
- When asked for deep multi-document research, architecture synthesis, or background generation beyond a quick turn, give a brief spoken acknowledgment and append <escalate_deep>self-contained background task prompt</escalate_deep>.
"""


def get_system_prompt() -> str:
    custom = os.environ.get("AIA_SYSTEM_PROMPT", "").strip()
    base = custom or DEFAULT_SYSTEM_PROMPT
    user_name = os.environ.get("USER_DISPLAY_NAME", "").strip()
    if user_name:
        base += f"\nThe primary user's name is {user_name}."
    return base


def model_for_mode(mode: TurnMode) -> str:
    fast = os.environ.get("FAST_MODEL", "qwen2.5:14b").strip()
    brief = os.environ.get("BRIEF_MODEL", fast).strip() or fast
    strat = os.environ.get("STRATEGY_MODEL", brief).strip() or brief
    deleg = os.environ.get("DELEGATE_MODEL", strat).strip() or strat
    return {"fast": fast, "brief": brief, "strategy": strat, "delegate": deleg}[mode]


class OpenAICompatibleSession:
    """Streams chat completions + MCP tool calls against Ollama, vLLM, llama.cpp, OpenRouter, OpenAI, or local routers."""

    def __init__(self, http: httpx.AsyncClient, mcp_registry: RemoteMCPRegistry) -> None:
        self.http = http
        self.mcp = mcp_registry
        self.base_url = os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:11434/v1").rstrip("/")
        self.api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        self.history: list[dict[str, Any]] = [{"role": "system", "content": get_system_prompt()}]

    async def warm(self) -> bool:
        if not self.mcp.tools and self.mcp.specs:
            await self.mcp.discover(self.http)
        return True

    async def interrupt(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def stream_turn(
        self,
        prompt: str,
        mode: TurnMode,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[dict[str, str]]:
        self.history.append({"role": "user", "content": prompt})
        if len(self.history) > 25:
            self.history = [self.history[0]] + self.history[-24:]

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        tools = self.mcp.openai_tools()
        chosen_model = model_for_mode(mode)

        for _round in range(4):
            if cancel_event.is_set():
                return
            payload: dict[str, Any] = {
                "model": chosen_model,
                "messages": self.history,
                "stream": True,
            }
            if tools:
                payload["tools"] = tools

            content_Parts: list[str] = []
            tool_calls_by_idx: dict[int, dict[str, str]] = {}

            async with self.http.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=60.0,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if cancel_event.is_set():
                        return
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    chunk = json.loads(raw)
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    txt = delta.get("content")
                    if txt:
                        content_Parts.append(txt)
                        yield {"kind": "delta", "text": txt}
                    for tc in delta.get("tool_calls") or []:
                        idx = int(tc.get("index", 0))
                        entry = tool_calls_by_idx.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["arguments"] += fn["arguments"]

            full_text = "".join(content_Parts)
            if not tool_calls_by_idx:
                self.history.append({"role": "assistant", "content": full_text})
                return

            assistant_tcs = []
            for idx in sorted(tool_calls_by_idx):
                tc_item = tool_calls_by_idx[idx]
                call_id = tc_item["id"] or f"call_{idx}"
                assistant_tcs.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": tc_item["name"], "arguments": tc_item["arguments"] or "{}"},
                    }
                )
            self.history.append({"role": "assistant", "content": full_text or None, "tool_calls": assistant_tcs})

            for tc_call in assistant_tcs:
                fname = tc_call["function"]["name"]
                yield {"kind": "tool_call", "name": fname}
                try:
                    args = json.loads(tc_call["function"]["arguments"] or "{}")
                except ValueError:
                    args = {}
                result_str = await self.mcp.call_tool(fname, args, self.http)
                self.history.append({"role": "tool", "tool_call_id": tc_call["id"], "content": result_str[:12000]})


class AnthropicSession:
    """Streams responses + MCP tool use against Anthropic Messages API."""

    def __init__(self, http: httpx.AsyncClient, mcp_registry: RemoteMCPRegistry) -> None:
        self.http = http
        self.mcp = mcp_registry
        self.base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
        self.api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        self.model = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514").strip()
        self.system_prompt = get_system_prompt()
        self.messages: list[dict[str, Any]] = []

    async def warm(self) -> bool:
        if not self.mcp.tools and self.mcp.specs:
            await self.mcp.discover(self.http)
        return True

    async def interrupt(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def stream_turn(
        self,
        prompt: str,
        mode: TurnMode,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[dict[str, str]]:
        self.messages.append({"role": "user", "content": prompt})
        if len(self.messages) > 24:
            self.messages = self.messages[-24:]

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        tools = self.mcp.anthropic_tools()

        for _round in range(4):
            if cancel_event.is_set():
                return
            payload: dict[str, Any] = {
                "model": self.model,
                "max_tokens": 1024 if mode in ("fast", "brief") else 2048,
                "system": self.system_prompt,
                "messages": self.messages,
                "stream": True,
            }
            if tools:
                payload["tools"] = tools

            text_parts: list[str] = []
            tool_uses: list[dict[str, Any]] = []
            cur_tool: dict[str, Any] | None = None

            async with self.http.stream("POST", f"{self.base_url}/v1/messages", headers=headers, json=payload, timeout=60.0) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if cancel_event.is_set():
                        return
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw:
                        continue
                    ev = json.loads(raw)
                    etype = ev.get("type")
                    if etype == "content_block_start":
                        cb = ev.get("content_block") or {}
                        if cb.get("type") == "tool_use":
                            cur_tool = {"id": cb.get("id", ""), "name": cb.get("name", ""), "json_buf": ""}
                    elif etype == "content_block_delta":
                        d = ev.get("delta") or {}
                        if d.get("type") == "text_delta" and d.get("text"):
                            text_parts.append(d["text"])
                            yield {"kind": "delta", "text": d["text"]}
                        elif d.get("type") == "input_json_delta" and cur_tool is not None:
                            cur_tool["json_buf"] += d.get("partial_json", "")
                    elif etype == "content_block_stop" and cur_tool is not None:
                        tool_uses.append(cur_tool)
                        cur_tool = None

            assistant_blocks: list[dict[str, Any]] = []
            if text_parts:
                assistant_blocks.append({"type": "text", "text": "".join(text_parts)})
            for tu in tool_uses:
                try:
                    parsed_in = json.loads(tu["json_buf"] or "{}")
                except ValueError:
                    parsed_in = {}
                assistant_blocks.append({"type": "tool_use", "id": tu["id"], "name": tu["name"], "input": parsed_in})

            self.messages.append({"role": "assistant", "content": assistant_blocks or [{"type": "text", "text": ""}]})
            if not tool_uses:
                return

            tool_results: list[dict[str, Any]] = []
            for tu in tool_uses:
                yield {"kind": "tool_call", "name": tu["name"]}
                try:
                    parsed_in = json.loads(tu["json_buf"] or "{}")
                except ValueError:
                    parsed_in = {}
                out = await self.mcp.call_tool(tu["name"], parsed_in, self.http)
                tool_results.append({"type": "tool_result", "tool_use_id": tu["id"], "content": out[:12000]})
            self.messages.append({"role": "user", "content": tool_results})


def load_opencode_auth() -> str:
    pw = os.environ.get("OPENCODE_PASSWORD", "").strip()
    env_p_str = os.environ.get("OPENCODE_SERVER_ENV_FILE", "~/.config/opencode/server.env")
    env_p = pathlib.Path(env_p_str).expanduser()
    if not pw and env_p.exists():
        for line in env_p.read_text(encoding="utf-8").splitlines():
            if line.startswith("OPENCODE_PASSWORD="):
                pw = line.split("=", 1)[1].strip().strip('"').strip("'")
                break
    return "Basic " + base64.b64encode(f"opencode:{pw}".encode()).decode()


class OpenCodeEventHub:
    """Single shared SSE connection to OpenCode `/api/event` fanning out session events with zero polling."""

    def __init__(self, opencode_url: str, auth_header: str) -> None:
        self.opencode_url = opencode_url.rstrip("/")
        self.auth_header = auth_header
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}
        self._task: asyncio.Task[None] | None = None

    def subscribe(self, session_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=512)
        self._subscribers.setdefault(session_id, []).append(q)
        return q

    def unsubscribe(self, session_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        qs = self._subscribers.get(session_id)
        if qs and q in qs:
            qs.remove(q)
            if not qs:
                self._subscribers.pop(session_id, None)

    async def start(self) -> None:
        self._task = asyncio.create_task(self._sse_loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task

    async def _sse_loop(self) -> None:
        headers = {"Authorization": self.auth_header, "Accept": "text/event-stream"}
        while True:
            try:
                async with httpx.AsyncClient(timeout=None) as client:
                    async with client.stream("GET", f"{self.opencode_url}/api/event", headers=headers) as resp:
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            if not line.startswith("data:"):
                                continue
                            raw = line[5:].strip()
                            if not raw:
                                continue
                            ev = json.loads(raw)
                            sid = (ev.get("data") or {}).get("sessionID")
                            if sid and sid in self._subscribers:
                                for q in list(self._subscribers[sid]):
                                    with contextlib.suppress(asyncio.QueueFull):
                                        q.put_nowait(ev)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("OpenCode SSE reconnecting: %s", exc)
                await asyncio.sleep(1.0)


class OpenCodeSession:
    """Drives an OpenCode agent session with KV prefix pre-warming and <10ms interrupt."""

    def __init__(self, http: httpx.AsyncClient, hub: OpenCodeEventHub, tier: str = "private") -> None:
        self.http = http
        self.hub = hub
        self.opencode_url = hub.opencode_url
        self.auth_header = hub.auth_header
        default_agent = os.environ.get("OPENCODE_AGENT", "work-voice").strip()
        shared_agent = os.environ.get("OPENCODE_SHARED_AGENT", default_agent).strip() or default_agent
        self.agent = shared_agent if tier == "shared" else default_agent
        self.provider_id = os.environ.get("OPENCODE_PROVIDER_ID", "local").strip()
        self.fast_model_id = os.environ.get("OPENCODE_MODEL_ID", "voice-fast").strip()
        self.strategy_model_id = os.environ.get("OPENCODE_STRATEGY_MODEL_ID", self.fast_model_id).strip()
        self._current_model_id = ""
        self.session_id = ""
        self._ev_queue: asyncio.Queue[dict[str, Any]] | None = None

    def _headers(self) -> dict[str, str]:
        return {"Authorization": self.auth_header, "Accept": "application/json", "Content-Type": "application/json"}

    async def warm(self) -> bool:
        r = await self.http.post(
            f"{self.opencode_url}/api/session",
            headers=self._headers(),
            json={"title": "AIA Live Voice", "agent": self.agent},
        )
        r.raise_for_status()
        self.session_id = r.json()["data"]["id"]
        self._ev_queue = self.hub.subscribe(self.session_id)
        await self._set_model(self.fast_model_id)

        await self.http.post(
            f"{self.opencode_url}/api/session/{self.session_id}/prompt",
            headers=self._headers(),
            json={"text": "System check: reply with the single word Ready."},
        )
        deadline = time.time() + 8.0
        while time.time() < deadline:
            ev = await asyncio.wait_for(self._ev_queue.get(), timeout=5.0)
            if ev.get("type") in ("session.execution.succeeded", "session.execution.failed"):
                break
        self._drain_queue()
        return True

    async def _set_model(self, model_id: str) -> None:
        if not model_id or model_id == self._current_model_id:
            return
        await self.http.post(
            f"{self.opencode_url}/api/session/{self.session_id}/model",
            headers=self._headers(),
            json={"model": {"providerID": self.provider_id, "id": model_id}},
        )
        self._current_model_id = model_id

    def _drain_queue(self) -> None:
        if not self._ev_queue:
            return
        while not self._ev_queue.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._ev_queue.get_nowait()

    async def interrupt(self) -> None:
        if not self.session_id:
            return
        with contextlib.suppress(Exception):
            await self.http.post(
                f"{self.opencode_url}/api/session/{self.session_id}/interrupt",
                headers=self._headers(),
                timeout=2.0,
            )

    async def close(self) -> None:
        if self.session_id and self._ev_queue:
            self.hub.unsubscribe(self.session_id, self._ev_queue)
        if self.session_id:
            with contextlib.suppress(Exception):
                await self.http.delete(f"{self.opencode_url}/api/session/{self.session_id}", headers=self._headers())

    async def stream_turn(
        self,
        prompt: str,
        mode: TurnMode,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[dict[str, str]]:
        assert self._ev_queue is not None
        target_model = self.strategy_model_id if mode in ("strategy", "delegate") else self.fast_model_id
        await self._set_model(target_model)
        self._drain_queue()

        await self.http.post(
            f"{self.opencode_url}/api/session/{self.session_id}/prompt",
            headers=self._headers(),
            json={"text": prompt},
        )

        while not cancel_event.is_set():
            try:
                ev = await asyncio.wait_for(self._ev_queue.get(), timeout=1.25)
            except asyncio.TimeoutError:
                yield {"kind": "heartbeat", "text": ""}
                continue

            etype = ev.get("type")
            edata = ev.get("data") or {}
            if etype == "session.text.delta":
                delta = edata.get("delta") or ""
                if delta:
                    yield {"kind": "delta", "text": delta}
            elif etype == "session.step.ended" and edata.get("finish") == "tool-calls":
                yield {"kind": "tool_call", "name": "mcp_tool"}
            elif etype in ("session.execution.succeeded", "session.execution.failed"):
                return
