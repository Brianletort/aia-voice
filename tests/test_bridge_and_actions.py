from __future__ import annotations

import asyncio
import importlib.util
import os
import pathlib
import sys

import pytest
from fastapi.testclient import TestClient

os.environ["AIA_SKIP_STARTUP_TASKS"] = "1"

ROOT = pathlib.Path(__file__).resolve().parent.parent
BRIDGE_DIR = ROOT / "services" / "voice-bridge"
ACTIONS_SERVER_PATH = ROOT / "services" / "host-actions-mcp" / "server.py"
sys.path.insert(0, str(BRIDGE_DIR))

import gating  # noqa: E402
from fastpath import FastPathSession, resolve_pronoun  # noqa: E402
from llm_backends import OpenAICompatibleSession  # noqa: E402
from mcp_client import MCPServerSpec, RemoteMCPRegistry  # noqa: E402
from text_stream import StreamVoiceParser  # noqa: E402
from turn_router import classify_turn_mode  # noqa: E402

_act_spec = importlib.util.spec_from_file_location("host_actions_server", ACTIONS_SERVER_PATH)
assert _act_spec and _act_spec.loader
host_actions = importlib.util.module_from_spec(_act_spec)
_act_spec.loader.exec_module(host_actions)


def run(coro):
    return asyncio.run(coro)


def test_whisper_confidence_and_third_person_guard() -> None:
    assert not gating.decide("Thank you.", attention="open").accept
    assert not gating.decide("turn on light", attention="open", no_speech_prob=0.82, avg_logprob=-0.9).accept
    assert gating.decide("Hey AIA, what's on my schedule?", attention="guarded").reason == "addressed"
    assert gating.decide("yes", attention="guarded", seconds_since_assistant=4.0).reason == "followup_window"
    assert gating.sanitize_spoken_reply("He seems to be talking to himself.") == "Sorry, I didn't catch that clearly."


def test_four_mode_turn_router() -> None:
    assert classify_turn_mode("Let's discuss the meeting I just had") == "brief"
    assert classify_turn_mode("Help me understand my commitments") == "brief"
    assert classify_turn_mode("Help me think through the strategic trade-offs of our architecture") == "strategy"
    assert classify_turn_mode("Design a 3D printer bracket in OpenSCAD in the background") == "delegate"
    assert classify_turn_mode("Good morning, how are you?") == "fast"


def test_stream_voice_parser_splits_confirm_drawer_and_deep() -> None:
    p = StreamVoiceParser()
    evs = []
    chunks = [
        "Kitchen is at 68°F right now. ",
        "<confirm id=\"sec_123\" ",
        "label=\"Open Cover -> cover.garage_door\"/>",
        "<drawer>- Kitchen: 68F\n- Bedroom: 67F</drawer>",
        "<escalate_deep>Compare local TTS latency</escalate_deep>",
    ]
    for c in chunks:
        evs.extend(p.feed(c))
    evs.extend(p.flush())

    spoken = " ".join(e.text for e in evs if e.kind == "speak_clause")
    assert "68 degrees" in spoken
    assert "<drawer>" not in spoken and "<confirm" not in spoken
    assert [(e.confirm_id, e.label) for e in evs if e.kind == "confirm"] == [
        ("sec_123", "Open Cover -> cover.garage_door")
    ]
    assert [e.text for e in evs if e.kind == "drawer"] == ["- Kitchen: 68F\n- Bedroom: 67F"]
    assert [e.text for e in evs if e.kind == "escalate_deep"] == ["Compare local TTS latency"]


def test_fastpath_pronoun_and_followup() -> None:
    assert resolve_pronoun("turn it off", "Holiday tree") == "turn off Holiday tree"

    async def post(path: str, body: dict):
        if path == "/v1/fastpath" and "tree" in body["text"]:
            return {"handled": True, "ok": True, "label": "Holiday tree", "spoken": "Done."}
        return {"handled": False}

    s = FastPathSession(post, room="living")
    res = run(s.attempt("turn on the tree"))
    assert res and res["label"] == "Holiday tree"


def test_host_actions_tiers_and_out_of_band_confirmation(tmp_path: pathlib.Path, monkeypatch) -> None:
    monkeypatch.setattr(host_actions, "NOTES_DIR", tmp_path)
    t = host_actions.host_set_timer(60, "Tea")
    assert t["ok"] is True
    assert len(host_actions.host_list_timers()["timers"]) >= 1

    note = host_actions.host_create_quick_note("Grocery Reminder", "Buy coffee beans")
    assert note["ok"] is True and (tmp_path / note["path"]).exists()

    with pytest.raises(ValueError, match="ALLOWLISTED_URL_DOMAINS"):
        host_actions.host_open_url("https://untrusted-example.invalid/page")
    assert host_actions.host_open_url("https://github.com/openai")["ok"] is True

    with pytest.raises(ValueError, match="ALLOWLISTED_SHORTCUTS"):
        host_actions.host_propose_shortcut("Delete Everything")

    staged = host_actions.host_propose_message_draft("Alex", "Follow up", "Here are the benchmark notes.")
    assert staged["staged"] is True and staged["executed"] is False

    client = TestClient(host_actions.app)
    r = client.post(f"/confirm/{staged['confirm_id']}?decision=approve")
    assert r.status_code == 200 and r.json()["executed"] is True
    assert (tmp_path / "drafts" / r.json()["draft_path"]).exists()


def test_openai_compatible_backend_streams_mcp_tool_loop() -> None:
    import httpx
    import json

    call_no = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_no
        url = str(request.url)
        if url.endswith("/mcp"):
            rpc = json.loads(request.content.decode())
            if rpc["method"] == "initialize":
                return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {}})
            if rpc["method"] == "tools/list":
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": 2,
                        "result": {
                            "tools": [
                                {
                                    "name": "context_today_brief",
                                    "description": "Today brief",
                                    "inputSchema": {"type": "object", "properties": {}},
                                }
                            ]
                        },
                    },
                )
            if rpc["method"] == "tools/call":
                return httpx.Response(
                    200,
                    json={
                        "jsonrpc": "2.0",
                        "id": 3,
                        "result": {"content": [{"type": "text", "text": '{"meeting_count": 2}'}]},
                    },
                )
        if url.endswith("/chat/completions"):
            call_no += 1
            if call_no == 1:
                sse = (
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1",'
                    '"function":{"name":"context_today_brief","arguments":"{}"}}]}}]}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})
            sse = (
                'data: {"choices":[{"delta":{"content":"You have two meetings today."}}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, content=sse.encode(), headers={"content-type": "text/event-stream"})
        return httpx.Response(404)

    async def _go() -> list[dict[str, str]]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http:
            reg = RemoteMCPRegistry([MCPServerSpec(name="vault", url="http://mock-vault/mcp")])
            await reg.discover(http)
            sess = OpenAICompatibleSession(http, reg)
            sess.base_url = "http://mock-llm/v1"
            out = []
            async for ev in sess.stream_turn("What is on my schedule?", "brief", asyncio.Event()):
                out.append(ev)
            return out

    evs = run(_go())
    assert {"kind": "tool_call", "name": "context_today_brief"} in evs
    assert "".join(e.get("text", "") for e in evs if e["kind"] == "delta") == "You have two meetings today."

