"""AIA Real-Time Full-Duplex Voice Bridge (`services/voice-bridge/server.py`).

Unifies:
- 16kHz PCM16 Silero VAD + Whisper confidence & hallucination gating + <10ms barge-in
- Sub-second deterministic Home Assistant fast path (zero LLM latency for lights/plugs/climate)
- 4-Mode turn router (`fast`, `brief`, `strategy`, `delegate`) across OpenAI-compatible,
  Anthropic, or OpenCode LLM backends + pluggable Streamable-HTTP MCP servers
- Out-of-band confirmation sheet (`sec_*` smart-home security + `act_*` host quick actions)
- Device-neutral mobile PWA & wall-kiosk web app with `private` vs. `shared` privacy tiers
"""
from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import logging
import os
import pathlib
import sys
import time
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = pathlib.Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
sys.path.insert(0, str(BASE_DIR))

import gating  # noqa: E402
from fastpath import FastPathSession  # noqa: E402
from llm_backends import (  # noqa: E402
    AnthropicSession,
    OpenAICompatibleSession,
    OpenCodeEventHub,
    OpenCodeSession,
    load_opencode_auth,
    model_for_mode,
)
from mcp_client import RemoteMCPRegistry  # noqa: E402
from text_stream import ParsedVoiceEvent, StreamVoiceParser  # noqa: E402
from turn_router import TurnMode, classify_turn_mode  # noqa: E402
from vad_turn import SileroTurnDetector, is_likely_incomplete_turn  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("aia-bridge")

LLM_BACKEND = os.environ.get("LLM_BACKEND", "openai_compatible").strip().lower()
VOICE_AUDIO_URL = (
    os.environ.get("VOICE_AUDIO_URL")
    or os.environ.get("VOICE_GPU_URL")
    or "http://127.0.0.1:8094"
).rstrip("/")
OPENAI_BASE_URL = (
    os.environ.get("OPENAI_BASE_URL")
    or os.environ.get("DELEGATE_OPENAI_BASE_URL")
    or "http://127.0.0.1:11434/v1"
).rstrip("/")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
DELEGATE_WEBHOOK_URL = os.environ.get("DELEGATE_WEBHOOK_URL", "").strip()
OPENCODE_URL = os.environ.get("OPENCODE_URL", "http://127.0.0.1:4096").rstrip("/")

HA_MCP_BASE = os.environ.get("HA_MCP_BASE", "http://127.0.0.1:8796").rstrip("/")
HOST_ACTIONS_BASE = os.environ.get("HOST_ACTIONS_BASE", "http://127.0.0.1:8798").rstrip("/")

DEFAULT_VOICE = os.environ.get("DEFAULT_VOICE", "aia-blend").strip()
DEFAULT_SPEECH_SPEED = float(os.environ.get("DEFAULT_SPEECH_SPEED", "0.95"))
ALLOW_LAN_CLIENTS = os.environ.get("ALLOW_LAN_CLIENTS", "false").strip().lower() in ("1", "true", "yes")

ALLOWED_TAILSCALE_LOGINS = {
    s.strip().lower()
    for s in os.environ.get("ALLOWED_TAILSCALE_LOGINS", "").split(",")
    if s.strip()
}

WARM_ACK_PCM: dict[str, bytes] = {}
OPENCODE_HUB: OpenCodeEventHub | None = None
SHARED_MCP_REGISTRY = RemoteMCPRegistry()


def _check_identity(headers: Any, client_host: str) -> str:
    ts_login = (headers.get("tailscale-user-login") or "").strip().lower()
    if ALLOWED_TAILSCALE_LOGINS and ts_login and ts_login not in ALLOWED_TAILSCALE_LOGINS:
        raise HTTPException(status_code=403, detail=f"Unauthorized Tailscale user: {ts_login}")
    if ts_login:
        return ts_login
    if client_host in ("127.0.0.1", "::1", "localhost", "testclient"):
        return f"loopback({client_host})"
    try:
        ip = ipaddress.ip_address(client_host)
        if ip.is_loopback or (ip in ipaddress.ip_network("100.64.0.0/10")):
            return f"tailnet({client_host})"
        if ALLOW_LAN_CLIENTS and ip.is_private:
            return f"lan({client_host})"
    except ValueError:
        pass
    raise HTTPException(status_code=403, detail="Tailnet, loopback, or permitted LAN connection required")


async def _precache_acks() -> None:
    phrases = {
        "tool": "One moment, checking that.",
        "strategy": "Let me think through that.",
        "deep": "On it. Running that in the background now.",
    }
    for key, text in phrases.items():
        for _ in range(8):
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    r = await client.post(
                        f"{VOICE_AUDIO_URL}/v1/audio/speech/pcm",
                        json={"input": text, "voice": DEFAULT_VOICE, "speed": 0.96},
                    )
                    if r.status_code == 200 and r.content:
                        WARM_ACK_PCM[key] = r.content
                        break
            except Exception:
                await asyncio.sleep(2.0)


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    global OPENCODE_HUB
    if os.environ.get("AIA_SKIP_STARTUP_TASKS") != "1":
        if LLM_BACKEND == "opencode":
            OPENCODE_HUB = OpenCodeEventHub(OPENCODE_URL, load_opencode_auth())
            await OPENCODE_HUB.start()
        else:
            asyncio.create_task(SHARED_MCP_REGISTRY.discover())
        asyncio.create_task(_precache_acks())
    yield
    if OPENCODE_HUB is not None:
        await OPENCODE_HUB.stop()


app = FastAPI(title="AIA Real-Time Voice Bridge", lifespan=lifespan)


@app.middleware("http")
async def identity_middleware(request: Request, call_next):
    if request.url.path == "/health":
        return await call_next(request)
    client_host = request.client.host if request.client else ""
    try:
        principal = _check_identity(request.headers, client_host)
    except HTTPException as exc:
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
    request.state.principal = principal
    return await call_next(request)


@app.get("/health")
async def health() -> dict[str, Any]:
    audio_ok = False
    voices: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.get(f"{VOICE_AUDIO_URL}/health")
            audio_ok = r.status_code == 200
            if audio_ok:
                voices = r.json().get("voices", [])
    except Exception:
        audio_ok = False
    return {
        "ok": True,
        "service": "aia-voice-bridge",
        "llm_backend": LLM_BACKEND,
        "voice_audio_url": VOICE_AUDIO_URL,
        "voice_audio_healthy": audio_ok,
        "voices": voices,
        "mcp_tools_loaded": len(SHARED_MCP_REGISTRY.tools),
        "precached_acks": sorted(WARM_ACK_PCM.keys()),
    }


@app.get("/")
async def index_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

SHARED_TIER_HINT = (
    "[Shared-room device (`device_trust='shared'`). Others may overhear. Pass `device_trust='shared'` to any context tool. "
    "Do NOT speak private calendar details, personal/family matters, HR/legal items, or confidential work details. "
    "Home control and general questions are welcome. If asked for private content, say you'll save that for a private device.]"
)
STYLE_HINT = (
    "[Voice reply rules: speak directly to the user in second person ('you'), NEVER narrate in third person, "
    "keep spoken replies to 1-3 natural sentences, and ask a brief 1-sentence question if unclear.]"
)
STRATEGY_HINT = (
    "[Strategy mode active: give a clear point-of-view recommendation first, highlight the single most material trade-off "
    "or risk in plain spoken English, and put structured frameworks or detailed bullet points inside <drawer>...</drawer>.]"
)
DELEGATE_HINT = (
    "[Delegation mode active: give a brief 1-sentence spoken confirmation that you are handling this in the background "
    "and emit <escalate_deep>complete self-contained task specification</escalate_deep> at the end.]"
)


def _bearer_headers(token_env: str) -> dict[str, str]:
    tok = os.environ.get(token_env, "").strip()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def build_prompt(user_text: str, room: str | None, tier: str, mode: TurnMode) -> str:
    hints = [STYLE_HINT]
    if room:
        hints.append(f"[Device room: '{room}'. Pass room='{room}' to smart-home tools when the user says 'here' or omits a room.]")
    if tier == "shared":
        hints.append(SHARED_TIER_HINT)
    if mode == "strategy":
        hints.append(STRATEGY_HINT)
    elif mode == "delegate":
        hints.append(DELEGATE_HINT)
    return "\n".join(hints) + "\n" + user_text


async def _transcribe_pcm16(client: httpx.AsyncClient, pcm_bytes: bytes) -> tuple[str, float, float | None, float | None]:
    t0 = time.perf_counter()
    r = await client.post(
        f"{VOICE_AUDIO_URL}/v1/audio/transcribe_pcm",
        content=pcm_bytes,
        headers={"Content-Type": "application/octet-stream"},
        timeout=15.0,
    )
    r.raise_for_status()
    data = r.json()
    return (
        (data.get("text") or "").strip(),
        (time.perf_counter() - t0) * 1000.0,
        data.get("no_speech_prob"),
        data.get("avg_logprob"),
    )


def _create_llm_session(http_client: httpx.AsyncClient, tier: str = "private") -> Any:
    if LLM_BACKEND == "anthropic":
        return AnthropicSession(http_client, SHARED_MCP_REGISTRY)
    if LLM_BACKEND == "opencode":
        global OPENCODE_HUB
        if OPENCODE_HUB is None:
            OPENCODE_HUB = OpenCodeEventHub(OPENCODE_URL, load_opencode_auth())
        return OpenCodeSession(http_client, OPENCODE_HUB, tier=tier)
    return OpenAICompatibleSession(http_client, SHARED_MCP_REGISTRY)


@app.websocket("/ws/voice")
async def voice_ws(ws: WebSocket) -> None:
    client_host = ws.client.host if ws.client else ""
    try:
        principal = _check_identity(ws.headers, client_host)
    except HTTPException:
        await ws.close(code=1008)
        return

    await ws.accept()
    vad = SileroTurnDetector()
    qp = ws.query_params
    voice_id = (qp.get("voice") or DEFAULT_VOICE).strip()
    vad_mode = "handsfree"
    explicit_turn_mode: str | None = None
    assistant_speaking = False
    turn_cancel = asyncio.Event()
    current_turn_task: asyncio.Task[None] | None = None
    pending_fragment = ""
    room = (qp.get("room") or "").strip()[:40] or None
    # Accept both ?trust=shared and ?tier=shared for backward compatibility
    tier = gating.normalize_tier(qp.get("trust") or qp.get("tier"))
    raw_attn = qp.get("attention")
    attention = gating.normalize_attention(raw_attn if raw_attn else ("guarded" if tier == "shared" else "open"))
    last_assistant_done: float | None = None

    http_client = httpx.AsyncClient(timeout=30.0)
    llm_session = _create_llm_session(http_client, tier=tier)

    async def _fastpath_post(path: str, body: dict[str, Any]) -> dict[str, Any]:
        r = await http_client.post(
            f"{HA_MCP_BASE}{path}",
            json=body,
            headers=_bearer_headers("HOMEASSISTANT_MCP_TOKEN"),
            timeout=4.0,
        )
        r.raise_for_status()
        return r.json()

    fast = FastPathSession(_fastpath_post, room)

    async def send_json(payload: dict[str, Any]) -> None:
        with contextlib.suppress(Exception):
            await ws.send_text(json.dumps(payload))

    async def send_pcm_stream(text: str) -> float | None:
        nonlocal assistant_speaking
        if turn_cancel.is_set() or not text.strip():
            return None
        first_byte_ms: float | None = None
        t0 = time.perf_counter()
        assistant_speaking = True
        async with http_client.stream(
            "POST",
            f"{VOICE_AUDIO_URL}/v1/audio/speech/pcm",
            json={"input": text, "voice": voice_id, "speed": DEFAULT_SPEECH_SPEED},
            timeout=25.0,
        ) as resp:
            resp.raise_for_status()
            buf = bytearray()
            async for chunk in resp.aiter_bytes(chunk_size=9600):
                if turn_cancel.is_set():
                    break
                if not chunk:
                    continue
                buf.extend(chunk)
                even = (len(buf) // 2) * 2
                if even > 0:
                    if first_byte_ms is None:
                        first_byte_ms = (time.perf_counter() - t0) * 1000.0
                    await ws.send_bytes(bytes(buf[:even]))
                    del buf[:even]
        return first_byte_ms

    async def run_deep_escalation(deep_prompt: str) -> None:
        await send_json({"type": "deep_status", "status": "running", "prompt": deep_prompt})
        try:
            spoken_line = "Your background synthesis is ready in the drawer."
            markdown_body = ""
            async with httpx.AsyncClient(timeout=180.0) as deep_client:
                if DELEGATE_WEBHOOK_URL:
                    r = await deep_client.post(DELEGATE_WEBHOOK_URL, json={"prompt": deep_prompt, "room": room, "trust": tier})
                    r.raise_for_status()
                    data = r.json()
                    spoken_line = str(data.get("spoken") or spoken_line)
                    markdown_body = str(data.get("markdown") or json.dumps(data, indent=2))
                else:
                    headers = {"Content-Type": "application/json"}
                    if OPENAI_API_KEY:
                        headers["Authorization"] = f"Bearer {OPENAI_API_KEY}"
                    r = await deep_client.post(
                        f"{OPENAI_BASE_URL}/chat/completions",
                        headers=headers,
                        json={
                            "model": model_for_mode("delegate"),
                            "messages": [
                                {
                                    "role": "system",
                                    "content": (
                                        "You are AIA's background deep-reasoning engine. Produce a concise, structured "
                                        "synthesis: bottom line first, key findings, risks, and recommended next step. "
                                        "Start the very first line with 'SPOKEN: <one calm spoken sentence>'."
                                    ),
                                },
                                {"role": "user", "content": deep_prompt},
                            ],
                        },
                    )
                    r.raise_for_status()
                    content = (r.json()["choices"][0]["message"].get("content") or "").strip()
                    markdown_body = content
                    if content.startswith("SPOKEN:"):
                        first_nl = content.find("\n")
                        if first_nl != -1:
                            spoken_line = content[7:first_nl].strip()
                            markdown_body = content[first_nl + 1 :].strip()

            if tier != "shared":
                await send_json({"type": "drawer", "title": "Background Synthesis", "markdown": markdown_body})
            else:
                spoken_line = "Your background task finished; open your private device to read the full notes."
            await send_json({"type": "deep_status", "status": "completed"})
            if not assistant_speaking and (current_turn_task is None or current_turn_task.done()):
                turn_cancel.clear()
                await send_json({"type": "state", "state": "speaking"})
                await send_pcm_stream(spoken_line)
                assistant_speaking = False
                await send_json({"type": "state", "state": "idle"})
        except Exception as exc:
            log.warning("Deep escalation failed: %s", exc)
            await send_json({"type": "deep_status", "status": "failed", "error": str(exc)})

    async def trigger_barge_in(reason: str) -> None:
        nonlocal assistant_speaking
        t0 = time.perf_counter()
        turn_cancel.set()
        assistant_speaking = False
        await send_json({"type": "audio_clear", "reason": reason})
        await llm_session.interrupt()
        if current_turn_task and not current_turn_task.done():
            current_turn_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await current_turn_task
        log.info("Barge-in (%s) cancelled turn in %.1f ms", reason, (time.perf_counter() - t0) * 1000.0)

    async def execute_fast(user_text: str, result: dict[str, Any], stt_ms: float, t_turn: float) -> None:
        nonlocal assistant_speaking, last_assistant_done
        spoken = str(result.get("spoken") or "").strip()
        try:
            if spoken:
                await send_json({"type": "state", "state": "speaking"})
                await send_json({"type": "transcript_assistant_delta", "text": spoken})
                fb_ms = await send_pcm_stream(spoken)
            else:
                fb_ms = None
            assistant_speaking = False
            if not turn_cancel.is_set():
                last_assistant_done = time.monotonic()
                await send_json(
                    {
                        "type": "turn_metrics",
                        "mode": "fast_path",
                        "fast_path": True,
                        "stt_ms": round(stt_ms, 1),
                        "llm_ttft_ms": 0.0,
                        "first_audio_ms": round((time.perf_counter() - t_turn) * 1000.0 if fb_ms is not None else 0.0, 1),
                        "total_ms": round((time.perf_counter() - t_turn) * 1000.0, 1),
                        "assistant_text": spoken,
                    }
                )
                await send_json({"type": "state", "state": "idle"})
        except asyncio.CancelledError:
            assistant_speaking = False
            raise
        except Exception as exc:
            assistant_speaking = False
            await send_json({"type": "error", "message": str(exc)})
            await send_json({"type": "state", "state": "idle"})

    async def route_turn(user_text: str, stt_ms: float = 0.0) -> None:
        t_turn = time.perf_counter()
        turn_cancel.clear()
        result = await fast.attempt(user_text)
        if result is not None and not turn_cancel.is_set():
            await send_json({"type": "transcript_user", "text": user_text, "stt_ms": round(stt_ms, 1)})
            await send_json({"type": "state", "state": "thinking"})
            await execute_fast(user_text, result, stt_ms, t_turn)
            return
        mode = classify_turn_mode(user_text, explicit_turn_mode)
        await execute_turn(user_text, mode=mode, stt_ms=stt_ms)

    async def execute_turn(user_text: str, mode: TurnMode, stt_ms: float = 0.0) -> None:
        nonlocal assistant_speaking, last_assistant_done
        turn_cancel.clear()
        t_turn = time.perf_counter()
        await send_json({"type": "transcript_user", "text": user_text, "stt_ms": round(stt_ms, 1), "mode": mode})
        await send_json({"type": "state", "state": "thinking", "detail": f"Thinking ({mode})..." if mode != "fast" else "Thinking..."})

        tts_queue: asyncio.Queue[str | None] = asyncio.Queue()
        first_llm_delta_ms: float | None = None
        first_tts_audio_ms: float | None = None
        spoke_ack = False
        spoken_accum: list[str] = []
        sent_confirm_ids: set[str] = set()

        async def tts_worker() -> None:
            nonlocal first_tts_audio_ms
            while not turn_cancel.is_set():
                clause = await tts_queue.get()
                if clause is None or turn_cancel.is_set():
                    break
                safe_clause = gating.sanitize_spoken_reply(clause)
                await send_json({"type": "state", "state": "speaking"})
                fb_ms = await send_pcm_stream(safe_clause)
                if fb_ms is not None and first_tts_audio_ms is None:
                    first_tts_audio_ms = (time.perf_counter() - t_turn) * 1000.0

        worker_task = asyncio.create_task(tts_worker())
        parser = StreamVoiceParser()

        async def _handle_pev(pev: ParsedVoiceEvent) -> None:
            if pev.kind == "speak_clause":
                safe = gating.sanitize_spoken_reply(pev.text)
                spoken_accum.append(safe)
                await send_json({"type": "transcript_assistant_delta", "text": safe})
                await tts_queue.put(safe)
            elif pev.kind == "drawer":
                if tier == "shared":
                    await send_json({"type": "drawer_suppressed", "reason": "shared_device"})
                else:
                    await send_json({"type": "drawer", "title": "Notes & References", "markdown": pev.text})
            elif pev.kind == "confirm" and pev.confirm_id not in sent_confirm_ids:
                sent_confirm_ids.add(pev.confirm_id)
                await send_json({"type": "confirm_request", "confirm_id": pev.confirm_id, "label": pev.label})
            elif pev.kind == "escalate_deep":
                asyncio.create_task(run_deep_escalation(pev.text))

        try:
            full_prompt = build_prompt(user_text, room, tier, mode)
            ack_key = "strategy" if mode == "strategy" else ("deep" if mode == "delegate" else "tool")

            async for ev in llm_session.stream_turn(full_prompt, mode, turn_cancel):
                if turn_cancel.is_set():
                    break
                ekind = ev.get("kind")
                if ekind == "delta":
                    delta = ev.get("text") or ""
                    if delta and first_llm_delta_ms is None:
                        first_llm_delta_ms = (time.perf_counter() - t_turn) * 1000.0
                    for pev in parser.feed(delta):
                        await _handle_pev(pev)
                elif ekind in ("tool_call", "heartbeat"):
                    if not spoke_ack and first_llm_delta_ms is None and ack_key in WARM_ACK_PCM:
                        spoke_ack = True
                        assistant_speaking = True
                        await send_json({"type": "state", "state": "speaking", "detail": "Working on that..."})
                        await ws.send_bytes(WARM_ACK_PCM[ack_key])

            for pev in parser.flush():
                await _handle_pev(pev)

            await tts_queue.put(None)
            await worker_task
            assistant_speaking = False
            if not turn_cancel.is_set():
                last_assistant_done = time.monotonic()
                for base_url, tok_env in (
                    (HA_MCP_BASE, "HOMEASSISTANT_MCP_TOKEN"),
                    (HOST_ACTIONS_BASE, "HOST_ACTIONS_MCP_TOKEN"),
                ):
                    with contextlib.suppress(Exception):
                        pr = await http_client.get(f"{base_url}/pending", headers=_bearer_headers(tok_env), timeout=1.5)
                        if pr.status_code == 200:
                            for item in pr.json().get("items", []):
                                if item["confirm_id"] not in sent_confirm_ids:
                                    sent_confirm_ids.add(item["confirm_id"])
                                    await send_json({"type": "confirm_request", "confirm_id": item["confirm_id"], "label": item["label"]})

                await send_json(
                    {
                        "type": "turn_metrics",
                        "mode": mode,
                        "fast_path": False,
                        "stt_ms": round(stt_ms, 1),
                        "llm_ttft_ms": round(first_llm_delta_ms or 0.0, 1),
                        "first_audio_ms": round(first_tts_audio_ms or 0.0, 1),
                        "total_ms": round((time.perf_counter() - t_turn) * 1000.0, 1),
                        "assistant_text": " ".join(spoken_accum),
                    }
                )
                await send_json({"type": "state", "state": "idle"})
        except asyncio.CancelledError:
            worker_task.cancel()
            assistant_speaking = False
            raise
        except Exception as exc:
            log.exception("Turn error")
            worker_task.cancel()
            assistant_speaking = False
            await send_json({"type": "error", "message": str(exc)})
            await send_json({"type": "state", "state": "idle"})

    async def process_completed_audio(pcm_bytes: bytes) -> None:
        nonlocal pending_fragment, current_turn_task
        if len(pcm_bytes) < 4800:
            return
        await send_json({"type": "state", "state": "transcribing"})
        text, stt_ms, no_speech_prob, avg_logprob = await _transcribe_pcm16(http_client, pcm_bytes)
        since_done = None if last_assistant_done is None else time.monotonic() - last_assistant_done
        decision = gating.decide(
            text,
            attention=attention,
            no_speech_prob=no_speech_prob,
            avg_logprob=avg_logprob,
            seconds_since_assistant=since_done,
            awaiting_answer=fast.awaiting_answer or bool(pending_fragment),
        )
        if not decision.accept:
            if decision.reason in ("not_addressed", "low_confidence") and text:
                await send_json({"type": "ignored", "text": text, "reason": decision.reason})
            await send_json({"type": "state", "state": "idle"})
            return
        if decision.reason == "addressed":
            text = gating.strip_wake(text)
        combined = f"{pending_fragment} {text}".strip() if pending_fragment else text
        if vad_mode == "handsfree" and is_likely_incomplete_turn(combined) and len(combined.split()) < 14:
            pending_fragment = combined
            await send_json({"type": "transcript_partial", "text": pending_fragment})
            await send_json({"type": "state", "state": "listening"})
            return
        pending_fragment = ""
        if current_turn_task and not current_turn_task.done():
            await trigger_barge_in("new_utterance")
        current_turn_task = asyncio.create_task(route_turn(combined, stt_ms=stt_ms))

    async def warm_session() -> None:
        try:
            warmed = await llm_session.warm()
            sid = getattr(llm_session, "session_id", "local")
            await send_json({"type": "ready", "session_id": sid, "principal": principal, "warmed": warmed, "room": room, "tier": tier, "attention": attention})
        except Exception:
            await send_json({"type": "ready", "session_id": "fallback", "principal": principal, "warmed": False, "room": room, "tier": tier, "attention": attention})

    asyncio.create_task(warm_session())

    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if "bytes" in msg and msg["bytes"]:
                pcm = msg["bytes"]
                if vad_mode == "ptt":
                    import numpy as np

                    vad._utterance_pcm.append(np.frombuffer(pcm, dtype=np.int16))
                    continue
                for kind, utt_bytes in vad.process_pcm16(pcm, assistant_speaking=assistant_speaking):
                    if kind == "barge_in":
                        await trigger_barge_in("voice_vad")
                    elif kind == "speech_start":
                        await send_json({"type": "state", "state": "listening"})
                    elif kind == "utterance_complete":
                        asyncio.create_task(process_completed_audio(utt_bytes))
            elif "text" in msg and msg["text"]:
                ctrl = json.loads(msg["text"])
                ctype = ctrl.get("type")
                if ctype == "config":
                    if ctrl.get("voice"):
                        voice_id = str(ctrl["voice"])
                    if ctrl.get("vad_mode") in ("handsfree", "ptt"):
                        vad_mode = ctrl["vad_mode"]
                        vad.reset()
                    if "turn_mode" in ctrl:
                        tm = str(ctrl.get("turn_mode") or "").strip()
                        explicit_turn_mode = tm if tm in ("fast", "brief", "strategy", "delegate") else None
                    if "room" in ctrl:
                        room = str(ctrl.get("room") or "").strip()[:40] or None
                        fast.room = room
                    if "tier" in ctrl or "trust" in ctrl:
                        requested_tier = gating.normalize_tier(ctrl.get("trust") or ctrl.get("tier"))
                        # Security invariant: a connection opened as 'shared' can NEVER escalate to 'private' mid-session
                        if tier != "shared":
                            tier = requested_tier
                    if "attention" in ctrl:
                        attention = gating.normalize_attention(ctrl["attention"])
                elif ctype == "barge_in":
                    await trigger_barge_in("tap")
                elif ctype == "ptt_end":
                    utt = vad.flush_utterance()
                    if utt:
                        asyncio.create_task(process_completed_audio(utt))
                elif ctype == "text_turn":
                    txt = (ctrl.get("text") or "").strip()
                    if txt:
                        if current_turn_task and not current_turn_task.done():
                            await trigger_barge_in("text_override")
                        current_turn_task = asyncio.create_task(route_turn(txt, stt_ms=0.0))
                elif ctype == "confirm_security":
                    cid = str(ctrl.get("confirm_id") or "")
                    dec = str(ctrl.get("decision") or "cancel")
                    target_base = HOST_ACTIONS_BASE if cid.startswith("act_") else HA_MCP_BASE
                    tok_env = "HOST_ACTIONS_MCP_TOKEN" if cid.startswith("act_") else "HOMEASSISTANT_MCP_TOKEN"
                    r = await http_client.post(f"{target_base}/confirm/{cid}", params={"decision": dec}, headers=_bearer_headers(tok_env))
                    res = r.json() if r.status_code == 200 else {"executed": False, "detail": r.text}
                    await send_json({"type": "confirm_result", "confirm_id": cid, **res})
                    spoken_conf = (
                        f"Done, completed {res.get('label', 'that action')}."
                        if res.get("executed")
                        else "Understood, cancelled."
                    )
                    turn_cancel.clear()
                    await send_pcm_stream(spoken_conf)
                    assistant_speaking = False
                    await send_json({"type": "state", "state": "idle"})
    except WebSocketDisconnect:
        pass
    finally:
        if current_turn_task and not current_turn_task.done():
            current_turn_task.cancel()
        await llm_session.close()
        await http_client.aclose()
