"""AIA Voice Audio Engine — Local GPU/CPU & OpenAI-Compatible Hybrid STT/TTS Server.

Provides low-latency raw PCM16 endpoints for real-time voice streaming plus
standard OpenAI-compatible `/v1/audio/transcriptions` and `/v1/audio/speech` endpoints.

Supported modes (`AUDIO_DEVICE`):
- `auto`: CUDA FP16 if available, else Apple MPS / CPU
- `cuda` / `mps` / `cpu`: Explicit local inference device
- `cloud`: Proxies STT & TTS to an OpenAI-compatible remote API (`AUDIO_CLOUD_BASE_URL`)
"""
from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import os
import re
import time
import wave
from typing import Any, AsyncIterator

import httpx
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("aia-voice-audio")

AUDIO_DEVICE_PREF = os.environ.get("AUDIO_DEVICE", "auto").strip().lower()
WHISPER_MODEL_ID = os.environ.get("WHISPER_MODEL", "deepdml/faster-whisper-large-v3-turbo-ct2").strip()
WHISPER_COMPUTE_PREF = os.environ.get("WHISPER_COMPUTE_TYPE", "auto").strip().lower()
KOKORO_REPO_ID = os.environ.get("KOKORO_REPO_ID", "hexgrad/Kokoro-82M").strip()
KOKORO_BLEND_SPEC = os.environ.get("KOKORO_BLEND_SPEC", "af_heart:0.50,af_nicole:0.35,af_bella:0.15").strip()
ORPHEUS_URL = os.environ.get("ORPHEUS_URL", "http://127.0.0.1:18094").rstrip("/")
CHATTERBOX_URL = os.environ.get("CHATTERBOX_URL", "http://127.0.0.1:18095").rstrip("/")

AUDIO_CLOUD_BASE_URL = os.environ.get("AUDIO_CLOUD_BASE_URL", "").strip().rstrip("/")
AUDIO_CLOUD_API_KEY = os.environ.get("AUDIO_CLOUD_API_KEY", "").strip()
AUDIO_CLOUD_STT_MODEL = os.environ.get("AUDIO_CLOUD_STT_MODEL", "whisper-1").strip()
AUDIO_CLOUD_TTS_MODEL = os.environ.get("AUDIO_CLOUD_TTS_MODEL", "tts-1").strip()
AUDIO_CLOUD_TTS_VOICE = os.environ.get("AUDIO_CLOUD_TTS_VOICE", "nova").strip()

CUSTOM_TOK_RE = re.compile(r"<custom_token_(\d+)>")

STT_MODEL: Any = None
KOKORO_PIPE: Any = None
AIA_BLEND_VOICE: Any = None
SNAC_MODEL: Any = None
RESOLVED_DEVICE: str = "cpu"
GPU_LOCK = asyncio.Lock()


class SpeechRequest(BaseModel):
    input: str
    voice: str = "aia-blend"
    speed: float = 0.95
    response_format: str = "pcm"


def parse_blend_spec(spec: str) -> list[tuple[str, float]]:
    """Parse 'af_heart:0.50,af_nicole:0.35,af_bella:0.15' into normalized (voice, weight) pairs."""
    pairs: list[tuple[str, float]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            name, raw_w = item.split(":", 1)
            weight = float(raw_w.strip())
        else:
            name, weight = item, 1.0
        if name.strip() and weight > 0:
            pairs.append((name.strip(), weight))
    if not pairs:
        return [("af_heart", 1.0)]
    total = sum(w for _, w in pairs)
    return [(n, w / total) for n, w in pairs]


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def wav_bytes_to_pcm16_mono(raw_wav: bytes, target_sr: int = 24000) -> bytes:
    with wave.open(io.BytesIO(raw_wav), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")
    arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1)
    if sr != target_sr and len(arr) > 1:
        idx = np.linspace(0, len(arr) - 1, int(len(arr) * target_sr / sr))
        arr = np.interp(idx, np.arange(len(arr)), arr)
    return np.clip(arr, -32768, 32767).astype(np.int16).tobytes()


def _resolve_device() -> str:
    if AUDIO_DEVICE_PREF == "cloud":
        return "cloud"
    try:
        import torch

        if AUDIO_DEVICE_PREF in ("cuda", "auto") and torch.cuda.is_available():
            return "cuda"
        if AUDIO_DEVICE_PREF in ("mps", "auto") and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu" if AUDIO_DEVICE_PREF in ("auto", "cpu") else AUDIO_DEVICE_PREF


def _decode_orpheus_frames(custom_ids: list[int]) -> bytes:
    import torch

    assert SNAC_MODEL is not None
    n = (len(custom_ids) // 7) * 7
    if n < 7:
        return b""
    c0, c1, c2 = [], [], []
    for i in range(0, n, 7):
        f = custom_ids[i : i + 7]
        c0.append(f[0] % 4096)
        c1.extend([f[1] % 4096, f[4] % 4096])
        c2.extend([f[2] % 4096, f[3] % 4096, f[5] % 4096, f[6] % 4096])
    dev = "cuda" if RESOLVED_DEVICE == "cuda" else "cpu"
    codes = [
        torch.tensor([c0], dtype=torch.int32, device=dev),
        torch.tensor([c1], dtype=torch.int32, device=dev),
        torch.tensor([c2], dtype=torch.int32, device=dev),
    ]
    with torch.inference_mode():
        audio = SNAC_MODEL.decode(codes)
    if dev == "cuda":
        torch.cuda.synchronize()
    arr = np.clip(audio.squeeze().detach().cpu().numpy(), -1.0, 1.0)
    return (arr * 32767.0).astype(np.int16).tobytes()


async def _startup() -> None:
    global STT_MODEL, KOKORO_PIPE, AIA_BLEND_VOICE, SNAC_MODEL, RESOLVED_DEVICE
    RESOLVED_DEVICE = _resolve_device()
    if RESOLVED_DEVICE == "cloud":
        log.info("AIA Voice Audio Engine initialized in CLOUD proxy mode (%s)", AUDIO_CLOUD_BASE_URL)
        return
    if os.environ.get("AIA_SKIP_MODEL_LOAD") == "1":
        log.info("Skipping model load (AIA_SKIP_MODEL_LOAD=1)")
        return

    t0 = time.perf_counter()
    from faster_whisper import WhisperModel
    from kokoro import KPipeline
    import torch

    whisper_dev = "cuda" if RESOLVED_DEVICE == "cuda" else "cpu"
    compute_type = (
        WHISPER_COMPUTE_PREF
        if WHISPER_COMPUTE_PREF != "auto"
        else ("float16" if whisper_dev == "cuda" else "int8")
    )
    STT_MODEL = WhisperModel(WHISPER_MODEL_ID, device=whisper_dev, compute_type=compute_type)
    _ = list(STT_MODEL.transcribe(np.zeros(16000, dtype=np.float32), language="en", beam_size=1)[0])

    kokoro_dev = RESOLVED_DEVICE if RESOLVED_DEVICE in ("cuda", "cpu") else "cpu"
    KOKORO_PIPE = KPipeline(lang_code="a", repo_id=KOKORO_REPO_ID, device=kokoro_dev)
    blend = None
    for vname, weight in parse_blend_spec(KOKORO_BLEND_SPEC):
        vt = KOKORO_PIPE.load_voice(vname)
        blend = vt * weight if blend is None else blend + (vt * weight)
    AIA_BLEND_VOICE = blend
    for _, _, _ in KOKORO_PIPE("Ready.", voice=AIA_BLEND_VOICE, speed=0.95):
        pass

    try:
        from snac import SNAC

        snac_dev = "cuda" if RESOLVED_DEVICE == "cuda" else "cpu"
        SNAC_MODEL = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(snac_dev)
        if snac_dev == "cuda":
            torch.cuda.synchronize()
    except Exception as exc:
        log.info("SNAC optional decoder not loaded (%s); Kokoro voices remain active.", exc)

    vram_mib = round(torch.cuda.memory_allocated() / 1024**2, 1) if RESOLVED_DEVICE == "cuda" else 0.0
    log.info("AIA Voice Audio Engine warm on %s in %.2fs | VRAM=%.1f MiB", RESOLVED_DEVICE, time.perf_counter() - t0, vram_mib)


@contextlib.asynccontextmanager
async def _lifespan(_app: FastAPI):
    await _startup()
    yield


app = FastAPI(title="AIA Voice Audio Engine", lifespan=_lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    if RESOLVED_DEVICE == "cloud":
        return {
            "ok": bool(AUDIO_CLOUD_BASE_URL),
            "device": "cloud",
            "stt_model": AUDIO_CLOUD_STT_MODEL,
            "vram_allocated_mib": 0.0,
            "voices": [{"id": "aia-blend", "engine": "cloud-proxy", "ready": bool(AUDIO_CLOUD_BASE_URL), "sample_rate": 24000}],
        }

    orpheus_ok = False
    cb_ok = False
    async with httpx.AsyncClient(timeout=0.8) as client:
        try:
            orpheus_ok = SNAC_MODEL is not None and (await client.get(f"{ORPHEUS_URL}/health")).status_code == 200
        except Exception:
            pass
        try:
            cb_ok = (await client.get(f"{CHATTERBOX_URL}/health")).status_code == 200
        except Exception:
            pass

    vram_mib = 0.0
    if RESOLVED_DEVICE == "cuda":
        try:
            import torch

            vram_mib = round(torch.cuda.memory_allocated() / 1024**2, 1)
        except Exception:
            pass

    kokoro_ready = KOKORO_PIPE is not None
    return {
        "ok": (STT_MODEL is not None and kokoro_ready) or os.environ.get("AIA_SKIP_MODEL_LOAD") == "1",
        "device": RESOLVED_DEVICE,
        "stt_model": WHISPER_MODEL_ID,
        "vram_allocated_mib": vram_mib,
        "voices": [
            {"id": "aia-blend", "engine": "kokoro-82m", "ready": kokoro_ready, "sample_rate": 24000},
            {"id": "aia-heart", "engine": "kokoro-82m", "ready": kokoro_ready, "sample_rate": 24000},
            {"id": "aia-orpheus", "engine": "orpheus-3b-snac", "ready": orpheus_ok, "sample_rate": 24000},
            {"id": "aia-chatterbox", "engine": "chatterbox", "ready": cb_ok, "sample_rate": 24000},
        ],
    }


@app.get("/v1/voices")
async def list_voices() -> dict[str, Any]:
    h = await health()
    return {"voices": h["voices"]}


async def _cloud_transcribe_pcm16(pcm_bytes: bytes) -> dict[str, Any]:
    if not AUDIO_CLOUD_BASE_URL:
        raise HTTPException(status_code=503, detail="AUDIO_CLOUD_BASE_URL not configured")
    t0 = time.perf_counter()
    wav_bytes = pcm16_to_wav_bytes(pcm_bytes, sample_rate=16000)
    headers = {"Authorization": f"Bearer {AUDIO_CLOUD_API_KEY}"} if AUDIO_CLOUD_API_KEY else {}
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.post(
            f"{AUDIO_CLOUD_BASE_URL}/audio/transcriptions",
            headers=headers,
            files={"file": ("utterance.wav", wav_bytes, "audio/wav")},
            data={"model": AUDIO_CLOUD_STT_MODEL, "language": "en"},
        )
        r.raise_for_status()
        payload = r.json()
    return {
        "text": (payload.get("text") or "").strip(),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "no_speech_prob": payload.get("no_speech_prob"),
        "avg_logprob": payload.get("avg_logprob"),
    }


@app.post("/v1/audio/transcribe_pcm")
async def transcribe_pcm(request: Request) -> dict[str, Any]:
    raw = await request.body()
    if not raw:
        return {"text": "", "latency_ms": 0.0, "no_speech_prob": 1.0, "avg_logprob": -2.0}
    if RESOLVED_DEVICE == "cloud":
        return await _cloud_transcribe_pcm16(raw)
    if STT_MODEL is None:
        raise HTTPException(status_code=503, detail="STT model not loaded")

    t0 = time.perf_counter()
    audio_f32 = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    async with GPU_LOCK:
        segs, _ = await asyncio.to_thread(
            STT_MODEL.transcribe,
            audio_f32,
            language="en",
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        seg_list = list(segs)
        text = " ".join(s.text.strip() for s in seg_list).strip()
    confidence: dict[str, float] = {}
    if seg_list:
        confidence = {
            "no_speech_prob": round(max(float(getattr(s, "no_speech_prob", 0.0) or 0.0) for s in seg_list), 3),
            "avg_logprob": round(sum(float(getattr(s, "avg_logprob", 0.0) or 0.0) for s in seg_list) / len(seg_list), 3),
        }
    return {"text": text, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1), **confidence}


@app.post("/v1/audio/transcriptions")
async def transcriptions_openai(file: UploadFile = File(...), language: str = Form("en")) -> dict[str, Any]:
    raw = await file.read()
    if RESOLVED_DEVICE == "cloud":
        pcm16 = wav_bytes_to_pcm16_mono(raw, target_sr=16000)
        return await _cloud_transcribe_pcm16(pcm16)
    if STT_MODEL is None:
        raise HTTPException(status_code=503, detail="STT model not loaded")

    import soundfile as sf

    t0 = time.perf_counter()
    data, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        idx = np.linspace(0, len(data) - 1, int(len(data) * 16000 / sr))
        data = np.interp(idx, np.arange(len(data)), data).astype(np.float32)
    async with GPU_LOCK:
        segs, _ = await asyncio.to_thread(
            STT_MODEL.transcribe,
            data,
            language=language or "en",
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        seg_list = list(segs)
        text = " ".join(s.text.strip() for s in seg_list).strip()
    confidence: dict[str, float] = {}
    if seg_list:
        confidence = {
            "no_speech_prob": round(max(float(getattr(s, "no_speech_prob", 0.0) or 0.0) for s in seg_list), 3),
            "avg_logprob": round(sum(float(getattr(s, "avg_logprob", 0.0) or 0.0) for s in seg_list) / len(seg_list), 3),
        }
    return {"text": text, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1), **confidence}


def _kokoro_pcm(text: str, voice_id: str, speed: float) -> bytes:
    assert KOKORO_PIPE is not None and AIA_BLEND_VOICE is not None
    v = AIA_BLEND_VOICE if voice_id == "aia-blend" else ("af_heart" if voice_id == "aia-heart" else AIA_BLEND_VOICE)
    chunks: list[bytes] = []
    for _, _, audio in KOKORO_PIPE(text, voice=v, speed=speed):
        arr = np.clip(audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio), -1.0, 1.0)
        chunks.append((arr * 32767.0).astype(np.int16).tobytes())
    return b"".join(chunks)


async def _stream_orpheus_pcm(text: str) -> AsyncIterator[bytes]:
    prompt = f"<|audio|>tara: {text}<|eot_id|>"
    custom_ids: list[int] = []
    emitted_frames = 0
    async with httpx.AsyncClient(timeout=25.0) as client:
        async with client.stream(
            "POST",
            f"{ORPHEUS_URL}/completion",
            json={
                "prompt": prompt,
                "n_predict": 750,
                "stream": True,
                "temperature": 0.6,
                "top_p": 0.9,
                "repeat_penalty": 1.1,
            },
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                d = json.loads(line[5:].strip())
                c = d.get("content") or ""
                for m in CUSTOM_TOK_RE.finditer(c):
                    raw_id = int(m.group(1))
                    tid = raw_id - 10 - ((len(custom_ids) % 7) * 4096)
                    custom_ids.append(tid if 0 <= tid < 4096 else (raw_id % 4096))
                total_frames = len(custom_ids) // 7
                if total_frames - emitted_frames >= 6:
                    ctx_start = max(0, emitted_frames - 2)
                    pcm = await asyncio.to_thread(_decode_orpheus_frames, custom_ids[ctx_start * 7 : total_frames * 7])
                    skip_bytes = (emitted_frames - ctx_start) * 2048 * 2
                    emitted_frames = total_frames
                    if len(pcm) > skip_bytes:
                        yield pcm[skip_bytes:]
                if d.get("stop"):
                    break
    total_frames = len(custom_ids) // 7
    if total_frames > emitted_frames:
        ctx_start = max(0, emitted_frames - 2)
        pcm = await asyncio.to_thread(_decode_orpheus_frames, custom_ids[ctx_start * 7 : total_frames * 7])
        skip_bytes = (emitted_frames - ctx_start) * 2048 * 2
        if len(pcm) > skip_bytes:
            yield pcm[skip_bytes:]


async def _cloud_speech_pcm(text: str, speed: float) -> bytes:
    if not AUDIO_CLOUD_BASE_URL:
        raise HTTPException(status_code=503, detail="AUDIO_CLOUD_BASE_URL not configured")
    headers = {"Authorization": f"Bearer {AUDIO_CLOUD_API_KEY}"} if AUDIO_CLOUD_API_KEY else {}
    async with httpx.AsyncClient(timeout=25.0) as client:
        r = await client.post(
            f"{AUDIO_CLOUD_BASE_URL}/audio/speech",
            headers=headers,
            json={
                "model": AUDIO_CLOUD_TTS_MODEL,
                "input": text,
                "voice": AUDIO_CLOUD_TTS_VOICE,
                "speed": speed,
                "response_format": "pcm",
            },
        )
        if r.status_code == 200 and r.content:
            return r.content
        r_wav = await client.post(
            f"{AUDIO_CLOUD_BASE_URL}/audio/speech",
            headers=headers,
            json={
                "model": AUDIO_CLOUD_TTS_MODEL,
                "input": text,
                "voice": AUDIO_CLOUD_TTS_VOICE,
                "speed": speed,
                "response_format": "wav",
            },
        )
        r_wav.raise_for_status()
        return wav_bytes_to_pcm16_mono(r_wav.content, target_sr=24000)


@app.post("/v1/audio/speech/pcm")
async def speech_pcm(req: SpeechRequest) -> Response:
    text = req.input.strip()
    if not text:
        return Response(content=b"", media_type="application/octet-stream")

    if RESOLVED_DEVICE == "cloud":
        pcm = await _cloud_speech_pcm(text, req.speed)
        return Response(content=pcm, media_type="application/octet-stream")

    if req.voice == "aia-orpheus" and SNAC_MODEL is not None:
        try:
            async def gen() -> AsyncIterator[bytes]:
                got_any = False
                async for chunk in _stream_orpheus_pcm(text):
                    got_any = True
                    yield chunk
                if not got_any and KOKORO_PIPE is not None:
                    yield await asyncio.to_thread(_kokoro_pcm, text, "aia-blend", req.speed)

            return StreamingResponse(gen(), media_type="application/octet-stream")
        except Exception as exc:
            log.warning("Orpheus fallback to aia-blend: %s", exc)

    if req.voice == "aia-chatterbox":
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                r = await client.post(f"{CHATTERBOX_URL}/pcm", json={"input": text})
                if r.status_code == 200 and r.content:
                    return Response(content=r.content, media_type="application/octet-stream")
        except Exception as exc:
            log.warning("Chatterbox fallback to aia-blend: %s", exc)

    if KOKORO_PIPE is None:
        raise HTTPException(status_code=503, detail="TTS model not loaded")
    async with GPU_LOCK:
        pcm = await asyncio.to_thread(_kokoro_pcm, text, req.voice, req.speed)
    return Response(content=pcm, media_type="application/octet-stream")


@app.post("/v1/audio/speech")
async def speech_openai(req: SpeechRequest) -> Response:
    pcm_resp = await speech_pcm(req)
    if isinstance(pcm_resp, StreamingResponse):
        buf = bytearray()
        async for chunk in pcm_resp.body_iterator:
            buf.extend(chunk)  # type: ignore[arg-type]
        raw_pcm = bytes(buf)
    else:
        raw_pcm = pcm_resp.body
    if req.response_format == "pcm":
        return Response(content=raw_pcm, media_type="application/octet-stream")
    return Response(content=pcm16_to_wav_bytes(raw_pcm, sample_rate=24000), media_type="audio/wav")
