"""Optional Chatterbox neural TTS worker process (24kHz PCM16 output)."""
from __future__ import annotations

import os
import numpy as np
import perth
import torch
from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel

if getattr(perth, "PerthImplicitWatermarker", None) is None:
    perth.PerthImplicitWatermarker = perth.DummyWatermarker
from chatterbox.tts import ChatterboxTTS

app = FastAPI(title="AIA Chatterbox TTS Worker")
MODEL: ChatterboxTTS | None = None
DEVICE = os.environ.get("CHATTERBOX_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")


class Req(BaseModel):
    input: str
    exaggeration: float = 0.30
    cfg_weight: float = 0.50


@app.on_event("startup")
def _load() -> None:
    global MODEL
    MODEL = ChatterboxTTS.from_pretrained(device=DEVICE)
    _ = MODEL.generate("Ready.", exaggeration=0.30, cfg_weight=0.50)
    if DEVICE == "cuda":
        torch.cuda.synchronize()


@app.get("/health")
def health() -> dict[str, bool]:
    return {"ok": MODEL is not None}


@app.post("/pcm")
def synth_pcm(req: Req) -> Response:
    assert MODEL is not None
    wav = MODEL.generate(req.input, exaggeration=0.30, cfg_weight=req.cfg_weight)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    arr = np.clip(wav.squeeze().detach().cpu().numpy(), -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16).tobytes()
    return Response(content=pcm16, media_type="application/octet-stream")
