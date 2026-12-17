from __future__ import annotations

import importlib.util
import os
import pathlib
import numpy as np

os.environ["AIA_SKIP_MODEL_LOAD"] = "1"

_AUDIO_SERVER_PATH = pathlib.Path(__file__).resolve().parent.parent / "services" / "voice-audio" / "server.py"
_spec = importlib.util.spec_from_file_location("voice_audio_server", _AUDIO_SERVER_PATH)
assert _spec and _spec.loader
voice_audio = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(voice_audio)


def test_parse_blend_spec_normalizes_weights() -> None:
    pairs = voice_audio.parse_blend_spec("af_heart:0.50,af_nicole:0.35,af_bella:0.15")
    assert [n for n, _ in pairs] == ["af_heart", "af_nicole", "af_bella"]
    assert abs(sum(w for _, w in pairs) - 1.0) < 1e-6


def test_pcm16_wav_roundtrip_and_resample() -> None:
    tone = (np.sin(np.linspace(0, 20, 1600)) * 12000).astype(np.int16).tobytes()
    wav = voice_audio.pcm16_to_wav_bytes(tone, sample_rate=16000)
    assert wav[:4] == b"RIFF"
    out_24k = voice_audio.wav_bytes_to_pcm16_mono(wav, target_sr=24000)
    samples_out = np.frombuffer(out_24k, dtype=np.int16)
    assert abs(len(samples_out) - 2400) <= 2
