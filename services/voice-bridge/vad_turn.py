"""16kHz PCM16 Silero ONNX VAD + smart endpointing + <10ms voice barge-in trigger."""
from __future__ import annotations

import pathlib
from typing import Any, Literal

import numpy as np

MODEL_PATH = pathlib.Path(__file__).resolve().parent / "models" / "silero_vad.onnx"

_TRAILING_CONTINUATION_WORDS = {
    "and", "or", "but", "so", "because", "if", "when", "while", "about", "for", "to", "with", "uh", "um",
}


class SileroTurnDetector:
    """Uses Silero ONNX VAD when present, with graceful RMS fallback when absent."""

    def __init__(
        self,
        speech_threshold: float = 0.52,
        barge_in_threshold: float = 0.65,
        min_speech_ms: int = 192,
        barge_in_hold_ms: int = 192,
        end_silence_ms: int = 512,
        model_path: pathlib.Path | None = None,
    ) -> None:
        self.speech_threshold = speech_threshold
        self.barge_in_threshold = barge_in_threshold
        self.min_speech_frames = max(1, min_speech_ms // 32)
        self.barge_in_frames = max(1, barge_in_hold_ms // 32)
        self.end_silence_frames = max(4, end_silence_ms // 32)

        self._sess: Any = None
        mp = model_path or MODEL_PATH
        if mp.exists():
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                self._sess = ort.InferenceSession(str(mp), sess_options=opts, providers=["CPUExecutionProvider"])
            except Exception:
                self._sess = None
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._rem = np.zeros(0, dtype=np.int16)
        self._utterance_pcm: list[np.ndarray] = []
        self._pre_roll: list[np.ndarray] = []
        self._in_speech = False
        self._speech_frames = 0
        self._silence_frames = 0
        self._barge_streak = 0

    def _prob_512(self, frame_i16: np.ndarray) -> float:
        f32 = frame_i16.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(f32 * f32)))
        if self._sess is None:
            return min(1.0, rms * 12.0)
        x = np.concatenate([self._context, f32.reshape(1, 512)], axis=1)
        self._context = x[:, -64:]
        inputs = {
            "input": x,
            "state": self._state,
            "sr": np.array(16000, dtype=np.int64),
        }
        out, self._state = self._sess.run(None, inputs)
        return float(np.asarray(out).squeeze())

    def process_pcm16(
        self,
        pcm_bytes: bytes,
        assistant_speaking: bool = False,
    ) -> list[tuple[Literal["speech_start", "barge_in", "utterance_complete"], bytes]]:
        events: list[tuple[Literal["speech_start", "barge_in", "utterance_complete"], bytes]] = []
        samples = np.frombuffer(pcm_bytes, dtype=np.int16)
        if len(self._rem):
            samples = np.concatenate([self._rem, samples])
        n_frames = len(samples) // 512
        self._rem = samples[n_frames * 512 :]

        for i in range(n_frames):
            frame = samples[i * 512 : (i + 1) * 512]
            prob = self._prob_512(frame)

            if assistant_speaking:
                if prob >= self.barge_in_threshold:
                    self._barge_streak += 1
                    if self._barge_streak == self.barge_in_frames:
                        events.append(("barge_in", b""))
                else:
                    self._barge_streak = max(0, self._barge_streak - 1)

            if not self._in_speech:
                self._pre_roll.append(frame)
                if len(self._pre_roll) > 10:
                    self._pre_roll.pop(0)
                if prob >= self.speech_threshold:
                    self._speech_frames += 1
                    if self._speech_frames >= self.min_speech_frames:
                        self._in_speech = True
                        self._silence_frames = 0
                        self._utterance_pcm = list(self._pre_roll)
                        self._pre_roll.clear()
                        events.append(("speech_start", b""))
                else:
                    self._speech_frames = 0
            else:
                self._utterance_pcm.append(frame)
                if prob < (self.speech_threshold * 0.72):
                    self._silence_frames += 1
                    if self._silence_frames >= self.end_silence_frames or len(self._utterance_pcm) > 937:
                        utt = np.concatenate(self._utterance_pcm).tobytes()
                        self._utterance_pcm.clear()
                        self._in_speech = False
                        self._speech_frames = 0
                        self._silence_frames = 0
                        events.append(("utterance_complete", utt))
                else:
                    self._silence_frames = 0

        return events

    def flush_utterance(self) -> bytes | None:
        if not self._utterance_pcm:
            return None
        utt = np.concatenate(self._utterance_pcm).tobytes()
        self._utterance_pcm.clear()
        self._in_speech = False
        self._speech_frames = 0
        self._silence_frames = 0
        return utt


def is_likely_incomplete_turn(transcript: str) -> bool:
    words = [w.strip(".,?!;:") for w in transcript.lower().split()]
    words = [w for w in words if w]
    if not words:
        return False
    return words[-1] in _TRAILING_CONTINUATION_WORDS and not transcript.rstrip().endswith((".", "?", "!"))
