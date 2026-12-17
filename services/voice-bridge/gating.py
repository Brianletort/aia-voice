"""Utterance gating, Whisper confidence filtering, and third-person narration guard."""
from __future__ import annotations

import re
from dataclasses import dataclass

FOLLOWUP_WINDOW_S = 8.0

HALLUCINATIONS = {
    "you",
    "thank you",
    "thank you.",
    "thanks for watching",
    "thanks for watching!",
    "subtitles by the amara.org community",
    "bye",
    "bye.",
    ".",
    "..",
    "...",
    "mm",
    "hmm",
    "uh",
    "um",
}
_WAKE = re.compile(r"\b(?:hey |ok |okay )?(?:aia|a\.i\.a\.?|a i a|aya|ayah|eye a)\b", re.IGNORECASE)
_THIRD_PERSON_PREFIX = re.compile(
    r"^(?:he|she|the user|the speaker)\s+(?:seems|sounds|appears|is\s+talking|started|might\s+be)\b.*",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class GateDecision:
    accept: bool
    reason: str


def normalize_attention(value: object) -> str:
    return "guarded" if str(value).strip().lower() == "guarded" else "open"


def normalize_tier(value: object) -> str:
    s = str(value).strip().lower()
    return "shared" if s == "shared" else "private"


def is_addressed(text: str) -> bool:
    return bool(_WAKE.search(text))


def low_confidence(no_speech_prob: float | None, avg_logprob: float | None) -> bool:
    """Reject high no-speech probability paired with weak logprob, or severely low logprob."""
    if avg_logprob is not None and avg_logprob < -1.45:
        return True
    if no_speech_prob is not None and no_speech_prob > 0.72:
        return True
    if no_speech_prob is not None and avg_logprob is not None:
        return no_speech_prob > 0.58 and avg_logprob < -0.78
    return False


def strip_wake(text: str) -> str:
    cleaned = _WAKE.sub("", text, count=1).strip(" ,.-")
    return cleaned or text


def sanitize_spoken_reply(text: str) -> str:
    """Prevent accidental third-person commentary about unclear room audio."""
    s = text.strip()
    if _THIRD_PERSON_PREFIX.match(s):
        return "Sorry, I didn't catch that clearly."
    return s


def decide(
    text: str,
    *,
    attention: str,
    no_speech_prob: float | None = None,
    avg_logprob: float | None = None,
    seconds_since_assistant: float | None = None,
    awaiting_answer: bool = False,
) -> GateDecision:
    cleaned = text.strip().lower().strip("!?.,")
    if not cleaned or cleaned in HALLUCINATIONS:
        return GateDecision(False, "noise")
    if low_confidence(no_speech_prob, avg_logprob):
        return GateDecision(False, "low_confidence")
    if attention != "guarded":
        return GateDecision(True, "open")
    if awaiting_answer:
        return GateDecision(True, "awaiting_answer")
    if is_addressed(text):
        return GateDecision(True, "addressed")
    if seconds_since_assistant is not None and seconds_since_assistant <= FOLLOWUP_WINDOW_S:
        return GateDecision(True, "followup_window")
    return GateDecision(False, "not_addressed")
