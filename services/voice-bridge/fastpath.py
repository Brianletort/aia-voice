"""Session state for the sub-second deterministic Home Assistant fast path."""
from __future__ import annotations

import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

Post = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]

FOLLOWUP_TTL_S = 30.0
_PRONOUN = re.compile(
    r"^(?:please\s+)?(?:turn|switch)\s+(?:it|that|them|those)\s+(on|off)(?:\s+please)?[.!?]*$|"
    r"^(?:please\s+)?(?:turn|switch)\s+(on|off)\s+(?:it|that|them|those)(?:\s+please)?[.!?]*$",
    re.IGNORECASE,
)


def resolve_pronoun(text: str, last_label: str | None) -> str:
    if not last_label:
        return text
    m = _PRONOUN.match(text.strip())
    if not m:
        return text
    state = (m.group(1) or m.group(2)).lower()
    return f"turn {state} {last_label}"


class FastPathSession:
    def __init__(self, post: Post, room: str | None = None) -> None:
        self._post = post
        self.room = room or None
        self._followup: dict[str, Any] | None = None
        self._followup_at = 0.0
        self._last_label: str | None = None

    @property
    def awaiting_answer(self) -> bool:
        return self._followup is not None and time.monotonic() - self._followup_at <= FOLLOWUP_TTL_S

    async def attempt(self, text: str) -> dict[str, Any] | None:
        try:
            if self.awaiting_answer:
                follow = self._followup
                self._followup = None
                out = await self._post("/v1/fastpath/followup", {"followup": follow, "text": text, "room": self.room})
                if out.get("handled"):
                    return self._remember(out)
            else:
                self._followup = None
            text = resolve_pronoun(text, self._last_label)
            out = await self._post("/v1/fastpath", {"text": text, "room": self.room})
            if out.get("handled"):
                return self._remember(out)
        except Exception:
            return None
        return None

    def _remember(self, out: dict[str, Any]) -> dict[str, Any]:
        if out.get("followup"):
            self._followup = out["followup"]
            self._followup_at = time.monotonic()
        if out.get("ok") and out.get("label"):
            self._last_label = str(out["label"])
        return out
