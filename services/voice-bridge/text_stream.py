"""Streaming tag extractor (`<drawer>`, `<confirm/>`, `<escalate_deep>`, `<think>`) and clause chunker."""
from __future__ import annotations

import dataclasses
import re
from typing import Literal


@dataclasses.dataclass
class ParsedVoiceEvent:
    kind: Literal["speak_clause", "drawer", "confirm", "escalate_deep"]
    text: str = ""
    confirm_id: str = ""
    label: str = ""


_TAG_SPECS = (
    ("drawer", "<drawer>", "</drawer>"),
    ("escalate_deep", "<escalate_deep>", "</escalate_deep>"),
    ("think", "<think>", "</think>"),
)

_CONFIRM_SELF_CLOSING_RE = re.compile(
    r'<confirm\b((?:[^>"\']|"[^"]*"|\'[^\']*\')*)/?>', re.IGNORECASE | re.DOTALL
)
_ATTR_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_MULTI_SPACE_RE = re.compile(r"\s+")
_CLAUSE_SPLIT_RE = re.compile(r"^(.{22,}?(?:[.?!;:](?=\s|$)|,\s|\u2014\s))(.*)$", re.DOTALL)


def normalize_for_speech(raw: str) -> str:
    """Strip markdown/URLs/symbols into clean, natural spoken prose."""
    s = _CODE_FENCE_RE.sub(" ", raw)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = re.sub(r"[`*_#~>]", "", s)
    s = re.sub(r"\b(\d+)\s*°\s*F\b", r"\1 degrees", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d+)\s*°\s*C\b", r"\1 degrees Celsius", s, flags=re.IGNORECASE)
    s = re.sub(r"\b(\d+)\s*%", r"\1 percent", s)
    s = re.sub(r"\bRAG\b", "rag", s)
    s = re.sub(r"https?://\S+", "", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s


class StreamVoiceParser:
    """Streams token deltas into clean spoken clauses while separating silent visual artifacts."""

    def __init__(self) -> None:
        self._buf = ""
        self._active_tag: tuple[str, str] | None = None
        self._tag_accum = ""
        self._speech_buf = ""

    def feed(self, delta: str) -> list[ParsedVoiceEvent]:
        if not delta:
            return []
        self._buf += delta
        out: list[ParsedVoiceEvent] = []
        self._drain(out, final=False)
        return out

    def flush(self) -> list[ParsedVoiceEvent]:
        out: list[ParsedVoiceEvent] = []
        self._drain(out, final=True)
        if self._active_tag is not None:
            kind, _ = self._active_tag
            if kind in ("drawer", "escalate_deep") and self._tag_accum.strip():
                out.append(ParsedVoiceEvent(kind=kind, text=self._tag_accum.strip()))
            self._active_tag = None
            self._tag_accum = ""
        cleaned = normalize_for_speech(self._speech_buf)
        self._speech_buf = ""
        if cleaned:
            out.append(ParsedVoiceEvent(kind="speak_clause", text=cleaned))
        return out

    def _drain(self, out: list[ParsedVoiceEvent], final: bool) -> None:
        while self._buf:
            if self._active_tag is not None:
                kind, close_tag = self._active_tag
                idx = self._buf.find(close_tag)
                if idx != -1:
                    self._tag_accum += self._buf[:idx]
                    self._buf = self._buf[idx + len(close_tag) :]
                    payload = self._tag_accum.strip()
                    if kind in ("drawer", "escalate_deep") and payload:
                        out.append(ParsedVoiceEvent(kind=kind, text=payload))
                    self._active_tag = None
                    self._tag_accum = ""
                    continue
                keep = len(close_tag) - 1 if not final else 0
                if len(self._buf) > keep:
                    cut = len(self._buf) - keep
                    self._tag_accum += self._buf[:cut]
                    self._buf = self._buf[cut:]
                break

            m_conf = _CONFIRM_SELF_CLOSING_RE.search(self._buf)
            earliest_idx = -1
            earliest_kind = ""
            earliest_open = ""
            earliest_close = ""

            for kind, open_tag, close_tag in _TAG_SPECS:
                pos = self._buf.find(open_tag)
                if pos != -1 and (earliest_idx == -1 or pos < earliest_idx):
                    earliest_idx = pos
                    earliest_kind = kind
                    earliest_open = open_tag
                    earliest_close = close_tag

            if m_conf and (earliest_idx == -1 or m_conf.start() < earliest_idx):
                self._push_speech(self._buf[: m_conf.start()], out)
                attrs = dict(_ATTR_RE.findall(m_conf.group(1)))
                cid = attrs.get("id") or attrs.get("action") or "pending"
                lbl = attrs.get("label") or attrs.get("summary") or cid
                out.append(ParsedVoiceEvent(kind="confirm", confirm_id=cid, label=lbl))
                self._buf = self._buf[m_conf.end() :]
                continue

            if earliest_idx != -1:
                self._push_speech(self._buf[:earliest_idx], out)
                self._buf = self._buf[earliest_idx + len(earliest_open) :]
                self._active_tag = (earliest_kind, earliest_close)
                self._tag_accum = ""
                continue

            lt = self._buf.rfind("<")
            if not final and lt != -1 and (len(self._buf) - lt) < 200:
                if lt > 0:
                    self._push_speech(self._buf[:lt], out)
                    self._buf = self._buf[lt:]
                break

            self._push_speech(self._buf, out)
            self._buf = ""

    def _push_speech(self, chunk: str, out: list[ParsedVoiceEvent]) -> None:
        if not chunk:
            return
        self._speech_buf += chunk
        while True:
            m = _CLAUSE_SPLIT_RE.match(self._speech_buf)
            if not m:
                break
            clause_raw, rest = m.group(1), m.group(2)
            cleaned = normalize_for_speech(clause_raw)
            self._speech_buf = rest
            if cleaned:
                out.append(ParsedVoiceEvent(kind="speak_clause", text=cleaned))
