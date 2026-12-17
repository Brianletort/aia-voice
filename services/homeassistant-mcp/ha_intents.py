"""Deterministic spoken-command parser and sub-second fast path (zero LLM).

Returns `None` for anything ambiguous or non-device-related so the conversational
LLM handles it seamlessly. Physical security requests (doors, locks, garage,
alarms, cameras) NEVER execute here—they always flow to out-of-band confirmation.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ha_control import HomeController, load_config

_PREFIXES = (
    r"^(?:hey|ok|okay)?\s*(?:aia|a i a)\b[,.\s]*",
    r"^(?:please|kindly)\b[,.\s]*",
    r"^(?:can|could|would|will)\s+you\b[,.\s]*",
    r"^(?:go ahead and|just)\b\s*",
    r"^(?:i want you to|i'd like you to|i need you to)\b\s*",
)
_SUFFIX = r"[,.\s]*\b(?:please|for me|right now|now|thanks|thank you)\s*$"
_SECURITY = re.compile(r"\b(garage|door|doors|lock|locks|unlock|alarm|security|camera|cameras|gate)\b")
_CLIMATE_WORDS = re.compile(r"\b(thermostat|temperature|temp|heat|heating|a/?c|air conditioning|degrees|warmer|cooler|colder|hotter)\b")


@dataclass
class Intent:
    kind: str  # power | dim | climate_set | climate_delta | climate_query
    action: str = ""
    targets: tuple[str, ...] = ()
    value: float | None = None
    zone: str | None = None


def clean_text(text: str) -> str:
    t = text.lower().replace("\u2019", "'").replace("\u2018", "'").strip()
    t = re.sub(r"[?!.,;:]+$", "", t).strip()
    for _ in range(4):
        before = t
        for pat in _PREFIXES:
            t = re.sub(pat, "", t).strip()
        t = re.sub(_SUFFIX, "", t).strip()
        t = re.sub(r"[?!.,;:]+$", "", t).strip()
        if t == before:
            break
    return re.sub(r"\s+", " ", t)


def _split_targets(raw: str) -> tuple[str, ...]:
    parts = re.split(r"\s*(?:,|\band\b)\s*", raw)
    out = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        m = re.match(r"^(.+?)\s+in\s+(?:the\s+)?(.+)$", part)
        if m:
            where = m.group(2).strip()
            if where in ("here", "this room", "the room", "in here", "room"):
                part = m.group(1).strip()
            else:
                part = f"{where} {m.group(1).strip()}"
        out.append(part)
    return tuple(out)


def _find_zone(t: str, cfg: dict[str, Any]) -> str | None:
    for key in sorted((cfg.get("climate_zones") or {}), key=len, reverse=True):
        if re.search(rf"\b{re.escape(key)}\b", t):
            return key
    return None


def _amount(t: str) -> float:
    m = re.search(r"\bby\s+(\d{1,2})\b", t) or re.search(r"\b(\d{1,2})\s*(?:degrees?|deg)\b", t)
    if m:
        return float(m.group(1))
    if re.search(r"\b(?:a few|several)\b", t):
        return 3.0
    if re.search(r"\b(?:a lot|much|way)\b", t):
        return 4.0
    return 2.0


def _parse_climate(t: str, cfg: dict[str, Any]) -> Intent | None:
    if not _CLIMATE_WORDS.search(t) and not re.match(r"^how (?:warm|hot|cold) is it\b", t):
        return None
    zone = _find_zone(t, cfg)
    if re.match(r"^(?:what(?:'s|\s+is|\s+are|\s+temperature|\s+temp)\b|how (?:warm|hot|cold) is\b)", t):
        return Intent("climate_query", zone=zone)
    m = re.search(r"\b(?:to|at)\s+(\d{2,3})\b", t)
    if m and re.match(r"^(?:set|change|make|put|turn|bring)\b", t):
        value = float(m.group(1))
        if 50 <= value <= 110:
            return Intent("climate_set", value=value, zone=zone)
        return None
    sign = 0
    if re.search(r"\b(warmer|hotter|warm it up|heat it up|heat up|warm up)\b", t):
        sign = 1
    elif re.search(r"\b(cooler|colder|cool it down|cool down|chill)\b", t):
        sign = -1
    elif re.match(r"^(?:turn|bump|crank|raise|lower|increase|decrease|drop|reduce|bring)\b", t):
        if re.search(r"\b(?:up|raise|increase|higher)\b", t):
            sign = 1
        elif re.search(r"\b(?:down|lower|decrease|drop|reduce)\b", t):
            sign = -1
    if sign == 0:
        return None
    return Intent("climate_delta", value=sign * _amount(t), zone=zone)


def parse_intent(text: str, cfg: dict[str, Any] | None = None) -> Intent | None:
    cfg = cfg or load_config()
    t = clean_text(text)
    if not t or len(t.split()) > 24:
        return None
    if _SECURITY.search(t):
        return None

    climate = _parse_climate(t, cfg)
    if climate:
        return climate

    m = re.match(r"^(?:set|dim|turn|bring|put)\s+(.+?)\s+(?:to|at)\s+(\d{1,3})\s*(?:%|percent)?(?:\s+brightness)?$", t)
    if m:
        pct = int(m.group(2))
        if 1 <= pct <= 100:
            return Intent("dim", targets=_split_targets(m.group(1)), value=float(pct))
    m = re.match(r"^(dim|brighten)\s+(.+)$", t)
    if m:
        return Intent("dim", targets=_split_targets(m.group(2)), value=30.0 if m.group(1) == "dim" else 100.0)

    for pat, order in (
        (r"^(?:turn|switch|flip|put)\s+(on|off)\s+(.+)$", ("action", "target")),
        (r"^(?:turn|switch|flip)\s+(.+?)\s+(on|off)$", ("target", "action")),
        (r"^(?:shut|power)\s+(off|down)\s+(.+)$", ("action", "target")),
        (r"^(lights?)\s+(on|off)(?:\s+in\s+(?:the\s+)?(.+))?$", ("lights", "action", "where")),
    ):
        m = re.match(pat, t)
        if not m:
            continue
        g = dict(zip(order, m.groups()))
        action = g.get("action", "")
        action = "turn_off" if action in ("off", "down") else "turn_on"
        if "lights" in g:
            where = g.get("where")
            target = f"{where} lights" if where else "lights"
            return Intent("power", action=action, targets=(target,))
        target = g.get("target", "").strip()
        if target in ("everything", "it", "all", "them", "that"):
            return None
        return Intent("power", action=action, targets=_split_targets(target))
    return None


class FastPath:
    def __init__(self, controller: HomeController) -> None:
        self.controller = controller

    async def handle(self, text: str, room: str | None = None) -> dict[str, Any]:
        cfg = self.controller._config()
        intent = parse_intent(text, cfg)
        if intent is None:
            return {"handled": False}
        try:
            return {"handled": True, "kind": intent.kind, **await self._run(intent, room)}
        except Exception as exc:
            return {
                "handled": True,
                "kind": intent.kind,
                "ok": False,
                "status": "error",
                "error": type(exc).__name__,
                "spoken": "I couldn't reach Home Assistant just now.",
            }

    async def _run(self, intent: Intent, room: str | None) -> dict[str, Any]:
        c = self.controller
        if intent.kind == "climate_query":
            return await c.read_temperature(intent.zone, room)
        if intent.kind == "climate_set":
            return await c.adjust_climate(zone=intent.zone, target_f=intent.value, room=room)
        if intent.kind == "climate_delta":
            return await c.adjust_climate(zone=intent.zone, delta_f=intent.value, room=room)
        pct = int(intent.value) if intent.kind == "dim" and intent.value is not None else None
        act = "turn_on" if intent.kind == "dim" else intent.action
        outcomes = [await c.control_named(target, act, pct, room) for target in intent.targets]
        for out in outcomes:
            if not out.get("ok") and out.get("status") in ("none", "need_room", "ambiguous"):
                return out
        if len(outcomes) == 1:
            return outcomes[0]
        spoken = " ".join(o["spoken"] for o in outcomes)
        spoken = re.sub(r"(?<=\.) Done\. ", " ", spoken)
        return {
            "ok": all(o.get("ok") for o in outcomes),
            "status": "ok",
            "entity_ids": [e for o in outcomes for e in o.get("entity_ids", [])],
            "spoken": spoken,
        }

    async def followup(self, followup: dict[str, Any], text: str, room: str | None = None) -> dict[str, Any]:
        try:
            return await self.controller.handle_followup(followup, text, room)
        except Exception:
            return {"handled": False}
