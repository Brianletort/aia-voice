"""Name- and room-aware Home Assistant control with an explicit safety policy.

Pure-Python (stdlib only) so it can be unit tested without a live Home Assistant instance.
All Home Assistant I/O is injected (`ha_get`, `ha_service`, `ha_template`).

Safety policy:
- `light.*`: controllable except permanently blocked entity substrings
- `switch.*`: ONLY entities explicitly listed in `config["switches"]` allowlist
  (holiday trees, lamps, smart plugs). Infrastructure switches, pumps, routers,
  and child locks are unreachable.
- `climate.*`: bounded temperature setpoints (`60-82F` indoor, `104F` spa, `95F` pool)
- `lock.*`, `cover.*`, `alarm_control_panel.*`: NEVER handled here; strictly gated
  behind out-of-band tap-to-confirm (`homeassistant_security_propose`).
"""
from __future__ import annotations

import asyncio
import copy
import difflib
import json
import os
import pathlib
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

BLOCKED_ENTITY_SUBSTRINGS = ("child_lock", "sump_pump", "router", "credential", "modem", "ups_", "pdu_")
LIGHT_WORDS = {"light", "lights", "lamp", "lamps"}
STOP_WORDS = {"the", "a", "an", "my", "our"}

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


def _default_aliases_path() -> pathlib.Path:
    env_p = os.environ.get("HA_ALIASES_FILE", "").strip()
    if env_p:
        return pathlib.Path(env_p).expanduser()
    local_p = REPO_ROOT / "config" / "aliases.local.json"
    if local_p.exists():
        return local_p
    user_p = REPO_ROOT / "config" / "aliases.json"
    if user_p.exists():
        return user_p
    return REPO_ROOT / "config" / "aliases.example.json"


DEFAULT_CONFIG: dict[str, Any] = {
    "switches": {},
    "lights": {},
    "area_aliases": {},
    "climate_zones": {},
    "climate_labels": {},
    "default_climate_zone": "",
    "security_aliases": {
        "garage": "cover.garage_door",
        "garage door": "cover.garage_door",
    },
}

AREA_TEMPLATE = (
    "{% set ns = namespace(m={}) %}"
    "{% for s in states if s.domain in ['light','switch','climate','fan','scene','cover','media_player'] %}"
    "{% set a = area_name(s.entity_id) %}"
    "{% if a %}{% set ns.m = dict(ns.m, **{s.entity_id: a}) %}{% endif %}"
    "{% endfor %}{{ ns.m | tojson }}"
)

AFFIRMATIVE = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "do it", "please", "go ahead", "that one", "correct", "right", "sounds good"}
NEGATIVE = {"no", "nope", "nah", "never mind", "nevermind", "cancel", "dont", "stop", "forget it"}

HaGet = Callable[[str], Awaitable[Any]]
HaService = Callable[[str, str, dict[str, Any]], Awaitable[Any]]
HaTemplate = Callable[[str], Awaitable[str]]

_CONFIG_CACHE: dict[str, Any] = {"key": None, "data": None}


def _deep_merge(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: pathlib.Path | None = None) -> dict[str, Any]:
    """Load default empty policy merged with editable JSON aliases (auto-reloaded on mtime change)."""
    p = path or _default_aliases_path()
    mtime = p.stat().st_mtime if p.exists() else None
    key = (str(p), mtime)
    if _CONFIG_CACHE["key"] == key and _CONFIG_CACHE["data"] is not None:
        return _CONFIG_CACHE["data"]
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if mtime is not None:
        try:
            override = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(override, dict):
                _deep_merge(cfg, override)
        except (OSError, ValueError):
            pass
    _CONFIG_CACHE["key"], _CONFIG_CACHE["data"] = key, cfg
    return cfg


def norm(text: str) -> str:
    t = str(text).lower().replace("\u2019", "'").replace("&quot;", '"')
    t = re.sub(r"'s\b", "", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return " ".join(w for w in t.split() if w not in STOP_WORDS)


def clamp_temperature(entity_id: str, value: float) -> float:
    eid = entity_id.lower()
    if "spa" in eid:
        lo, hi = 60.0, 104.0
    elif "pool" in eid:
        lo, hi = 60.0, 95.0
    else:
        lo, hi = 60.0, 82.0
    return round(max(lo, min(hi, float(value))), 1)


@dataclass(frozen=True)
class Target:
    entity_id: str
    label: str
    domain: str
    area: str
    state: str


@dataclass
class Resolution:
    status: str  # ok | none | ambiguous | need_room
    targets: list[Target] = field(default_factory=list)
    label: str = ""
    suggestions: list[Target] = field(default_factory=list)
    options: list[list[Target]] = field(default_factory=list)


def build_candidates(states: list[dict[str, Any]], area_map: dict[str, str], config: dict[str, Any]) -> list[Target]:
    switches = config.get("switches", {})
    lights = config.get("lights", {})
    out: list[Target] = []
    for s in states:
        eid = str(s.get("entity_id", ""))
        domain = eid.split(".", 1)[0]
        if any(bad in eid for bad in BLOCKED_ENTITY_SUBSTRINGS):
            continue
        fname = str((s.get("attributes") or {}).get("friendly_name") or eid)
        if domain == "switch":
            entry = switches.get(eid)
            if not entry:
                continue
            label = entry.get("label") or fname
        elif domain == "light":
            label = (lights.get(eid) or {}).get("label") or fname
        elif domain in ("fan", "scene"):
            label = fname
        else:
            continue
        out.append(Target(eid, label, domain, area_map.get(eid, ""), str(s.get("state", ""))))
    return out


def _alias_index(config: dict[str, Any]) -> dict[str, set[str]]:
    idx: dict[str, set[str]] = {}
    for group in ("switches", "lights"):
        for eid, entry in (config.get(group) or {}).items():
            names = list(entry.get("aliases", []))
            if entry.get("label"):
                names.append(entry["label"])
            for n in names:
                idx.setdefault(norm(n), set()).add(eid)
    return idx


def match_areas(area_phrase: str, all_areas: list[str], config: dict[str, Any]) -> list[str]:
    ap = norm(area_phrase)
    if not ap:
        return []
    aliases = {norm(k): v for k, v in (config.get("area_aliases") or {}).items()}
    if ap in aliases:
        hit = [a for a in aliases[ap] if a in all_areas]
        if hit:
            return hit
    exact = [a for a in all_areas if norm(a) == ap]
    if exact:
        return exact
    return [a for a in all_areas if ap in norm(a).split()]


def _nearby_lights(query: str, lights: list[Target]) -> list[Target]:
    qtoks = {t for t in norm(query).split() if t not in LIGHT_WORDS}
    if not qtoks:
        return []
    out = []
    for c in lights:
        toks = set(norm(c.area).split()) | set(norm(c.label).split())
        if qtoks & toks:
            out.append(c)
    return out[:3]


def resolve(
    phrase: str,
    candidates: list[Target],
    area_map: dict[str, str],
    config: dict[str, Any],
    room: str | None = None,
) -> Resolution:
    p = norm(phrase)
    tokens = p.split()
    kind_light = any(t in LIGHT_WORDS for t in tokens)
    name = " ".join(t for t in tokens if t not in LIGHT_WORDS)
    all_areas = sorted({a for a in area_map.values() if a})
    lights = [c for c in candidates if c.domain == "light"]

    idx = _alias_index(config)
    for key in dict.fromkeys((p, name)):
        if key and key in idx:
            ts = [c for c in candidates if c.entity_id in idx[key]]
            if ts:
                return Resolution("ok", ts, label=ts[0].label if len(ts) == 1 else key)

    for key in dict.fromkeys((p, name)):
        if key:
            ts = [c for c in candidates if norm(c.label) == key]
            if ts:
                return Resolution("ok", ts, label=ts[0].label)

    if kind_light and name in ("", "all", "every"):
        if name in ("all", "every"):
            return Resolution("ok", lights, label="all lights")
        if room:
            areas = match_areas(room, all_areas, config)
            scoped = [c for c in lights if c.area in areas]
            if scoped:
                return Resolution("ok", scoped, label=f"{norm(room)} lights")
        return Resolution("need_room")

    if kind_light and name:
        areas = match_areas(name, all_areas, config)
        if areas:
            pool = [c for c in lights if c.area in areas]
            if pool:
                return Resolution("ok", pool, label=f"{name} lights")
            return Resolution("none", suggestions=_nearby_lights(name, lights))

    query = name or p
    if not query:
        return Resolution("none")
    qtoks = set(query.split())
    pool_all = lights if kind_light else candidates
    scored: list[tuple[float, Target]] = []
    for c in pool_all:
        label_n = norm(c.label)
        ltoks = set(label_n.split())
        atoks = set(norm(c.area).split())
        score = difflib.SequenceMatcher(None, query, label_n).ratio()
        if qtoks <= (ltoks | atoks) and (qtoks & ltoks):
            score = max(score, 0.9)
        scored.append((score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    if not scored or scored[0][0] < 0.8:
        return Resolution("none", suggestions=_nearby_lights(query, lights))
    best = scored[0][0]
    near = [c for s, c in scored if best - s <= 0.08]
    groups: dict[str, list[Target]] = {}
    for c in near:
        groups.setdefault(norm(c.label), []).append(c)
    if len(groups) == 1:
        only = next(iter(groups.values()))
        return Resolution("ok", only, label=only[0].label)
    return Resolution("ambiguous", options=list(groups.values()))


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _be(label: str, count: int) -> str:
    return "are" if count > 1 or label.endswith("s") else "is"


def _clean_phrase(phrase: str) -> str:
    return re.sub(r"^(?:the|a|an|my)\s+", "", phrase.strip().lower())


def _join_labels(labels: list[str]) -> str:
    if len(labels) <= 1:
        return "".join(labels)
    return ", ".join(labels[:-1]) + " or " + labels[-1]


class HomeController:
    """Executes name/room-based Home Assistant commands under the safety policy."""

    def __init__(
        self,
        ha_get: HaGet,
        ha_service: HaService,
        ha_template: HaTemplate,
        config_loader: Callable[[], dict[str, Any]] = load_config,
    ) -> None:
        self._get = ha_get
        self._svc = ha_service
        self._tpl = ha_template
        self._config = config_loader
        self._areas: dict[str, str] = {}
        self._areas_at = 0.0

    async def _area_map(self) -> dict[str, str]:
        if self._areas and time.monotonic() - self._areas_at < 60.0:
            return self._areas
        try:
            raw = await self._tpl(AREA_TEMPLATE)
            data = json.loads(raw)
            if isinstance(data, dict):
                self._areas, self._areas_at = {str(k): str(v) for k, v in data.items()}, time.monotonic()
        except Exception:
            pass
        return self._areas

    async def _snapshot(self) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
        states, areas = await asyncio.gather(self._get("/api/states"), self._area_map())
        return states, areas, self._config()

    async def resolve_phrase(self, phrase: str, room: str | None = None) -> dict[str, Any]:
        states, areas, cfg = await self._snapshot()
        res = resolve(phrase, build_candidates(states, areas, cfg), areas, cfg, room)
        return {
            "status": res.status,
            "label": res.label,
            "targets": [t.__dict__ for t in res.targets],
            "suggestions": [t.__dict__ for t in res.suggestions],
            "options": [[t.__dict__ for t in g] for g in res.options],
        }

    async def control_named(
        self,
        phrase: str,
        action: str,
        brightness_pct: int | None = None,
        room: str | None = None,
    ) -> dict[str, Any]:
        act = action.strip().lower()
        if act not in ("turn_on", "turn_off", "toggle"):
            raise ValueError("action must be 'turn_on', 'turn_off', or 'toggle'")
        states, areas, cfg = await self._snapshot()
        res = resolve(phrase, build_candidates(states, areas, cfg), areas, cfg, room)
        if res.status != "ok":
            return self._unresolved(res, phrase, act, brightness_pct)
        return await self._apply(res.targets, res.label, act, brightness_pct)

    async def execute(
        self,
        entity_ids: list[str],
        action: str,
        brightness_pct: int | None = None,
        label: str = "",
    ) -> dict[str, Any]:
        states, areas, cfg = await self._snapshot()
        wanted = set(entity_ids)
        targets = [c for c in build_candidates(states, areas, cfg) if c.entity_id in wanted]
        if not targets or len(targets) != len(wanted):
            return {"ok": False, "status": "denied", "spoken": "I'm not allowed to control that.", "entity_ids": []}
        return await self._apply(targets, label or targets[0].label, action, brightness_pct)

    async def _apply(self, targets: list[Target], label: str, act: str, brightness_pct: int | None) -> dict[str, Any]:
        desired = {"turn_on": "on", "turn_off": "off"}.get(act)
        be = _be(label, len(targets))
        results: list[dict[str, Any]] = []
        todo: list[Target] = []
        for t in targets:
            if t.state in ("unavailable", "unknown"):
                results.append({"entity_id": t.entity_id, "status": "offline"})
            elif desired and t.state == desired and brightness_pct is None:
                results.append({"entity_id": t.entity_id, "status": "already"})
            else:
                todo.append(t)

        async def call(t: Target) -> dict[str, Any]:
            payload: dict[str, Any] = {"entity_id": t.entity_id}
            service = "turn_on" if t.domain == "scene" else act
            if t.domain == "light" and act == "turn_on" and brightness_pct is not None:
                payload["brightness_pct"] = max(1, min(100, int(brightness_pct)))
            try:
                await self._svc(t.domain, service, payload)
                return {"entity_id": t.entity_id, "status": "ok"}
            except Exception as exc:
                return {"entity_id": t.entity_id, "status": "error", "error": type(exc).__name__}

        if todo:
            results.extend(await asyncio.gather(*(call(t) for t in todo)))
        statuses = [r["status"] for r in results]
        ok_n = statuses.count("ok")
        if ok_n == 0 and "error" in statuses:
            spoken = "I couldn't reach Home Assistant just now."
        elif ok_n == 0 and all(s == "offline" for s in statuses):
            spoken = f"{_cap(label)} {be} offline right now."
        elif ok_n == 0 and all(s == "already" for s in statuses):
            spoken = f"{_cap(label)} {be} already {desired}."
        elif targets and targets[0].domain == "scene":
            spoken = f"Done. Activated {label}."
        elif brightness_pct is not None and act == "turn_on":
            spoken = f"Done. {_cap(label)} at {max(1, min(100, int(brightness_pct)))} percent."
        else:
            state_word = desired or "toggled"
            spoken = f"Done. {_cap(label)} {be} {state_word}."
            skipped = statuses.count("offline") + statuses.count("error")
            if skipped:
                spoken = f"Done, though {skipped} didn't respond."
        return {
            "ok": ok_n > 0 or "already" in statuses,
            "status": "ok" if ok_n else ("already" if "already" in statuses else "failed"),
            "label": label,
            "entity_ids": [t.entity_id for t in targets],
            "results": results,
            "spoken": spoken,
        }

    def _unresolved(self, res: Resolution, phrase: str, act: str, brightness_pct: int | None) -> dict[str, Any]:
        ph = _clean_phrase(phrase)
        base = {"ok": False, "status": res.status, "entity_ids": []}
        if res.status == "need_room":
            return {
                **base,
                "spoken": "Which room?",
                "followup": {"type": "room", "action": act, "brightness_pct": brightness_pct},
            }
        if res.status == "ambiguous":
            labels = [g[0].label for g in res.options[:3]]
            return {
                **base,
                "spoken": f"Which one: {_join_labels(labels)}?",
                "followup": {
                    "type": "choose",
                    "action": act,
                    "brightness_pct": brightness_pct,
                    "options": [
                        {"label": g[0].label, "entity_ids": [t.entity_id for t in g]} for g in res.options[:3]
                    ],
                },
            }
        if res.suggestions:
            first = res.suggestions[0]
            same = [t for t in res.suggestions if t.label == first.label]
            where = f"{first.area} has the {first.label}." if first.area else f"I do have the {first.label}."
            return {
                **base,
                "spoken": f"I don't see a {ph} in Home Assistant. {where} Want that one?",
                "followup": {
                    "type": "confirm",
                    "action": act,
                    "brightness_pct": brightness_pct,
                    "label": first.label,
                    "entity_ids": [t.entity_id for t in same],
                },
            }
        return {**base, "spoken": f"I couldn't find {ph} in Home Assistant."}

    async def handle_followup(self, followup: dict[str, Any], text: str, room: str | None = None) -> dict[str, Any]:
        ftype = followup.get("type")
        t = norm(text)
        act = followup.get("action", "turn_on")
        bright = followup.get("brightness_pct")
        if ftype == "confirm":
            if t in AFFIRMATIVE or t.startswith(("yes", "yeah", "sure", "go ahead")):
                return {"handled": True, **await self.execute(followup["entity_ids"], act, bright, followup.get("label", ""))}
            if t in NEGATIVE or t.startswith(("no ", "nope", "nah", "never mind")):
                return {"handled": True, "ok": True, "status": "cancelled", "spoken": "Okay, leaving it.", "entity_ids": []}
            return {"handled": False}
        if ftype == "choose":
            options = followup.get("options", [])
            ordinals = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2}
            for word, i in ordinals.items():
                if word in t.split() and i < len(options):
                    o = options[i]
                    return {"handled": True, **await self.execute(o["entity_ids"], act, bright, o["label"])}
            best, best_score = None, 0.0
            for o in options:
                ln = norm(o["label"])
                score = 1.0 if (t and (t in ln or ln in t)) else difflib.SequenceMatcher(None, t, ln).ratio()
                if score > best_score:
                    best, best_score = o, score
            if best and best_score >= 0.6:
                return {"handled": True, **await self.execute(best["entity_ids"], act, bright, best["label"])}
            return {"handled": False}
        if ftype == "room":
            out = await self.control_named(f"{text} lights", act, bright, room=None)
            if out.get("status") in ("none", "need_room", "ambiguous"):
                return {"handled": False}
            return {"handled": True, **out}
        return {"handled": False}

    async def _resolve_zone_entity(self, zone: str | None, room: str | None, cfg: dict[str, Any]) -> str:
        zones = {norm(k): v for k, v in (cfg.get("climate_zones") or {}).items()}
        for key in (zone, room, cfg.get("default_climate_zone")):
            if key and norm(key) in zones:
                return zones[norm(key)]
        if not zone:
            states = await self._get("/api/states")
            indoor = [
                str(s["entity_id"])
                for s in states
                if str(s.get("entity_id", "")).startswith("climate.")
                and "spa" not in str(s.get("entity_id", "")).lower()
                and "pool" not in str(s.get("entity_id", "")).lower()
            ]
            if len(indoor) == 1:
                return indoor[0]
        raise ValueError(f"Unknown thermostat zone '{zone or room}'")

    async def adjust_climate(
        self,
        zone: str | None = None,
        delta_f: float | None = None,
        target_f: float | None = None,
        hvac_mode: str | None = None,
        room: str | None = None,
    ) -> dict[str, Any]:
        cfg = self._config()
        try:
            entity = await self._resolve_zone_entity(zone, room, cfg)
        except ValueError:
            return {"ok": False, "status": "none", "spoken": f"I don't know a thermostat called {zone or room}.", "entity_ids": []}
        label = (cfg.get("climate_labels") or {}).get(entity, entity.split(".", 1)[1].replace("_", " "))
        state = await self._get(f"/api/states/{entity}")
        attrs = state.get("attributes") or {}
        if hvac_mode:
            mode = hvac_mode.strip().lower()
            if mode not in ("heat", "cool", "heat_cool", "auto", "off"):
                raise ValueError(f"Unsupported hvac_mode '{hvac_mode}'")
            await self._svc("climate", "set_hvac_mode", {"entity_id": entity, "hvac_mode": mode})
        new_target: float | None = None
        if target_f is not None:
            new_target = clamp_temperature(entity, target_f)
        elif delta_f is not None:
            current = attrs.get("temperature")
            if current is None:
                return {"ok": False, "status": "failed", "spoken": f"The {label} thermostat has no set point to adjust.", "entity_ids": [entity]}
            new_target = clamp_temperature(entity, float(current) + float(delta_f))
        if new_target is not None:
            await self._svc("climate", "set_temperature", {"entity_id": entity, "temperature": new_target})
        shown = int(new_target) if new_target is not None and float(new_target).is_integer() else new_target
        if new_target is None and hvac_mode:
            spoken = f"The {label} thermostat is set to {hvac_mode}."
        elif delta_f is not None and delta_f > 0:
            spoken = f"Warming the {label} to {shown}."
        elif delta_f is not None and delta_f < 0:
            spoken = f"Cooling the {label} to {shown}."
        else:
            spoken = f"The {label} is set to {shown}."
        return {"ok": True, "status": "ok", "entity_ids": [entity], "target_f": new_target, "spoken": spoken}

    async def read_temperature(self, zone: str | None = None, room: str | None = None) -> dict[str, Any]:
        cfg = self._config()
        labels = cfg.get("climate_labels") or {}
        if zone or room:
            try:
                entities = [await self._resolve_zone_entity(zone, room, cfg)]
            except ValueError:
                return {"ok": False, "status": "none", "spoken": f"I don't know a thermostat called {zone or room}.", "entity_ids": []}
        elif labels:
            entities = [e for e in labels if "spa" not in e and "pool" not in e]
        else:
            states = await self._get("/api/states")
            entities = [
                str(s["entity_id"])
                for s in states
                if str(s.get("entity_id", "")).startswith("climate.")
                and "spa" not in str(s.get("entity_id", "")).lower()
                and "pool" not in str(s.get("entity_id", "")).lower()
            ]
        parts = []
        for e in entities:
            st = await self._get(f"/api/states/{e}")
            a = st.get("attributes") or {}
            cur, tgt = a.get("current_temperature"), a.get("temperature")
            if cur is None:
                continue
            disp = labels.get(e) or (a.get("friendly_name") or e.split(".", 1)[1].replace("_", " "))
            parts.append(
                f"{_cap(disp)} is {int(round(float(cur)))}, set to {int(round(float(tgt)))}"
                if tgt is not None
                else f"{_cap(disp)} is {int(round(float(cur)))}"
            )
        spoken = ". ".join(parts) + "." if parts else "I couldn't read the thermostats."
        return {"ok": bool(parts), "status": "ok" if parts else "failed", "entity_ids": entities, "spoken": spoken}
