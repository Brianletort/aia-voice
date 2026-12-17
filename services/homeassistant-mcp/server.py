"""Governed Home Assistant MCP Server + Sub-Second Deterministic Fast Path.

Exposes curated MCP tools over Streamable HTTP (`/mcp`) alongside:
- `POST /v1/fastpath` & `POST /v1/fastpath/followup` (zero-LLM deterministic control)
- `GET /pending` & `POST /confirm/{confirm_id}` (out-of-band physical security confirmation)
"""
from __future__ import annotations

import hmac
import ipaddress
import os
import pathlib
import secrets
import sys
import time
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from ha_control import (  # noqa: E402
    BLOCKED_ENTITY_SUBSTRINGS,
    HomeController,
    clamp_temperature,
    load_config,
)
from ha_intents import FastPath  # noqa: E402

READ_DOMAINS = {
    "light",
    "climate",
    "fan",
    "scene",
    "cover",
    "media_player",
    "weather",
    "person",
    "sensor",
    "binary_sensor",
    "camera",
    "lock",
    "alarm_control_panel",
}


def _load_ha_credentials() -> tuple[str, str]:
    ha_url = os.environ.get("HA_BASE_URL", "http://127.0.0.1:8123").strip().rstrip("/")
    ha_token = os.environ.get("HA_TOKEN", "").strip()
    env_path_str = os.environ.get("HA_ENV_FILE", "").strip()
    if (not ha_token) and env_path_str:
        env_file = pathlib.Path(env_path_str).expanduser()
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip('"').strip("'")
                    if k == "HA_TOKEN" and not ha_token:
                        ha_token = v
                    elif k == "HA_BASE_URL" and ha_url == "http://127.0.0.1:8123":
                        ha_url = v.rstrip("/")
    if "homeassistant:" in ha_url:
        ha_url = "http://127.0.0.1:8123"
    return ha_url, ha_token


HA_BASE_URL, HA_TOKEN = _load_ha_credentials()
MCP_BEARER_TOKEN = os.environ.get("HOMEASSISTANT_MCP_TOKEN", "").strip()
ALLOW_LAN_CLIENTS = os.environ.get("ALLOW_LAN_CLIENTS", "false").strip().lower() in ("1", "true", "yes")

PENDING_SECURITY_ACTIONS: dict[str, dict[str, Any]] = {}
PROPOSAL_TTL_SECONDS = 300.0


def _sweep_expired() -> None:
    now = time.time()
    expired = [k for k, v in PENDING_SECURITY_ACTIONS.items() if now > v["expires_at"]]
    for k in expired:
        PENDING_SECURITY_ACTIONS.pop(k, None)


def _check_safe_entity(entity_id: str, expected_domain: str) -> None:
    eid = entity_id.strip().lower()
    if not eid.startswith(f"{expected_domain}."):
        raise ValueError(f"Entity '{entity_id}' must belong to domain '{expected_domain}.*'")
    for bad in BLOCKED_ENTITY_SUBSTRINGS:
        if bad in eid:
            raise ValueError(f"Entity '{entity_id}' is permanently blocked by safety policy.")


async def _ha_get(path: str) -> Any:
    if not HA_TOKEN:
        raise RuntimeError("HA_TOKEN is not configured")
    async with httpx.AsyncClient(timeout=8.0) as client:
        r = await client.get(
            f"{HA_BASE_URL}{path}",
            headers={"Authorization": f"Bearer {HA_TOKEN}"},
        )
        r.raise_for_status()
        return r.json()


async def _ha_service(domain: str, service: str, payload: dict[str, Any]) -> Any:
    if not HA_TOKEN:
        raise RuntimeError("HA_TOKEN is not configured")
    async with httpx.AsyncClient(timeout=10.0) as client:
        r = await client.post(
            f"{HA_BASE_URL}/api/services/{domain}/{service}",
            headers={
                "Authorization": f"Bearer {HA_TOKEN}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        r.raise_for_status()
        return r.json()


async def _ha_template(template: str) -> str:
    if not HA_TOKEN:
        raise RuntimeError("HA_TOKEN is not configured")
    async with httpx.AsyncClient(timeout=8.0) as client:
        r = await client.post(
            f"{HA_BASE_URL}/api/template",
            headers={"Authorization": f"Bearer {HA_TOKEN}", "Content-Type": "application/json"},
            json={"template": template},
        )
        r.raise_for_status()
        return r.text


def _controller() -> HomeController:
    return HomeController(
        lambda path: _ha_get(path),
        lambda domain, service, payload: _ha_service(domain, service, payload),
        lambda template: _ha_template(template),
    )


CONTROLLER = _controller()
FAST_PATH = FastPath(CONTROLLER)

mcp = FastMCP(
    "homeassistant",
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


@mcp.tool()
async def homeassistant_get_overview() -> dict[str, Any]:
    """Return a concise spoken-ready snapshot of home thermostats, lights on, allowlisted switches on, covers, weather, and presence."""
    states = await _ha_get("/api/states")
    allow_switches = load_config().get("switches") or {}
    climate = []
    lights_on = []
    switches_on = []
    lights_off_count = 0
    covers = []
    people = []
    weather = None
    active_media = []

    for s in states:
        eid = s.get("entity_id", "")
        domain = eid.split(".", 1)[0]
        st = s.get("state")
        attrs = s.get("attributes") or {}
        fname = attrs.get("friendly_name", eid)

        if domain == "climate":
            climate.append(
                {
                    "entity_id": eid,
                    "name": fname,
                    "mode": st,
                    "current_temperature": attrs.get("current_temperature"),
                    "target_temperature": attrs.get("temperature"),
                }
            )
        elif domain == "light":
            if st == "on":
                b = attrs.get("brightness")
                lights_on.append(
                    {
                        "entity_id": eid,
                        "name": fname,
                        "brightness_pct": round((b / 255) * 100) if isinstance(b, (int, float)) else 100,
                    }
                )
            else:
                lights_off_count += 1
        elif domain == "switch" and eid in allow_switches and st == "on":
            switches_on.append({"entity_id": eid, "name": allow_switches[eid].get("label") or fname})
        elif domain == "cover":
            covers.append({"entity_id": eid, "name": fname, "state": st})
        elif domain == "person":
            people.append({"name": fname, "state": st})
        elif domain == "weather" and weather is None:
            weather = {
                "condition": st,
                "temperature": attrs.get("temperature"),
                "humidity": attrs.get("humidity"),
                "wind_speed": attrs.get("wind_speed"),
            }
        elif domain == "media_player" and st == "playing":
            active_media.append({"entity_id": eid, "name": fname, "media_title": attrs.get("media_title")})

    return {
        "weather": weather,
        "people": people,
        "climate": climate,
        "lights_on": lights_on,
        "switches_on": switches_on,
        "lights_off_count": lights_off_count,
        "covers": covers,
        "active_media": active_media,
    }


@mcp.tool()
async def homeassistant_query_entities(
    domain: str = "",
    search: str = "",
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Search Home Assistant entity states across safe read domains plus allowlisted smart switches."""
    states = await _ha_get("/api/states")
    dom = domain.strip().lower()
    q = search.strip().lower()
    allow_switches = load_config().get("switches") or {}
    results: list[dict[str, Any]] = []
    for s in states:
        eid = s.get("entity_id", "")
        d = eid.split(".", 1)[0]
        if d == "switch":
            if eid not in allow_switches:
                continue
        elif d not in READ_DOMAINS:
            continue
        if dom and d != dom:
            continue
        attrs = s.get("attributes") or {}
        fname = str(attrs.get("friendly_name", ""))
        alias_blob = " ".join((allow_switches.get(eid) or {}).get("aliases", [])).lower()
        if q and q not in eid.lower() and q not in fname.lower() and q not in alias_blob:
            continue
        results.append(
            {
                "entity_id": eid,
                "name": (allow_switches.get(eid) or {}).get("label") or fname or eid,
                "state": s.get("state"),
                "unit": attrs.get("unit_of_measurement"),
                "current_temperature": attrs.get("current_temperature"),
                "target_temperature": attrs.get("temperature"),
                "brightness": attrs.get("brightness"),
            }
        )
        if len(results) >= max(1, min(limit, 60)):
            break
    return results


@mcp.tool()
async def homeassistant_control_light(
    entity_id: str,
    action: str,
    brightness_pct: int | None = None,
) -> dict[str, Any]:
    """Immediately turn on, turn off, or dim a Home Assistant light.* entity."""
    _check_safe_entity(entity_id, "light")
    act = action.strip().lower()
    if act not in ("turn_on", "turn_off", "toggle"):
        raise ValueError("action must be 'turn_on', 'turn_off', or 'toggle'")
    payload: dict[str, Any] = {"entity_id": entity_id}
    if act == "turn_on" and brightness_pct is not None:
        payload["brightness_pct"] = max(1, min(100, int(brightness_pct)))
    await _ha_service("light", act, payload)
    return {"ok": True, "entity_id": entity_id, "action": act, "brightness_pct": payload.get("brightness_pct")}


@mcp.tool()
async def homeassistant_control_switch(
    entity_id: str,
    action: Literal["turn_on", "turn_off", "toggle"],
) -> dict[str, Any]:
    """Control an allowlisted Home Assistant switch.* entity (trees, lamps, holiday plugs). Infrastructure switches are rejected."""
    _check_safe_entity(entity_id, "switch")
    allow_switches = load_config().get("switches") or {}
    if entity_id.strip() not in allow_switches:
        raise ValueError(f"Switch '{entity_id}' is not in the configured switches allowlist.")
    act = action.strip().lower()
    await _ha_service("switch", act, {"entity_id": entity_id.strip()})
    return {"ok": True, "entity_id": entity_id.strip(), "action": act}


@mcp.tool()
async def homeassistant_control_named(
    name: str,
    action: Literal["turn_on", "turn_off", "toggle"],
    brightness_pct: int | None = None,
    room: str = "",
) -> dict[str, Any]:
    """Control lights or allowlisted smart plugs by spoken name or room (resolves aliases and areas automatically)."""
    return await CONTROLLER.control_named(name, action, brightness_pct, room or None)


@mcp.tool()
async def homeassistant_resolve(name: str, room: str = "") -> dict[str, Any]:
    """Resolve a spoken device or room name to Home Assistant targets without changing state."""
    return await CONTROLLER.resolve_phrase(name, room or None)


@mcp.tool()
async def homeassistant_adjust_climate(
    zone: str = "",
    delta_f: float | None = None,
    target_f: float | None = None,
    hvac_mode: str | None = None,
    room: str = "",
) -> dict[str, Any]:
    """Adjust a thermostat by zone name using delta_f ('warmer/cooler') or target_f within safe bounds."""
    return await CONTROLLER.adjust_climate(
        zone=zone or None, delta_f=delta_f, target_f=target_f, hvac_mode=hvac_mode, room=room or None
    )


@mcp.tool()
async def homeassistant_read_temperature(zone: str = "", room: str = "") -> dict[str, Any]:
    """Read current and set temperature for a zone (empty zone reads all indoor thermostats)."""
    return await CONTROLLER.read_temperature(zone or None, room or None)


@mcp.tool()
async def homeassistant_set_climate(
    entity_id: str,
    temperature_f: float | None = None,
    hvac_mode: str | None = None,
) -> dict[str, Any]:
    """Adjust a Home Assistant climate.* thermostat within safe bounds (60-82F indoor HVAC; up to 104F for spa)."""
    _check_safe_entity(entity_id, "climate")
    applied: dict[str, Any] = {"entity_id": entity_id}
    if hvac_mode:
        mode = hvac_mode.strip().lower()
        if mode not in ("heat", "cool", "heat_cool", "auto", "off"):
            raise ValueError(f"Unsupported hvac_mode '{hvac_mode}'")
        await _ha_service("climate", "set_hvac_mode", {"entity_id": entity_id, "hvac_mode": mode})
        applied["hvac_mode"] = mode
    if temperature_f is not None:
        clamped = clamp_temperature(entity_id, float(temperature_f))
        await _ha_service("climate", "set_temperature", {"entity_id": entity_id, "temperature": clamped})
        applied["temperature_f"] = clamped
    return {"ok": True, **applied}


@mcp.tool()
async def homeassistant_control_fan(
    entity_id: str,
    action: str,
    percentage: int | None = None,
) -> dict[str, Any]:
    """Control an interior fan.* entity (turn_on, turn_off, set_percentage)."""
    _check_safe_entity(entity_id, "fan")
    act = action.strip().lower()
    if act == "turn_off":
        await _ha_service("fan", "turn_off", {"entity_id": entity_id})
    elif act in ("turn_on", "set_percentage"):
        payload: dict[str, Any] = {"entity_id": entity_id}
        if percentage is not None:
            payload["percentage"] = max(0, min(100, int(percentage)))
        await _ha_service("fan", "turn_on" if percentage is None else "set_percentage", payload)
    else:
        raise ValueError("action must be 'turn_on', 'turn_off', or 'set_percentage'")
    return {"ok": True, "entity_id": entity_id, "action": act, "percentage": percentage}


@mcp.tool()
async def homeassistant_activate_scene(entity_id: str) -> dict[str, Any]:
    """Activate a safe Home Assistant scene.* entity."""
    _check_safe_entity(entity_id, "scene")
    await _ha_service("scene", "turn_on", {"entity_id": entity_id})
    return {"ok": True, "entity_id": entity_id, "action": "turn_on"}


@mcp.tool()
async def homeassistant_control_media(
    entity_id: str,
    action: str,
    volume_level: float | None = None,
) -> dict[str, Any]:
    """Control media_player.* playback (media_play, media_pause, media_stop, turn_off, turn_on, volume_set capped at 0.80)."""
    _check_safe_entity(entity_id, "media_player")
    act = action.strip().lower()
    allowed = {"media_play", "media_pause", "media_stop", "turn_off", "turn_on", "volume_set"}
    if act not in allowed:
        raise ValueError(f"action must be one of {sorted(allowed)}")
    payload: dict[str, Any] = {"entity_id": entity_id}
    if act == "volume_set":
        if volume_level is None:
            raise ValueError("volume_level (0.0 to 0.8) required for volume_set")
        payload["volume_level"] = round(max(0.0, min(0.80, float(volume_level))), 2)
    await _ha_service("media_player", act, payload)
    return {"ok": True, **payload, "action": act}


@mcp.tool()
async def homeassistant_security_propose(
    entity_id: str,
    action: Literal["open_cover", "close_cover", "lock", "unlock", "alarm_arm_home", "alarm_arm_away", "open", "close"],
) -> dict[str, Any]:
    """Stage a physical-security action (cover.*, lock.*, alarm_control_panel.*) for out-of-band tap-to-confirm. Disarming alarms by voice is permanently denied."""
    _sweep_expired()
    eid = entity_id.strip().lower()
    act = action.strip().lower()
    if "disarm" in act or "disable" in act:
        raise ValueError("Disarming or disabling security alarms by voice is permanently prohibited.")

    sec_aliases = {k.lower(): v for k, v in (load_config().get("security_aliases") or {}).items()}
    if eid in sec_aliases:
        eid = sec_aliases[eid]
    elif eid in ("garage_door", "garage", "garage-door"):
        eid = "cover.garage_door"

    domain = eid.split(".", 1)[0]
    if domain == "cover" and act == "open":
        act = "open_cover"
    elif domain == "cover" and act == "close":
        act = "close_cover"

    valid_pairs = {
        ("cover", "open_cover"),
        ("cover", "close_cover"),
        ("lock", "lock"),
        ("lock", "unlock"),
        ("alarm_control_panel", "alarm_arm_home"),
        ("alarm_control_panel", "alarm_arm_away"),
    }
    if (domain, act) not in valid_pairs:
        raise ValueError(
            f"Unsupported security action '{act}' for '{eid}'. Valid examples: "
            f"('cover.garage_door', 'open_cover'), ('lock.<name>', 'lock'), ('alarm_control_panel.<name>', 'alarm_arm_home')."
        )

    confirm_id = f"sec_{secrets.token_urlsafe(10)}"
    label = f"{act.replace('_', ' ').title()} -> {eid}"
    PENDING_SECURITY_ACTIONS[confirm_id] = {
        "confirm_id": confirm_id,
        "domain": domain,
        "service": act,
        "entity_id": eid,
        "label": label,
        "expires_at": time.time() + PROPOSAL_TTL_SECONDS,
    }
    return {
        "staged": True,
        "executed": False,
        "confirm_id": confirm_id,
        "label": label,
        "ttl_seconds": int(PROPOSAL_TTL_SECONDS),
        "voice_instruction": (
            f"Tell the user you staged '{label}' and ask them to tap Confirm on screen. "
            f'Include <confirm id="{confirm_id}" label="{label}"/> at the end of your reply.'
        ),
    }


def _is_allowed_peer(host: str) -> bool:
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_loopback or (ip in ipaddress.ip_network("100.64.0.0/10")):
            return True
        if ALLOW_LAN_CLIENTS and ip.is_private:
            return True
        return False
    except ValueError:
        return host in ("localhost", "testclient")


mcp_http_app = mcp.streamable_http_app()
app = FastAPI(title="AIA Governed Home Assistant MCP", lifespan=mcp_http_app.router.lifespan_context)


@app.middleware("http")
async def _auth_middleware(request: Request, call_next):
    client_host = request.client.host if request.client else ""
    if not _is_allowed_peer(client_host):
        return JSONResponse({"detail": "Tailnet, loopback, or permitted LAN peer required"}, status_code=403)
    if request.url.path == "/health":
        return await call_next(request)
    if MCP_BEARER_TOKEN:
        auth = request.headers.get("authorization", "")
        expected = f"Bearer {MCP_BEARER_TOKEN}"
        if not hmac.compare_digest(auth.encode(), expected.encode()):
            return JSONResponse({"detail": "Invalid or missing Bearer token"}, status_code=401)
    return await call_next(request)


@app.get("/health")
async def health() -> dict[str, Any]:
    _sweep_expired()
    return {
        "ok": True,
        "service": "homeassistant-mcp",
        "ha_base_url": HA_BASE_URL,
        "ha_token_present": bool(HA_TOKEN),
        "pending_confirmations": len(PENDING_SECURITY_ACTIONS),
    }


@app.get("/pending")
async def list_pending_security_actions() -> dict[str, Any]:
    _sweep_expired()
    return {"items": list(PENDING_SECURITY_ACTIONS.values())}


@app.post("/confirm/{confirm_id}")
async def execute_confirmed_security_action(confirm_id: str, decision: str = "approve") -> dict[str, Any]:
    """Out-of-band confirmation endpoint invoked ONLY by the authenticated UI tap-to-confirm sheet."""
    _sweep_expired()
    item = PENDING_SECURITY_ACTIONS.pop(confirm_id, None)
    if item is None:
        raise HTTPException(status_code=404, detail="Confirmation expired or not found")
    if decision.lower() != "approve":
        return {"ok": True, "executed": False, "cancelled": True, "confirm_id": confirm_id, "label": item["label"]}
    await _ha_service(item["domain"], item["service"], {"entity_id": item["entity_id"]})
    return {
        "ok": True,
        "executed": True,
        "confirm_id": confirm_id,
        "entity_id": item["entity_id"],
        "service": item["service"],
        "label": item["label"],
    }


@app.post("/v1/fastpath")
async def fastpath(request: Request) -> dict[str, Any]:
    body = await request.json()
    text = str(body.get("text", ""))[:300]
    room = str(body.get("room", "")).strip() or None
    return await FAST_PATH.handle(text, room)


@app.post("/v1/fastpath/followup")
async def fastpath_followup(request: Request) -> dict[str, Any]:
    body = await request.json()
    followup = body.get("followup")
    if not isinstance(followup, dict):
        return {"handled": False}
    text = str(body.get("text", ""))[:300]
    room = str(body.get("room", "")).strip() or None
    return await FAST_PATH.followup(followup, text, room)


app.mount("/", mcp_http_app)
