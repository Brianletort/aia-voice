from __future__ import annotations

import asyncio
import json
import pathlib
import sys

import pytest
from fastapi.testclient import TestClient

HA_DIR = pathlib.Path(__file__).resolve().parent.parent / "services" / "homeassistant-mcp"
EXAMPLE_ALIASES = pathlib.Path(__file__).resolve().parent.parent / "config" / "aliases.example.json"
sys.path.insert(0, str(HA_DIR))

import ha_control  # noqa: E402
import server as ha_server  # noqa: E402
from ha_control import HomeController, clamp_temperature, load_config, norm  # noqa: E402
from ha_intents import FastPath, parse_intent  # noqa: E402


def _s(eid: str, state: str = "off", **attrs):
    return {"entity_id": eid, "state": state, "attributes": attrs}


STATES = [
    _s("switch.holiday_tree", friendly_name="Holiday tree"),
    _s("switch.porch_string_lights", "on", friendly_name="Porch lights"),
    _s("switch.gpu_rack_pdu", "on", friendly_name="GPU Rack PDU"),
    _s("switch.sump_pump_monitor", "on", friendly_name="Sump pump monitor"),
    _s("switch.thermostat_child_lock", friendly_name="Thermostat Child lock"),
    _s("light.sink_light", friendly_name="Sink light"),
    _s("light.island_light", friendly_name="Island light"),
    _s("light.bedroom_lamp", friendly_name="Bedroom lamp"),
    _s("light.front_light", friendly_name="Front Light"),
    _s("light.front_light_2", friendly_name="Front Light"),
    _s("climate.main_floor_thermostat", "heat", friendly_name="Main Floor", current_temperature=70, temperature=68),
    _s("climate.bedroom_thermostat", "heat", friendly_name="Bedroom", current_temperature=69, temperature=67),
    _s("climate.upstairs_thermostat", "heat", friendly_name="Upstairs", current_temperature=66, temperature=65),
    _s("climate.spa_thermostat", "off", friendly_name="Spa", temperature=96),
]

AREAS = {
    "switch.holiday_tree": "Living Room",
    "switch.porch_string_lights": "Front Porch",
    "light.sink_light": "Kitchen",
    "light.island_light": "Kitchen",
    "light.bedroom_lamp": "Primary Bedroom",
    "light.front_light": "Front Porch",
    "light.front_light_2": "Front Porch",
    "climate.main_floor_thermostat": "Living Room",
    "climate.bedroom_thermostat": "Primary Bedroom",
}


class FakeHA:
    def __init__(self, states=None, areas=None):
        self.states = [dict(s) for s in (states or STATES)]
        self.areas = AREAS if areas is None else areas
        self.calls = []

    async def get(self, path: str):
        if path == "/api/states":
            return self.states
        eid = path.rsplit("/", 1)[1]
        return next(s for s in self.states if s["entity_id"] == eid)

    async def service(self, domain: str, service: str, payload: dict):
        self.calls.append((domain, service, payload))
        return []

    async def template(self, _tpl: str) -> str:
        return json.dumps(self.areas)

    def controller(self) -> HomeController:
        ha_control._CONFIG_CACHE["key"] = None
        return HomeController(self.get, self.service, self.template, config_loader=lambda: load_config(EXAMPLE_ALIASES))

    def fastpath(self) -> FastPath:
        return FastPath(self.controller())


def run(coro):
    return asyncio.run(coro)


def test_christmas_tree_alias_turns_on_allowlisted_switch() -> None:
    ha = FakeHA()
    out = run(ha.fastpath().handle("Turn on the Christmas tree"))
    assert out["handled"] and out["ok"]
    assert ha.calls == [("switch", "turn_on", {"entity_id": "switch.holiday_tree"})]
    assert out["spoken"] == "Done. Holiday tree is on."


def test_bedroom_light_turns_on_via_alias() -> None:
    ha = FakeHA()
    out = run(ha.fastpath().handle("Turn on bedroom light"))
    assert out["handled"] and out["ok"]
    assert ha.calls == [("light", "turn_on", {"entity_id": "light.bedroom_lamp"})]


@pytest.mark.parametrize("phrase", ["gpu rack pdu", "sump pump monitor", "child lock"])
def test_non_allowlisted_or_blocked_switches_are_unreachable(phrase: str) -> None:
    ha = FakeHA()
    out = run(ha.controller().control_named(phrase, "turn_off"))
    assert ha.calls == []
    assert out["ok"] is False


def test_room_scoped_lights_and_dimming() -> None:
    ha = FakeHA()
    out = run(ha.fastpath().handle("set the kitchen lights to 40 percent"))
    assert out["ok"] and out["spoken"] == "Done. Kitchen lights at 40 percent."
    assert sorted(c[2]["entity_id"] for c in ha.calls) == ["light.island_light", "light.sink_light"]
    assert all(c[2]["brightness_pct"] == 40 for c in ha.calls)


def test_relative_and_clamped_climate() -> None:
    ha = FakeHA()
    out = run(ha.fastpath().handle("make it warmer"))
    assert out["ok"]
    assert ha.calls == [("climate", "set_temperature", {"entity_id": "climate.main_floor_thermostat", "temperature": 70.0})]

    ha2 = FakeHA()
    out2 = run(ha2.fastpath().handle("set the bedroom thermostat to 95"))
    assert out2["ok"]
    assert ha2.calls[0][2]["temperature"] == 82.0
    assert clamp_temperature("climate.spa_thermostat", 102) == 102.0

    q = run(ha2.fastpath().handle("What temperature is the kitchen?"))
    assert q["handled"] and q["ok"] and "70" in q["spoken"]


def test_security_never_executes_on_fastpath_and_requires_out_of_band_confirm(monkeypatch) -> None:
    for text in ("open the garage door", "unlock the front door", "disarm the alarm"):
        assert parse_intent(text, load_config(EXAMPLE_ALIASES)) is None

    executed = []

    async def fake_svc(domain: str, service: str, payload: dict):
        executed.append((domain, service, payload))
        return []

    monkeypatch.setattr(ha_server, "_ha_service", fake_svc)
    with pytest.raises(ValueError, match="permanently prohibited"):
        run(ha_server.homeassistant_security_propose("alarm_control_panel.home", "disarm"))  # type: ignore[arg-type]

    staged = run(ha_server.homeassistant_security_propose("garage", "open"))
    assert staged["staged"] is True and staged["executed"] is False
    assert executed == []

    client = TestClient(ha_server.app)
    r = client.post(f"/confirm/{staged['confirm_id']}?decision=approve")
    assert r.status_code == 200 and r.json()["executed"] is True
    assert executed == [("cover", "open_cover", {"entity_id": "cover.garage_door"})]
