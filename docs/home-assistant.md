# Home Assistant Integration & Safety Model

`services/homeassistant-mcp/` provides two complementary paths to Home Assistant:

1. **Deterministic Sub-Second Fast Path (`POST /v1/fastpath`):** Handles high-frequency room, light, switch/plug, and thermostat commands in `<1 s` without waiting on an LLM.
2. **Curated MCP Tool Surface (`/mcp`):** Exposes 13 structured tools (instead of dumping hundreds of raw entity schemas into the prompt) when the user asks compound or conversational questions (*"Are any lights still on upstairs, and set the living room to movie scene"*).

## Externalized Alias Configuration (`config/aliases.local.json`)

All personal device names, room hints, switch allowlists, and thermostat bounds live in an untracked JSON file (`HA_ALIASES_FILE`, defaulting to `config/aliases.local.json` if present, else `config/aliases.example.json`):

```json
{
  "switches": {
    "switch.holiday_tree": {
      "label": "Holiday tree",
      "aliases": ["holiday tree", "christmas tree", "living room tree", "the tree"]
    }
  },
  "lights": {
    "light.bedroom_lamp": {
      "label": "Bedroom lamp",
      "aliases": ["bedroom light", "bedroom lamp", "nightstand light"]
    }
  },
  "area_aliases": {
    "bedroom": ["Primary Bedroom", "Bedroom"],
    "office": ["Office", "Study"]
  },
  "climate_zones": {
    "main": "climate.main_floor_thermostat",
    "bedroom": "climate.bedroom_thermostat"
  },
  "climate_labels": {
    "climate.main_floor_thermostat": "main floor",
    "climate.bedroom_thermostat": "bedroom"
  },
  "default_climate_zone": "main"
}
```

### Why `allowed_switches` Exists

Smart plugs often power holiday trees or floor lamps (`switch.*` domain in Home Assistant), while other `switch.*` entities power network racks, servers, sump pumps, or 3D printers. Only switches explicitly listed in `lights` or `allowed_switches` can be toggled by voice; infrastructure switches are rejected.

### Thermostat Bounds & Relative Deltas

- Absolute commands (*"Set bedroom to 69 degrees"*) clamp to `temp_bounds_f` (`[58, 82]` °F by default).
- Relative commands (*"Make it warmer"*, *"Cool down the kitchen by 3 degrees"*) read the live `temperature` / `current_temperature` attribute from Home Assistant, apply the bounded delta (`±2 °F` default), and handle `heat_cool` dual-setpoint thermostats automatically.
- If a home has only a single `climate.*` entity, `default_climate` auto-discovers it when omitted.

## Physical Security Confirmation (`sec_*`)

- **Locks, Garage Doors / Covers, and Alarm Arming:** `homeassistant_security_propose` never mutates state directly. It creates a `90 s` single-use confirmation token (`sec_*`) that renders a **Physical Security Confirmation** sheet on the user's screen. Execution only happens when the user physically taps **Confirm** (`POST /confirm/{id}?decision=approve`).
- **Permanent Disarm Block:** Disarming an `alarm_control_panel` via voice is permanently disabled in code.
