# AIA Voice (`aia-voice`)

**A model-agnostic, full-duplex, real-time voice agent with sub-second smart-home control, Context Compilation over Markdown/Obsidian vaults, and strict device privacy boundaries.**

[![License: MIT](https://img.shields.io/badge/License-MIT-amber.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)

Most open-source voice assistants make an uncomfortable compromise: either they act like rigid command parsers that fail the moment you ask a nuanced question, or they route every utterance through multi-hop LLM/RAG loops that stall for 8–15 seconds just to turn on a lamp or check your next meeting.

`aia-voice` combines **deterministic sub-second execution**, **ahead-of-time Context Compilation**, and **pluggable local or cloud reasoning** behind a pure-black OLED mobile and wall-panel web app:

- **Sub-Second Smart-Home Fast Path (`<1 s`):** Unambiguous Home Assistant commands (*"Turn on the holiday tree"*, *"Dim bedroom lights to 30%"*, *"Make it 2 degrees warmer"*) resolve directly against an externalized alias & area graph before touching an LLM.
- **True Full-Duplex Barge-In (`<10 ms`):** Speak or tap mid-sentence to cut WebAudio output immediately, abort in-flight synthesis, and start the next turn cleanly.
- **Model-Agnostic by Design:** Run 100% locally against `Ollama`, `vLLM`, `llama.cpp`, `LM Studio`, or `OpenCode`, or point at `OpenAI`, `Anthropic`, or `OpenRouter`—even mixing a fast local model for conversation with a deeper reasoning model for strategy turns.
- **Context Compilation MCP (`vault-context-mcp`):** Indexes any local Markdown or Obsidian folder into pre-compiled, token-budgeted working sets (`context_today_brief`, `context_last_meeting`, `context_upcoming_meeting`, deduplicated `context_commitments`) so personal recall answers in `<2 s` instead of multi-step search loops.
- **4-Mode Turn Router:** Automatically routes turns across `fast` (instant chat), `brief` (grounded context lookup), `strategy` (executive/personal/technical trade-off reasoning), and `delegate` (asynchronous background synthesis pushed silently to the visual `<drawer>`).
- **Physical & Shared-Room Safety:** Locks, garage doors, and alarm arming require an out-of-band on-screen tap-to-confirm (`sec_*`); alarm disarming by voice is permanently blocked. Wall kiosks (`?trust=shared`) automatically redact `private` and `restricted` notes from spoken replies and suppress the visual drawer.

---

## Architecture

```mermaid
flowchart LR
  WebApp["Mobile PWA / Wall Kiosk"] -->|"16k PCM16 + JSON"| Bridge["voice-bridge (:8795)"]
  Bridge -->|"PCM16 / 24k PCM"| Audio["voice-audio (:8094)\nFaster-Whisper + Kokoro / Orpheus / Cloud"]
  Bridge -->|"<1s Fast Path"| HA["homeassistant-mcp (:8796)\nAliases + Security Confirm"]
  Bridge -->|"fast / brief / strategy / delegate"| LLM["LLM Backend\nOpenAI-Compatible | Anthropic | OpenCode"]
  LLM -->|"Streamable HTTP MCP"| Vault["vault-context-mcp (:8797)\nMarkdown / Obsidian Context Compiler"]
  LLM -->|"Streamable HTTP MCP"| HA
  LLM -->|"Streamable HTTP MCP"| Actions["host-actions-mcp (:8798)\nTimers, Notes, Staged Drafts"]
  LLM -->|"EXTRA_MCP_SERVERS"| Ext["Any External MCP Server"]
```

---

## Hardware & Provider Profiles

| Profile | Audio (`voice-audio`) | LLM (`voice-bridge`) | Typical First-Audio Latency |
|---|---|---|---|
| **A. Zero-GPU Laptop / Mac** | `AUDIO_DEVICE=auto` (`small.en` + Kokoro CPU/MPS) or `cloud` | `Ollama` (`qwen2.5:14b`) or `OpenAI` / `Anthropic` | `0.9 – 1.8 s` |
| **B. Single 16–24 GB GPU** | `AUDIO_DEVICE=cuda` (`large-v3-turbo` FP16 + blended Kokoro) | Local `vLLM` / `Ollama` / `llama.cpp` | `0.45 – 1.1 s` |
| **C. Split Home Server + GPU Node** | Dedicated GPU host (`VOICE_AUDIO_URL=http://<gpu-host>:8094`) | Always-on server running `voice-bridge` + MCPs | `<0.4 s` fast path / `<1.0 s` LLM |

---

## 5-Minute Quickstart

### 1. Configure Environment & Aliases

```bash
git clone https://github.com/Brianletort/aia-voice.git
cd aia-voice
cp .env.example .env
cp config/aliases.example.json config/aliases.local.json
```

Edit `.env` to point at your preferred model backend (`OPENAI_BASE_URL=http://host.docker.internal:11434/v1` for local Ollama, or an OpenAI/Anthropic API key) and optionally set `HA_URL` + `HA_TOKEN` and `VAULT_PATH`.

### 2. Launch with Docker Compose

**CPU / Apple Silicon / Cloud Hybrid:**
```bash
docker compose up --build
```

**NVIDIA GPU Host:**
```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Open `http://localhost:8795` on desktop, or expose over Tailscale Serve (`tailscale serve --bg --https=8443 http://127.0.0.1:8795`) for HTTPS WebAudio microphone access on iOS, Android, and wall tablets.

---

## Services Included

| Directory | Port | Responsibility |
|---|---|---|
| `services/voice-bridge/` | `8795` | Full-duplex WebSocket server, Silero VAD, Whisper confidence/hallucination gate, 4-mode router, `<drawer>`/`<confirm/>` stream parser, and OLED PWA |
| `services/voice-audio/` | `8094` | `Faster-Whisper` STT (with `no_speech_prob` & `avg_logprob` telemetry) + `Kokoro-82M` tensor-blended TTS, optional `Orpheus-3B` SNAC streaming, `Chatterbox`, or cloud proxy |
| `services/homeassistant-mcp/` | `8796` | `<1 s` deterministic `/v1/fastpath` + 13 curated Home Assistant MCP tools + out-of-band physical security confirmation |
| `services/vault-context-mcp/` | `8797` | Ahead-of-time Context Compiler over Markdown/Obsidian vaults (`today_brief`, `last_meeting`, `upcoming_meeting`, deduplicated `commitments`, sensitivity redaction) |
| `services/host-actions-mcp/` | `8798` | Governed host actions: immediate timers/notes/allowlisted URLs and tap-to-confirm OS Shortcuts & unsent message drafts |

---

## Documentation

- [Architecture & Audio Pipeline](docs/architecture.md) — Full-duplex PCM streaming, barge-in, VAD + Whisper false-trigger gating, and pluggable MCP connectors.
- [Context Compilation Theory](docs/context-compilation.md) — Why naive RAG breaks real-time voice latency budgets, and how ahead-of-time working-set compilation delivers `<2 s` grounded recall.
- [Home Assistant Integration](docs/home-assistant.md) — Alias mapping, switch allowlists, relative thermostat control, and physical security guardrails.
- [Wall Kiosks, Privacy Tiers & Shortcuts](docs/kiosk-and-shortcuts.md) — `?mode=kiosk&room=kitchen&trust=shared&autostart=1`, iOS Action Button / Siri Shortcut launch, and Home Assistant dashboard cards.

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest -q
```

Includes unit suites for clean-room secret/PII hygiene, audio blending, deterministic Home Assistant intents, Context Compilation deduplication & privacy redaction, streaming tag separation, and governed host actions.

## License

Released under the [MIT License](LICENSE).
