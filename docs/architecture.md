# Architecture & Real-Time Audio Pipeline

## Design Goals

1. **Sub-Second Action, Sub-Two-Second Recall:** Deterministic device commands bypass the LLM entirely; grounded personal questions hit pre-compiled working sets instead of multi-step search loops.
2. **Interruptibility First:** Human conversation relies on turn-taking and interruption. Both browser playback and server synthesis halt within milliseconds when the user speaks.
3. **Strict Spoken vs. Visual Separation:** Spoken audio stays calm, concise (`1–3` sentences), and free of markdown syntax, while tables, citations, code, and background research land silently in the `<drawer>`.

## Full-Duplex Frame Flow

1. **Browser Capture (`static/app.js`):** Captures mono microphone audio with WebRTC echo cancellation, resamples to `16 kHz` `PCM16`, and streams binary frames over `/ws/voice`.
2. **Server VAD & Barge-In (`vad_turn.py`):**
   - `SileroTurnDetector` scores `32 ms` (`512`-sample) frames.
   - During assistant speech, `6` consecutive voiced frames (`~192 ms`) exceeding the elevated barge-in threshold trigger `audio_clear` to the browser (`<5 ms` WebAudio stop) and cancel the server turn (`<10 ms`).
   - Incomplete trailing conjunctions (*"Can you check my schedule and..."*) hold the buffer open briefly instead of cutting off mid-thought.
3. **Confidence & Hallucination Gate (`gating.py`):**
   - `voice-audio` returns Whisper `no_speech_prob` and `avg_logprob` alongside transcribed text.
   - Utterances with high `no_speech_prob` (`>0.60`), very low `avg_logprob` (`<-1.0`), or classic Whisper silence hallucinations (*"Thank you."*, *"Thanks for watching."*, *"You"*) are dropped before reaching any tool or LLM.
   - In `guarded` attention mode (default on shared room kiosks), utterances outside the `8 s` post-reply follow-up window must include the wake phrase (*"AIA"* / *"Hey AIA"*); ignored speech appears as a tappable chip on screen so nothing is lost if whispered.
   - A post-filter (`sanitize_spoken_reply`) blocks accidental third-person narration (*"The user appears to..."*).
4. **4-Mode Turn Router (`turn_router.py`):**
   - **Fast Path (`homeassistant-mcp /v1/fastpath`):** Executes unambiguous light, allowlisted plug, and thermostat intents in `<1 s` with pronoun follow-up memory (*"Turn on the holiday tree"* → *"Now turn it off"*).
   - **`fast` (`FAST_MODEL`):** Everyday direct Q&A and single-step turns.
   - **`brief` (`BRIEF_MODEL`):** Meeting debriefs, upcoming meeting prep, schedule checks, and commitment reviews.
   - **`strategy` (`STRATEGY_MODEL`):** Triggered automatically on trade-off/planning/coaching prompts or pinned via the UI **Strategy Mode** pill. Emits a pre-cached warm acknowledgment if reasoning exceeds `1.2 s`.
   - **`delegate` (`DELEGATE_MODEL` / `DELEGATE_WEBHOOK_URL`):** Emits `<escalate_deep>...</escalate_deep>` so long-running research, CAD scripts, or multi-document synthesis run asynchronously and populate `<drawer>` when ready.
5. **Streaming Tag Parser & Clause TTS (`text_stream.py`):**
   - Strips `<think>`, `<drawer>`, `<confirm/>`, and `<escalate_deep>` from token deltas on the fly, normalizing symbols (`72°F` → `72 degrees Fahrenheit`, `%` → `percent`) and dispatching complete clauses to `voice-audio` (`24 kHz` `PCM16`) while the LLM is still generating subsequent sentences.

## Connecting External MCP Servers

Any Streamable-HTTP MCP server (`2024-11-05` JSON-RPC over HTTP) can be attached without modifying code:

```env
VAULT_MCP_URL=http://127.0.0.1:8797/mcp
HA_MCP_URL=http://127.0.0.1:8796/mcp
HOST_ACTIONS_MCP_URL=http://127.0.0.1:8798/mcp
EXTRA_MCP_SERVERS=calendar=https://mcp.example.internal/mcp|Bearer_TOKEN,docs=http://127.0.0.1:8900/mcp
```

`RemoteMCPRegistry` (`services/voice-bridge/mcp_client.py`) discovers tools at startup and exposes them seamlessly to both `openai_compatible` and `anthropic` backends.
