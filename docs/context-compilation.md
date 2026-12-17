# Context Compilation Theory for Real-Time Voice Agents

## Why Naive RAG Fails Voice Latency Budgets

In text chat, waiting 6–12 seconds while an agent runs three vector searches, reads five raw Markdown files, and reconciles duplicate tasks is tolerable. In full-duplex voice conversation, anything above `~1.8 s` breaks conversational cadence and feels broken.

Raw personal knowledge stores—daily notes, meeting transcripts, wearable voice captures, task lists, project docs—suffer from three structural problems at query time:

1. **High Fan-Out:** Answering *"Help me prepare for my upcoming meeting"* or *"What commitments are still open?"* requires joining calendar entries, recent notes, and open action items across dozens of files.
2. **Redundant & Stale Mentions:** The same promise (*"Send architecture diagram to Alex by Friday"*) often appears in a daily log, a meeting transcript, and a weekly rollup. Naive retrieval feeds all three copies to the model, leading to repetitive spoken lists.
3. **Mixed Sensitivity:** Personal vaults interleave public/general notes with confidential HR, legal, medical, financial, or private coaching notes that must never be spoken aloud on a shared kitchen or office kiosk.

## Ahead-of-Time Context Compilation

**Context Compilation Theory** treats raw personal artifacts like source code and task-specific working sets like compiled binaries:

```text
Raw Artifacts (Markdown, Transcripts, Tasks, Frontmatter)
        │
        ▼  Incremental Index & Extraction (mtime-gated SQLite + FTS5)
Structured Intermediate Representation (Typed Notes, Meetings, Commitments, Sensitivity Tags)
        │
        ▼  Task-Typed Working-Set Lowering + Token Budgeting + Deduplication
Bounded Voice Briefs (<2s single-call MCP tools)
```

### Compiled Working Sets in `services/vault-context-mcp/`

Instead of forcing the voice model to orchestrate raw search primitives on every turn, `VaultContextCompiler` maintains four compiled projections:

1. **`context_today_brief`:** Today's dated notes, scheduled meetings, and top-ranked open commitments within a strict token/item budget.
2. **`context_last_meeting`:** The most recent meeting or transcript note (executive summary, key headings, extracted action items) so *"Let's discuss that meeting I just had"* grounds immediately on the first turn.
3. **`context_upcoming_meeting`:** Forward-looking prep notes and open items matching the next meeting or named attendee.
4. **`context_commitments`:** Canonicalized, deduplicated open promises extracted from Markdown tasks (`- [ ] ...`) and `Commitment:` / `Action:` lines, merged via token-Jaccard and sequence similarity (`>=0.62` / `>=0.78`) so each obligation is spoken once with its due hint and owner.

### Sensitivity Tiers & Device Trust Enforcement

Every indexed document is classified into one of three sensitivity tiers via frontmatter (`sensitivity: public | private | restricted`), folder conventions (`legal/`, `hr/`, `medical/`, `finance/`), or lexical markers:

| Sensitivity | `device_trust="private"` (Personal Phone / Headset) | `device_trust="shared"` (Wall Kiosk / Kitchen Panel) |
|---|---|---|
| `public` | Spoken + `<drawer>` enabled | Spoken normally |
| `private` | Spoken + `<drawer>` enabled | Redacted; count noted (*"Check your private device"*) |
| `restricted` | Summarized carefully; full details in `<drawer>` | Completely redacted |

Because filtering happens inside the Context Compiler **before** tokens reach the LLM—and `<drawer>` payloads are suppressed at the WebSocket layer when `trust=shared`—confidential notes cannot leak onto a shared screen or speaker through prompt drift.
