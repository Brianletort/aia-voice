"""Ahead-of-Time Context Compiler for Markdown & Obsidian Vaults.

Implements Context Compilation Theory for latency-critical voice interfaces:
instead of forcing an LLM to execute slow multi-hop file searches during a live
conversation, raw heterogeneous Markdown artifacts (daily notes, calendar notes,
meeting/wearable transcripts, tasks) are incrementally compiled into bounded,
deduplicated, sensitivity-tagged working sets (`today_brief`, `last_meeting`,
`upcoming_meeting`, `commitments`).
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import difflib
import pathlib
import re
import sqlite3
from typing import Any, Literal

Sensitivity = Literal["public", "private", "restricted"]
DeviceTrust = Literal["private", "shared"]

RESTRICTED_PATH_PARTS = {"legal", "hr", "medical", "health", "counsel", "quarantine", "confidential"}
PRIVATE_PATH_PARTS = {"personal", "family", "journal", "private", "coaching", "finance"}

RESTRICTED_KEYWORDS = re.compile(
    r"\b(attorney|counsel|privileged|retaliation|severance|litigation|diagnosis|prescription|ssn|passport)\b",
    re.IGNORECASE,
)
PRIVATE_KEYWORDS = re.compile(
    r"\b(marriage|spouse|husband|wife|parenting|therapy|salary|compensation|bank account)\b",
    re.IGNORECASE,
)

FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
TASK_LINE_RE = re.compile(r"^\s*[-*]\s*\[\s*([xX ]?)\s*\]\s+(.+)$", re.MULTILINE)
COMMITMENT_LINE_RE = re.compile(
    r"^\s*[-*]?\s*(?:commitment|promise|action item|todo|follow[- ]?up)\s*:\s*(.+)$",
    re.IGNORECASE | re.MULTILINE,
)
DUE_RE = re.compile(r"(?:@due\(|due:\s*|by\s+)(\d{4}-\d{2}-\d{2})\)?", re.IGNORECASE)
OWNER_RE = re.compile(r"(?:\bowner:\s*|\bby:\s*)([A-Za-z][A-Za-z .'-]{1,32})", re.IGNORECASE)
DATE_IN_PATH_RE = re.compile(r"(20\d{2})[-/](\d{2})[-/](\d{2})")
TIME_RANGE_RE = re.compile(r"\b(\d{1,2}:\d{2})\s*(?:-\u2013|to|-)\s*(\d{1,2}:\d{2})\b")

BOILERPLATE_COMMITMENT_PATTERNS = (
    re.compile(r"\bwe commit to sprints\b", re.IGNORECASE),
    re.compile(r"\bpm translates direction into\b", re.IGNORECASE),
    re.compile(r"\bengineers own architecture\b", re.IGNORECASE),
    re.compile(r"\bleadership sets direction\b", re.IGNORECASE),
)


@dataclasses.dataclass
class CompiledNote:
    rel_path: str
    title: str
    doc_type: str  # meeting | calendar | daily | note | transcript
    date_str: str
    start_time: str
    mtime: float
    sensitivity: Sensitivity
    attendees: list[str]
    headings: list[str]
    body: str


@dataclasses.dataclass
class CompiledCommitment:
    text: str
    owner: str
    due_date: str
    direction: Literal["by_me", "to_me", "shared"]
    source_path: str
    sensitivity: Sensitivity
    mtime: float


def _parse_frontmatter(raw: str) -> tuple[dict[str, str], str]:
    m = FRONTMATTER_RE.match(raw)
    if not m:
        return {}, raw
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" in line and not line.lstrip().startswith("#"):
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return meta, raw[m.end() :]


def classify_sensitivity(rel_path: str, meta: dict[str, str], text: str) -> Sensitivity:
    explicit = meta.get("sensitivity", "").lower()
    if explicit in ("restricted", "private", "public"):
        return explicit  # type: ignore[return-value]
    parts = {p.lower() for p in pathlib.Path(rel_path).parts}
    if parts & RESTRICTED_PATH_PARTS or RESTRICTED_KEYWORDS.search(text):
        return "restricted"
    if parts & PRIVATE_PATH_PARTS or meta.get("domain", "").lower() == "personal" or PRIVATE_KEYWORDS.search(text):
        return "private"
    return "public"


def _infer_doc_type(rel_path: str, meta: dict[str, str], title: str) -> str:
    t = meta.get("type", "").lower()
    p = rel_path.lower()
    tl = title.lower()
    if "calendar" in t or "calendar" in p or "schedule" in tl:
        return "calendar"
    if any(k in t or k in p or k in tl for k in ("meeting", "transcript", "wearable", "omi", "audio", "debrief", "sync", "1on1")):
        return "meeting"
    if "daily" in t or "daily" in p or re.match(r"^\d{4}-\d{2}-\d{2}$", pathlib.Path(rel_path).stem):
        return "daily"
    return "note"


def _infer_date(rel_path: str, meta: dict[str, str], mtime: float) -> str:
    if meta.get("date") and re.match(r"^\d{4}-\d{2}-\d{2}", meta["date"]):
        return meta["date"][:10]
    m = DATE_IN_PATH_RE.search(rel_path)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return dt.datetime.fromtimestamp(mtime, tz=dt.timezone.utc).strftime("%Y-%m-%d")


def _norm_commitment(text: str) -> str:
    s = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    stop = {"the", "a", "an", "to", "for", "and", "with", "regarding", "when", "he", "she", "i", "will"}
    return " ".join(w for w in s.split() if w not in stop)


def deduplicate_commitments(items: list[CompiledCommitment]) -> list[CompiledCommitment]:
    """Collapse near-duplicate extracted promises while preserving earliest due date and newest source."""
    kept: list[CompiledCommitment] = []
    kept_norms: list[tuple[str, set[str]]] = []

    ordered = sorted(items, key=lambda c: (c.due_date or "9999-99-99", -c.mtime))
    for cand in ordered:
        if any(p.search(cand.text) for p in BOILERPLATE_COMMITMENT_PATTERNS):
            continue
        cn = _norm_commitment(cand.text)
        ctoks = set(cn.split())
        if len(ctoks) < 3:
            continue
        is_dup = False
        for existing_n, existing_toks in kept_norms:
            union = len(ctoks | existing_toks) or 1
            jaccard = len(ctoks & existing_toks) / union
            seq = difflib.SequenceMatcher(None, cn, existing_n).ratio()
            if jaccard >= 0.62 or seq >= 0.74:
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)
            kept_norms.append((cn, ctoks))
    return kept


def _slugify(title: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return s[:60] or "note"


class VaultContextCompiler:
    """Watches a Markdown / Obsidian vault directory and serves compiled voice briefs."""

    def __init__(self, vault_path: pathlib.Path, user_name: str = "me") -> None:
        self.vault_path = vault_path.expanduser().resolve()
        self.user_name = user_name.strip().lower() or "me"
        self._notes: dict[str, CompiledNote] = {}
        self._commitments: dict[str, list[CompiledCommitment]] = {}
        self._db = sqlite3.connect(":memory:", check_same_thread=False)
        self._db.execute("CREATE VIRTUAL TABLE notes_fts USING fts5(rel_path UNINDEXED, title, headings, body)")

    def refresh(self) -> int:
        """Incrementally re-compile changed or new Markdown files."""
        if not self.vault_path.exists():
            return 0
        seen: set[str] = set()
        updated = 0
        for p in self.vault_path.rglob("*.md"):
            if any(part.startswith(".") for part in p.relative_to(self.vault_path).parts):
                continue
            rel = p.relative_to(self.vault_path).as_posix()
            seen.add(rel)
            mtime = p.stat().st_mtime
            prev = self._notes.get(rel)
            if prev is not None and prev.mtime == mtime:
                continue
            self._compile_file(p, rel, mtime)
            updated += 1

        removed = set(self._notes) - seen
        for rel in removed:
            self._notes.pop(rel, None)
            self._commitments.pop(rel, None)
            self._db.execute("DELETE FROM notes_fts WHERE rel_path = ?", (rel,))
        if updated or removed:
            self._db.commit()
        return updated

    def _compile_file(self, path: pathlib.Path, rel: str, mtime: float) -> None:
        raw = path.read_text(encoding="utf-8", errors="ignore")
        meta, body = _parse_frontmatter(raw)
        headings = [m.group(1).strip() for m in re.finditer(r"^#{1,3}\s+(.+)$", body, re.MULTILINE)]
        title = meta.get("title") or (headings[0] if headings else path.stem.replace("-", " ").title())
        sens = classify_sensitivity(rel, meta, body)
        doc_type = _infer_doc_type(rel, meta, title)
        date_str = _infer_date(rel, meta, mtime)
        start_time = meta.get("start_time") or meta.get("time") or ""
        if not start_time:
            tm = TIME_RANGE_RE.search(body)
            if tm:
                start_time = tm.group(1)
        attendees = [
            a.strip()
            for a in re.split(r"[,;]", meta.get("attendees", ""))
            if a.strip()
        ]
        for att_m in re.finditer(r"^\s*attendees\s*:\s*(.+)$", body, re.IGNORECASE | re.MULTILINE):
            for a in re.split(r"[,;]", att_m.group(1)):
                if a.strip() and a.strip() not in attendees:
                    attendees.append(a.strip())

        note = CompiledNote(
            rel_path=rel,
            title=title,
            doc_type=doc_type,
            date_str=date_str,
            start_time=start_time,
            mtime=mtime,
            sensitivity=sens,
            attendees=attendees,
            headings=headings[:12],
            body=body.strip(),
        )
        self._notes[rel] = note
        self._db.execute("DELETE FROM notes_fts WHERE rel_path = ?", (rel,))
        self._db.execute(
            "INSERT INTO notes_fts(rel_path, title, headings, body) VALUES (?, ?, ?, ?)",
            (rel, title, " | ".join(headings + attendees), body[:16000]),
        )

        extracted: list[CompiledCommitment] = []
        for done_flag, task_txt in TASK_LINE_RE.findall(body):
            if done_flag.strip().lower() == "x":
                continue
            extracted.append(self._parse_commitment_item(task_txt, rel, sens, mtime))
        for comm_txt in COMMITMENT_LINE_RE.findall(body):
            extracted.append(self._parse_commitment_item(comm_txt, rel, sens, mtime))
        self._commitments[rel] = extracted

    def _parse_commitment_item(self, raw_txt: str, rel: str, base_sens: Sensitivity, mtime: float) -> CompiledCommitment:
        due_m = DUE_RE.search(raw_txt)
        due = due_m.group(1) if due_m else ""
        own_m = OWNER_RE.search(raw_txt)
        owner = own_m.group(1).strip() if own_m else "me"
        cleaned = DUE_RE.sub("", raw_txt)
        cleaned = OWNER_RE.sub("", cleaned).strip(" -|—:,.")
        item_sens = classify_sensitivity(rel, {}, cleaned)
        if base_sens == "restricted" or item_sens == "restricted":
            final_sens: Sensitivity = "restricted"
        elif base_sens == "private" or item_sens == "private":
            final_sens = "private"
        else:
            final_sens = "public"
        low_owner = owner.lower()
        direction: Literal["by_me", "to_me", "shared"] = (
            "by_me" if low_owner in ("me", "i", self.user_name) else "to_me"
        )
        return CompiledCommitment(
            text=cleaned,
            owner=owner,
            due_date=due,
            direction=direction,
            source_path=rel,
            sensitivity=final_sens,
            mtime=mtime,
        )

    def _allowed_for_trust(self, sens: Sensitivity, trust: DeviceTrust) -> bool:
        if trust == "shared":
            return sens == "public"
        return True

    def compile_commitments(
        self,
        device_trust: DeviceTrust = "private",
        direction: str = "all",
        limit: int = 12,
    ) -> dict[str, Any]:
        self.refresh()
        all_items = [c for lst in self._commitments.values() for c in lst]
        deduped = deduplicate_commitments(all_items)
        redacted = 0
        visible: list[dict[str, Any]] = []
        for c in deduped:
            if direction in ("by_me", "to_me") and c.direction != direction:
                continue
            if not self._allowed_for_trust(c.sensitivity, device_trust):
                redacted += 1
                continue
            visible.append(
                {
                    "text": c.text,
                    "owner": c.owner,
                    "due_date": c.due_date or None,
                    "direction": c.direction,
                    "sensitivity": c.sensitivity,
                    "source": c.source_path,
                }
            )
            if len(visible) >= limit:
                break
        return {
            "count": len(visible),
            "redacted_for_shared_device": redacted,
            "items": visible,
        }

    def compile_today_brief(
        self,
        today_iso: str | None = None,
        device_trust: DeviceTrust = "private",
    ) -> dict[str, Any]:
        self.refresh()
        day = today_iso or dt.date.today().isoformat()
        meetings: list[dict[str, Any]] = []
        recent_notes: list[dict[str, Any]] = []
        redacted = 0

        for n in sorted(self._notes.values(), key=lambda x: x.mtime, reverse=True):
            if n.date_str != day:
                continue
            if not self._allowed_for_trust(n.sensitivity, device_trust):
                redacted += 1
                continue
            if n.doc_type in ("meeting", "calendar"):
                # Extract individual time-ranged blocks inside a daily calendar/live-audio note if present
                sub_blocks = [
                    h for h in n.headings[1:] if TIME_RANGE_RE.search(h) or re.match(r"^\d{1,2}:\d{2}\b", h)
                ]
                if sub_blocks:
                    for sb in sub_blocks:
                        meetings.append({"title": sb, "start_time": sb.split()[0], "source": n.rel_path})
                else:
                    meetings.append({"title": n.title, "start_time": n.start_time or None, "attendees": n.attendees, "source": n.rel_path})
            else:
                recent_notes.append({"title": n.title, "type": n.doc_type, "source": n.rel_path})

        comm = self.compile_commitments(device_trust=device_trust, limit=5)
        return {
            "date": day,
            "meeting_count": len(meetings),
            "meetings": meetings[:10],
            "recent_notes": recent_notes[:8],
            "top_commitments": comm["items"],
            "redacted_count": redacted + comm["redacted_for_shared_device"],
        }

    def compile_last_meeting(
        self,
        device_trust: DeviceTrust = "private",
        max_chars: int = 3200,
    ) -> dict[str, Any]:
        self.refresh()
        candidates = [n for n in self._notes.values() if n.doc_type == "meeting"]
        candidates.sort(key=lambda x: (x.date_str, x.mtime), reverse=True)
        if not candidates:
            return {"found": False, "spoken_hint": "No meeting transcripts were found in the vault yet."}
        latest = candidates[0]
        if not self._allowed_for_trust(latest.sensitivity, device_trust):
            return {
                "found": True,
                "redacted": True,
                "spoken_hint": "I have the notes from your last meeting, but they're marked private—check your personal device.",
            }
        note_comms = [
            {"text": c.text, "owner": c.owner, "due_date": c.due_date or None}
            for c in self._commitments.get(latest.rel_path, [])
            if self._allowed_for_trust(c.sensitivity, device_trust)
        ]
        return {
            "found": True,
            "redacted": False,
            "title": latest.title,
            "date": latest.date_str,
            "start_time": latest.start_time or None,
            "attendees": latest.attendees,
            "headings": latest.headings,
            "commitments": note_comms,
            "excerpt": latest.body[:max_chars],
            "source": latest.rel_path,
        }

    def compile_upcoming_meeting(
        self,
        now_iso: str | None = None,
        device_trust: DeviceTrust = "private",
    ) -> dict[str, Any]:
        self.refresh()
        now = dt.datetime.fromisoformat(now_iso) if now_iso else dt.datetime.now()
        today_s = now.strftime("%Y-%m-%d")
        now_hm = now.strftime("%H:%M")

        slots: list[tuple[str, str, str, CompiledNote]] = []
        for n in self._notes.values():
            if n.doc_type not in ("calendar", "meeting"):
                continue
            sub_found = False
            for h in n.headings[1:]:
                tm = TIME_RANGE_RE.search(h)
                if tm:
                    sub_found = True
                    st = tm.group(1)
                    st_norm = f"0{st}" if len(st) == 4 else st
                    clean_title = TIME_RANGE_RE.sub("", h).strip(" -–—:")
                    if n.date_str > today_s or (n.date_str == today_s and st_norm >= now_hm):
                        slots.append((n.date_str, st_norm, clean_title or h, n))
            if not sub_found:
                st_norm = f"0{n.start_time}" if len(n.start_time) == 4 else n.start_time
                if n.date_str > today_s or (n.date_str == today_s and (not st_norm or st_norm >= now_hm)):
                    slots.append((n.date_str, st_norm or "23:59", n.title, n))

        slots.sort(key=lambda x: (x[0], x[1]))
        if not slots:
            return {"found": False, "spoken_hint": "No upcoming scheduled meeting note was found."}

        slot_date, slot_start, slot_title, target = slots[0]
        if not self._allowed_for_trust(target.sensitivity, device_trust):
            return {
                "found": True,
                "redacted": True,
                "spoken_hint": "You have an upcoming meeting on your private calendar; check your phone for the prep brief.",
            }

        related: list[dict[str, str]] = []
        search_terms = [a for a in target.attendees[:3]] + [slot_title]
        for term in search_terms:
            for hit in self.search(term, device_trust=device_trust, limit=3)["results"]:
                if hit["source"] != target.rel_path and all(r["source"] != hit["source"] for r in related):
                    related.append({"title": hit["title"], "date": hit["date"], "snippet": hit["snippet"], "source": hit["source"]})
        return {
            "found": True,
            "redacted": False,
            "title": slot_title,
            "date": slot_date,
            "start_time": None if slot_start == "23:59" else slot_start,
            "attendees": target.attendees,
            "agenda_excerpt": target.body[:1800],
            "related_context": related[:4],
            "source": target.rel_path,
        }

    def search(
        self,
        query: str,
        device_trust: DeviceTrust = "private",
        limit: int = 8,
    ) -> dict[str, Any]:
        self.refresh()
        tokens = [re.sub(r"[^a-zA-Z0-9]", "", w) for w in query.split()]
        tokens = [t for t in tokens if len(t) >= 2]
        if not tokens:
            return {"results": [], "redacted_count": 0}
        fts_q = " OR ".join(f'"{t}"' for t in tokens[:8])
        rows = self._db.execute(
            "SELECT rel_path, bm25(notes_fts) AS rank FROM notes_fts WHERE notes_fts MATCH ? ORDER BY rank LIMIT ?",
            (fts_q, limit * 3),
        ).fetchall()

        out: list[dict[str, Any]] = []
        redacted = 0
        for rel, _rank in rows:
            n = self._notes.get(rel)
            if n is None:
                continue
            if not self._allowed_for_trust(n.sensitivity, device_trust):
                redacted += 1
                continue
            out.append(
                {
                    "title": n.title,
                    "type": n.doc_type,
                    "date": n.date_str,
                    "sensitivity": n.sensitivity,
                    "snippet": n.body[:360],
                    "source": n.rel_path,
                }
            )
            if len(out) >= limit:
                break
        return {"results": out, "redacted_count": redacted}

    def capture_debrief_note(
        self,
        title: str,
        summary: str,
        decisions: list[str] | None = None,
        commitments: list[str] | None = None,
        sensitivity: Sensitivity = "private",
    ) -> dict[str, Any]:
        today = dt.date.today().isoformat()
        out_dir = (self.vault_path / "debriefs").resolve()
        if not str(out_dir).startswith(str(self.vault_path)):
            raise ValueError("Invalid vault write path")
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{today}-{_slugify(title)}.md"
        target = out_dir / fname

        lines = [
            "---",
            f"title: {title}",
            f"date: {today}",
            "type: meeting-debrief",
            f"sensitivity: {sensitivity}",
            "---",
            "",
            f"# {title}",
            "",
            summary.strip(),
            "",
        ]
        if decisions:
            lines.append("## Decisions")
            for d in decisions:
                lines.append(f"- {d.strip()}")
            lines.append("")
        if commitments:
            lines.append("## Commitments")
            for c in commitments:
                lines.append(f"- [ ] {c.strip()}")
            lines.append("")

        target.write_text("\n".join(lines), encoding="utf-8")
        self.refresh()
        return {"ok": True, "path": target.relative_to(self.vault_path).as_posix()}
