from __future__ import annotations

import pathlib
import sys

VAULT_MCP_DIR = pathlib.Path(__file__).resolve().parent.parent / "services" / "vault-context-mcp"
SAMPLE_VAULT = pathlib.Path(__file__).resolve().parent.parent / "sample-vault"
sys.path.insert(0, str(VAULT_MCP_DIR))

from compiler import VaultContextCompiler  # noqa: E402


def test_today_brief_counts_meetings_and_redacts_on_shared_device() -> None:
    c = VaultContextCompiler(SAMPLE_VAULT, user_name="me")
    priv = c.compile_today_brief(today_iso="2026-12-17", device_trust="private")
    assert priv["meeting_count"] == 3  # 2 calendar time-blocks + 1 meeting transcript
    assert any("counsel" in x["text"].lower() for x in priv["top_commitments"])

    shared = c.compile_today_brief(today_iso="2026-12-17", device_trust="shared")
    assert not any("counsel" in x["text"].lower() for x in shared["top_commitments"])
    assert shared["redacted_count"] >= 1


def test_commitments_deduplicate_near_identical_promises() -> None:
    c = VaultContextCompiler(SAMPLE_VAULT, user_name="me")
    res = c.compile_commitments(device_trust="private")
    capacity_items = [i for i in res["items"] if "capacity" in i["text"].lower()]
    assert len(capacity_items) == 1


def test_last_and_upcoming_meeting_briefs_and_debrief_capture(tmp_path: pathlib.Path) -> None:
    for rel in ("daily/2026-12-17.md", "meetings/2026-12-17-architecture-review.md"):
        src = SAMPLE_VAULT / rel
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    c = VaultContextCompiler(tmp_path, user_name="me")
    last = c.compile_last_meeting(device_trust="private")
    assert last["found"] is True
    assert last["title"] == "Platform Architecture Review"
    assert "Alex Rivera" in last["attendees"]

    up = c.compile_upcoming_meeting(now_iso="2026-12-17T10:00:00", device_trust="private")
    assert up["found"] is True
    assert len(up["related_context"]) >= 1

    saved = c.capture_debrief_note(
        title="Midday Sync",
        summary="Aligned on release checklist.",
        decisions=["Ship MIT public repo"],
        commitments=["Run soak test due: 2026-12-18"],
    )
    assert saved["ok"] is True
    assert (tmp_path / saved["path"]).exists()
