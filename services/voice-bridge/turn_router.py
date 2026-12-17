"""4-Mode Conversational Turn Classifier (`fast`, `brief`, `strategy`, `delegate`).

Routes each spoken or typed turn to the appropriate latency/reasoning tier:
- `fast`: everyday conversation & quick questions (<1s target)
- `brief`: grounded personal context (today's schedule, last meeting debrief, commitments)
- `strategy`: deeper trade-offs, architecture, executive/personal coaching (2-4s budget)
- `delegate`: asynchronous multi-step background work (research reports, CAD/3D design, lab audits)
"""
from __future__ import annotations

import re
from typing import Literal

TurnMode = Literal["fast", "brief", "strategy", "delegate"]

_DELEGATE_RE = re.compile(
    r"\b(design\s+a\s+3d|openscad|3d\s+print(?:er)?\s+model|full\s+audit|deep\s+research|"
    r"compile\s+a\s+report|in\s+the\s+background|compare\s+vendors|book\s+travel)\b",
    re.IGNORECASE,
)

_STRATEGY_RE = re.compile(
    r"\b(strateg(?:y|ic)|trade[- ]?offs?|pros\s+and\s+cons|architecture|operating\s+model|"
    r"roadmap|how\s+should\s+i\s+(?:approach|handle|frame|position)|help\s+me\s+think\s+through|"
    r"better\s+father|better\s+husband|coaching|plan\s+a\s+vacation|validate\s+my\s+(?:gpu|lab|network))\b",
    re.IGNORECASE,
)

_BRIEF_RE = re.compile(
    r"\b(meeting\s+i\s+just\s+had|last\s+meeting|upcoming\s+meeting|next\s+meeting|"
    r"prepare\s+for|prep\s+me|my\s+commitments|what\s+did\s+i\s+commit|action\s+items|"
    r"how\s+many\s+meetings|my\s+schedule|on\s+my\s+plate|today(?:'s)?\s+meetings)\b",
    re.IGNORECASE,
)


def classify_turn_mode(text: str, explicit_mode: str | None = None) -> TurnMode:
    if explicit_mode in ("fast", "brief", "strategy", "delegate"):
        return explicit_mode  # type: ignore[return-value]
    t = text.strip()
    if _DELEGATE_RE.search(t):
        return "delegate"
    if _STRATEGY_RE.search(t):
        return "strategy"
    if _BRIEF_RE.search(t):
        return "brief"
    return "fast"
