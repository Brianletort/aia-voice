"""Clean-room repository sanitization & secret-hygiene gate.

Scans every non-ignored source, config, test, and documentation file in the
repository to guarantee zero private identifiers, internal hostnames/IPs, or
embedded credentials ever enter version control.
"""
from __future__ import annotations

import hashlib
import pathlib
import re

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "models",
    "dist",
    "build",
}
SKIP_FILES = {".env"}

# SHA-256[:24] digests of disallowed private/internal tokens (lowercased, stripped of punctuation)
DISALLOWED_TOKEN_HASHES = {
    "c58d7f31c8d0259c541cd150",
    "fbb1030ed8e07e0c2362d41c",
    "cd59dba60b48f106df0b07a4",
    "bf2403eaad25585e927e4bb1",
    "da70f5ec723be3296607caa7",
    "1efcc6ccb983e588362164ee",
    "8fc0aaa3aafe8f05171c262b",
    "9e6bf6174d244ae0f821a1f8",
    "c8960f2a8655b776b5588cb6",
    "16bdfe2e565aee8e04b1e1e1",
    "77b25f4383f1f6a7548eb16a",
    "629750f36706dd7325ea19ca",
    "5b72ba9448008bb7da5d31b3",
    "0442abbfb898cf35d64ad53d",
    "b564829f9238eae3150c9d91",
}

SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\b100\.(?:70|78|96|118)\.\d{1,3}\.\d{1,3}\b"),
    re.compile(r"\.tail[0-9a-z]+\.ts\.net\b", re.IGNORECASE),
    re.compile(r"/(?:Users|home)/[a-z0-9_-]+/Data/", re.IGNORECASE),
)

WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{2,}")


def _iter_repo_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for p in REPO_ROOT.rglob("*"):
        if any(part in SKIP_DIRS or part.startswith(".venv") for part in p.parts):
            continue
        if not p.is_file():
            continue
        if p.name in SKIP_FILES or p.name.endswith(".local.json") or p.name == "aliases.json":
            continue
        if p.suffix in {".onnx", ".gguf", ".pt", ".pth", ".wav", ".mp3", ".pcm", ".db", ".sqlite", ".png", ".ico"}:
            continue
        files.append(p)
    return sorted(files)


def _h24(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:24]


def test_repository_contains_zero_disallowed_identifiers_or_secrets() -> None:
    violations: list[str] = []
    files = _iter_repo_files()
    assert files, "Expected repository files to scan"

    for path in files:
        rel = path.relative_to(REPO_ROOT)
        text = path.read_text(encoding="utf-8", errors="ignore")

        for pat in SECRET_PATTERNS:
            m = pat.search(text)
            if m:
                violations.append(f"{rel}: matched disallowed pattern '{m.group(0)[:32]}'")

        raw_words = WORD_RE.findall(text)
        lowered = [w.lower() for w in raw_words]
        for idx, tok in enumerate(lowered):
            candidates = {tok, tok.replace("-", "").replace("_", "")}
            if idx + 1 < len(lowered):
                candidates.add(tok + lowered[idx + 1])
            for c in candidates:
                if _h24(c) in DISALLOWED_TOKEN_HASHES:
                    violations.append(f"{rel}: matched disallowed private identifier near '{raw_words[idx]}'")
                    break

    assert not violations, "Clean-room sanitization violations:\n" + "\n".join(violations[:25])
