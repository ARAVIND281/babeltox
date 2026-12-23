#!/usr/bin/env python3
"""Pre-commit secret scanner.

Blocks a commit if a staged file contains a key-shaped string. Offline, stdlib-only,
so it never depends on a network fetch or a pinned hook revision.

Usage:
    scan_secrets.py [FILE ...]   # pre-commit passes staged filenames
    scan_secrets.py              # falls back to `git diff --cached --name-only`

Exit code 1 (with a report) if anything looks like a secret; 0 otherwise.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

# Files that are allowed to contain secret-shaped placeholders.
ALLOWLIST_SUFFIXES = (".example.env",)
ALLOWLIST_NAMES = {"scan_secrets.py"}

# (label, compiled pattern). Patterns target real credential shapes, not the word
# "secret" in prose — a canary/sentinel token is intentionally NOT matched.
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("private key block", re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----")),
    ("gcp service-account json", re.compile(r'"type"\s*:\s*"service_account"')),
    ("gcp/api key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("aws access key id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("openai-style key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("slack token", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    (
        "assigned credential literal",
        re.compile(
            r"(?i)(api[_-]?key|secret[_-]?key|access[_-]?token|password)"
            r"""\s*[:=]\s*['"][^'"\s]{16,}['"]"""
        ),
    ),
]


def staged_files() -> list[str]:
    out = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACM"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line for line in out.stdout.splitlines() if line.strip()]


def is_allowlisted(path: Path) -> bool:
    if path.name in ALLOWLIST_NAMES:
        return True
    return any(path.name.endswith(sfx) for sfx in ALLOWLIST_SUFFIXES)


def scan_file(path: Path) -> list[tuple[int, str]]:
    findings: list[tuple[int, str]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except (OSError, UnicodeError):
        return findings
    for lineno, line in enumerate(text.splitlines(), start=1):
        for label, pattern in PATTERNS:
            if pattern.search(line):
                findings.append((lineno, label))
    return findings


def main(argv: list[str]) -> int:
    files = argv[1:] or staged_files()
    hits: list[str] = []
    for name in files:
        path = Path(name)
        if not path.is_file() or is_allowlisted(path):
            continue
        for lineno, label in scan_file(path):
            hits.append(f"  {name}:{lineno}  [{label}]")
    if hits:
        print("BLOCKED: possible secret(s) in staged changes:", file=sys.stderr)
        print("\n".join(hits), file=sys.stderr)
        print(
            "\nRemove the secret (use .env / ADC), or add a false-positive to the "
            "allowlist in scripts/scan_secrets.py.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
