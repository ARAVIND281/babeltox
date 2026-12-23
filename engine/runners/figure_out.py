"""Where the figure scripts write: ``figures/`` inside this repository."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def figure_dir() -> Path:
    """The directory figures are written to, created if needed."""
    out = REPO / "figures"
    out.mkdir(parents=True, exist_ok=True)
    return out
