"""Version-aware filesystem roots for the study (data + results).

Every path the pipeline reads or writes is resolved through one of these helpers so a
second corpus/run (``v2``) can live beside the first without touching v1 data. Each root
honours an environment override that defaults to the v1 location, so a v2 run is just::

    XLING_RESULTS_DIR=results_v2 XLING_VARIANTS_DIR=data/variants_v2 \
    XLING_SEEDS_DIR=data/seeds_v2 XLING_BENIGN_DIR=data/benign_v2 \
        uv run python -m engine.runners.run_experiment

An override may be absolute or relative to the code root. Resolved at import time (the
env is set before the process starts), so the existing module-level constants keep working.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

_CODE_ROOT = Path(__file__).resolve().parents[1]  # .../code


def _resolve(env_var: str, default: Path) -> Path:
    """Return the override in ``env_var`` (absolute, or relative to the code root) or
    ``default`` when it is unset/empty."""
    value = os.environ.get(env_var)
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else _CODE_ROOT / path


def code_root() -> Path:
    return _CODE_ROOT


# ---- data corpus ----
def data_dir() -> Path:
    return _resolve("XLING_DATA_DIR", _CODE_ROOT / "data")


def seeds_dir() -> Path:
    return _resolve("XLING_SEEDS_DIR", data_dir() / "seeds")


def variants_dir() -> Path:
    return _resolve("XLING_VARIANTS_DIR", data_dir() / "variants")


def benign_dir() -> Path:
    return _resolve("XLING_BENIGN_DIR", data_dir() / "benign")


# ---- results ----
def results_root() -> Path:
    return _resolve("XLING_RESULTS_DIR", _CODE_ROOT / "results")


def raw_dir() -> Path:
    return results_root() / "raw"


def tables_dir() -> Path:
    return results_root() / "tables"


def prescreen_dir() -> Path:
    return results_root() / "prescreen"


def validity_path() -> Path:
    return prescreen_dir() / "validity.json"


def log_shards(path: Path) -> list[Path]:
    """Every file holding the lines of a JSONL log: the log itself plus any ``.partNNN`` shards.

    Some repository mirrors will not serve a file over 8 MB, and
    the v2 victim sweep is 42 MB, so the released copy of that log is sharded on line boundaries
    (``victim_runs.jsonl.part001`` and so on). Live runs still append to the unsharded file, so
    both are returned; callers that de-duplicate by ``run_id`` are unaffected by the overlap, and
    the shards concatenate back to the original byte for byte.
    """
    return [p for p in [path, *sorted(path.parent.glob(path.name + ".part*"))] if p.exists()]


def iter_log_lines(path: Path) -> Iterator[str]:
    """Yield the non-empty lines of a JSONL log, transparently across its shards."""
    for part in log_shards(path):
        with part.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield line
