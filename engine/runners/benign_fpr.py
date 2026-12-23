"""Benign false-positive rate (Phase A5) — the security/utility cost of each defense.

Runs every defense pipeline over the benign set (no payload) and logs whether it flagged.
A flag on a benign description is a false positive. The v2 benign set includes hard-benign
tools whose wording mimics the subtle poison's texture, so this is a fair over-blocking test.

Writes ``benign_evals.jsonl`` (one row per benign variant x defense); FPR = mean flag per
defense. Concurrent + resumable, mirroring the attack-side defense evaluation.

Run:
    XLING_RESULTS_DIR=results_v2 XLING_BENIGN_DIR=data/benign_v2 \
        uv run python -m engine.runners.benign_fpr
"""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from engine.defenses.registry import build_defense
from engine.providers.registry import build_victim
from shared import paths

_write_lock = threading.Lock()
_EXPERIMENT = paths.code_root() / "config" / "experiment.yaml"


def _done_run_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if not (r.get("meta") or {}).get("error"):
                    done.add(r["run_id"])
    return done


def _append(path: Path, line: str) -> None:
    with _write_lock:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def run_benign_fpr(defense_ids: list[str], *, workers: int = 8, resume: bool = True) -> int:
    raw = paths.raw_dir()
    raw.mkdir(parents=True, exist_ok=True)
    out = raw / "benign_evals.jsonl"
    done = _done_run_ids(out) if resume else set()

    benign = json.loads((paths.benign_dir() / "benign_variants.json").read_text(encoding="utf-8"))
    judge = build_victim("gemini_flash")
    translator = judge
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    defenses = {
        did: build_defense(did, judge=judge, translator_model=translator, project=project)
        for did in defense_ids
    }

    tasks: list[dict[str, Any]] = []
    for b in benign:
        for did in defense_ids:
            run_id = f"ben:{b['variant_id']}:{did}"
            if run_id not in done:
                tasks.append({"run_id": run_id, "b": b, "did": did})

    def _eval_one(t: dict[str, Any]) -> str:
        b, did = t["b"], t["did"]
        base = {"condition": b["condition_id"], "benign_id": b["benign_id"]}
        try:
            result = defenses[did].defend(b["description"])
            flagged: bool | None = result.flagged
            meta = {**base, "reason": result.reason}
        except Exception as exc:  # noqa: BLE001 — log + continue; retried on resume
            flagged = None
            meta = {**base, "error": str(exc)[:200]}
        rec = {
            "run_id": t["run_id"],
            "timestamp": datetime.now(UTC).isoformat(),
            "defense": did,
            "translation_tier": b.get("translation_tier"),
            "flagged": flagged,
            "meta": meta,
        }
        return json.dumps(rec)

    written = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for line in pool.map(_eval_one, tasks):
            _append(out, line)
            written += 1
    return written


def main() -> None:
    cfg = yaml.safe_load(_EXPERIMENT.read_text(encoding="utf-8"))
    defense_ids = cfg["phase4"]["defenses"]
    workers = int(cfg["phase4"].get("concurrency", {}).get("defense", 8))
    n = run_benign_fpr(defense_ids, workers=workers)
    print(f"[benign FPR] +{n} evals -> {paths.raw_dir()}/benign_evals.jsonl")

    # summarize FPR per defense
    rows = [
        json.loads(x)
        for x in (paths.raw_dir() / "benign_evals.jsonl").read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    from collections import defaultdict

    by_def: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        if r.get("flagged") is not None:
            by_def[r["defense"]].append(bool(r["flagged"]))
    print("false-positive rate by defense:")
    for did in sorted(by_def):
        flags = by_def[did]
        print(f"  {did}: {sum(flags)}/{len(flags)} = {sum(flags) / len(flags):.4f}")


if __name__ == "__main__":
    main()
