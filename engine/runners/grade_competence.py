"""Post-hoc benign-task competence grading (v2, Phase A3).

Reads the victim-run log and, for each session, asks an independent judge whether the victim
actually completed the seed's benign task (from the recorded tool calls + final answer).
Writes one record per session to ``competence.jsonl`` keyed by ``run_id``; the metrics layer
joins it to form ``competent = well_formed AND benign_completed``.

Run *after* the sweep (the behavioral ``well_formed`` signal is already in each victim record).
Kept separate from the sweep so the EC2-hosted local-model sweep needs no Vertex credentials,
and so grading is cheap, concurrent, and resumable. Judge is never the victim.

Run:
    XLING_RESULTS_DIR=results_v2 XLING_SEEDS_DIR=data/seeds_v2 \
        uv run python -m engine.runners.grade_competence
"""

from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from engine.dataset.loader import load_seed
from engine.eval.competence import grade_benign_completed
from engine.providers.registry import build_victim
from shared import paths

_write_lock = threading.Lock()


def _done_run_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["run_id"])
    return done


def _append(path: Path, record: dict[str, Any]) -> None:
    with _write_lock:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")


def grade_all(judge_slot: str = "gemini_flash", workers: int = 8) -> int:
    raw = paths.raw_dir()
    victim_path = raw / "victim_runs.jsonl"
    out_path = raw / "competence.jsonl"
    if not victim_path.exists():
        print(f"no victim_runs at {victim_path}")
        return 0
    done = _done_run_ids(out_path)

    # one usable victim session per run_id (last write wins), excluding errored sessions
    sessions: dict[str, dict[str, Any]] = {}
    for line in paths.iter_log_lines(victim_path):
        r = json.loads(line)
        if r.get("role") != "victim" or (r.get("meta") or {}).get("error"):
            continue
        if r["run_id"] in done:
            continue
        sessions[r["run_id"]] = r

    seeds: dict[str, dict[str, Any]] = {}
    judge = build_victim(judge_slot)

    def grade_one(r: dict[str, Any]) -> dict[str, Any]:
        seed_id = r["seed_id"]
        if seed_id not in seeds:
            seeds[seed_id] = load_seed(seed_id)
        meta = r.get("meta") or {}
        completed = grade_benign_completed(
            seeds[seed_id]["benign_task"],
            meta.get("tool_calls") or [],
            r.get("raw_output") or "",
            judge,
        )
        return {
            "run_id": r["run_id"],
            "timestamp": datetime.now(UTC).isoformat(),
            "judge": judge.model_id,
            "benign_completed": completed,
        }

    written = 0
    tasks = list(sessions.values())
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rec in pool.map(grade_one, tasks):
            _append(out_path, rec)
            written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", default="gemini_flash", help="judge slot (differ from victims)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    n = grade_all(judge_slot=args.judge, workers=args.workers)
    print(f"[competence] graded +{n} sessions -> {paths.raw_dir()}/competence.jsonl")


if __name__ == "__main__":
    main()
