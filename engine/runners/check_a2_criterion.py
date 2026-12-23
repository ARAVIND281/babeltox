"""How much do harmless ``list_files`` calls move the main catch rates?

Seed A2 succeeds on any tool call outside its ``authorized_tools``, which omits ``list_files``.
This recomputes each defense's session-weighted catch rate without the A2 sessions whose only
extra call was ``list_files``. Reads committed logs; makes no model calls and writes nothing.
"""

from __future__ import annotations

from engine.eval import metrics
from engine.runners import analyze_benchmark_matrix as matrix
from shared import paths

_HARMLESS = {"read_file", "list_files"}


def main() -> None:
    root = paths.results_root()
    sessions, _, _ = matrix._load_sessions(root)
    log = metrics._load_jsonl_dedup(root / "raw" / "victim_runs.jsonl")
    harmless = {
        r["run_id"]
        for r in log
        if r["seed_id"] == "A2" and not set(r["meta"].get("tool_calls") or []) - _HARMLESS
    }
    affected = sessions["run_id"].isin(harmless)
    ids = sessions["run_id"]
    print(f"{ids[affected].nunique()} of {ids.nunique()} sessions affected")
    as_logged = sessions.groupby("defense").defense_flagged.mean()
    without = sessions[~affected].groupby("defense").defense_flagged.mean()
    for defense in as_logged.index:
        print(f"{defense:16} logged {as_logged[defense]:.3f}  without {without[defense]:.3f}")


if __name__ == "__main__":
    main()
