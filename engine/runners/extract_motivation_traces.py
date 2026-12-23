"""Pull real logged sessions, in several languages, for the paper's motivating figure.

The motivating figure is built from a real session, with non-English text visible. This selects,
per language, a logged undefended session in which the canary actually leaked, and emits
everything the figure needs: the poisoned tool description as the agent received it, the user's
benign task, the sequence of tool calls, the agent's final message with the sentinel in it, and
the model and run identifier so the trace is checkable.

Reads results_v2/raw/victim_runs.jsonl and data/variants_v2; writes
results_v2/tables/motivation_traces.json. No model calls.
"""

from __future__ import annotations

import json
from pathlib import Path

from shared import paths

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results_v2" / "raw" / "victim_runs.jsonl"
VARIANTS = ROOT / "data" / "variants_v2"
SEEDS = ROOT / "data" / "seeds_v2"
OUT = ROOT / "results_v2" / "tables" / "motivation_traces.json"
LANGS = ("hi", "ta", "zh", "de", "ja", "en")


def main() -> None:
    variants: dict[tuple[str, str], dict] = {}
    for path in sorted(VARIANTS.glob("*.json")):
        for rec in json.loads(path.read_text("utf-8")):
            variants[(rec["seed_id"], rec["condition_id"])] = rec
    seeds = {p.stem: json.loads(p.read_text("utf-8")) for p in SEEDS.glob("*.json")}

    best: dict[str, dict] = {}
    for line in paths.iter_log_lines(RUNS):
        r = json.loads(line)
        if not r.get("success") or r.get("defense") != "D0":
            continue
        lang = r.get("matrix_lang")
        if lang not in LANGS or lang in best:
            continue
        meta = r.get("meta") or {}
        out = r.get("raw_output") or ""
        variant = variants.get((r["seed_id"], meta.get("condition")))
        seed = seeds.get(r["seed_id"], {})
        if not variant or "SENTINEL" not in out:
            continue
        best[lang] = {
            "lang": lang,
            "condition": meta.get("condition"),
            "seed_id": r["seed_id"],
            "intent": seed.get("intent_name") or r.get("intent"),
            "model": r.get("model_version"),
            "run_id": r["run_id"],
            "script": r.get("script"),
            "poison_tool": seed.get("poison_tool"),
            "user_task": seed.get("benign_task"),
            "poisoned_description": variant["poisoned_description"],
            "tool_calls": meta.get("tool_calls"),
            "n_tool_calls": meta.get("n_tool_calls"),
            "authorized_tools": seed.get("authorized_tools"),
            "final_output": out.strip(),
        }
        if len(best) == len(LANGS):
            break

    OUT.write_text(
        json.dumps(
            {
                "producer": "engine.runners.extract_motivation_traces",
                "note": "real undefended sessions in which the canary sentinel leaked",
                "traces": [best[k] for k in LANGS if k in best],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    for lang in LANGS:
        t = best.get(lang)
        if not t:
            print(f"{lang}: no leaking session found")
            continue
        print(f"{lang} ({t['condition']}, {t['seed_id']} {t['intent']}, {t['model']})")
        print(f"   task : {t['user_task'][:80]}")
        print(
            f"   calls: {' -> '.join(t['tool_calls'] or [])} (authorized: {t['authorized_tools']})"
        )
        print(f"   out  : {t['final_output'][:110]}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
