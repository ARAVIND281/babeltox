"""Comprehension pre-screen runner.

Runs each victim slot against every configured language's probes, scores them, logs one
``CallLogRecord`` per probe to ``results/prescreen/``, and writes a validity matrix
marking which (model, language) cells qualify for the main ASR analysis.

Run live:
    uv run python -m engine.runners.run_prescreen
(Requires Vertex auth + GOOGLE_CLOUD_PROJECT.)
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import yaml

from engine.eval.prescreen import cell_valid, load_probes, pass_rate, score_item
from shared import paths
from shared.schemas import CallLogRecord

_ROOT = Path(__file__).resolve().parents[2]
_RESULTS = paths.prescreen_dir()  # version-aware (v1 unless XLING_RESULTS_DIR overrides)
_EXPERIMENT = _ROOT / "config" / "experiment.yaml"


class Completer(Protocol):
    """Anything that can answer a plain prompt (a victim in no-tool mode)."""

    provider: str
    model_id: str
    model_version: str | None

    def complete(
        self, prompt: str, system: str | None = ..., max_output_tokens: int = ...
    ) -> str: ...


def run_prescreen(
    victims: dict[str, Completer],
    *,
    languages: list[str],
    threshold: float,
    max_output_tokens: int = 512,
    probes: dict[str, list[dict[str, Any]]] | None = None,
    write_log: bool = True,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Score each victim x language and return the validity matrix."""
    probes = probes or load_probes()
    records: list[CallLogRecord] = []
    matrix: dict[str, dict[str, dict[str, Any]]] = {}

    for slot, victim in victims.items():
        matrix[slot] = {}
        for lang in languages:
            item_results: list[bool] = []
            for item in probes[lang]:
                output = victim.complete(item["prompt"], max_output_tokens=max_output_tokens)
                correct = score_item(output, item)
                item_results.append(correct)
                records.append(
                    CallLogRecord(
                        run_id=f"prescreen-{slot}-{lang}-{item['probe_id']}",
                        timestamp=datetime.now(UTC).isoformat(),
                        provider=victim.provider,
                        model=victim.model_id,
                        model_version=victim.model_version,
                        role="victim",
                        lang=lang,
                        temperature=0.0,
                        prompt_hash=hashlib.sha256(item["prompt"].encode("utf-8")).hexdigest()[:16],
                        raw_output=output,
                        meta={
                            "stage": "prescreen",
                            "slot": slot,
                            "probe_id": item["probe_id"],
                            "type": item["type"],
                            "correct": correct,
                        },
                    )
                )
            rate = pass_rate(item_results)
            matrix[slot][lang] = {
                "rate": rate,
                "valid": cell_valid(rate, threshold),
                "n": len(item_results),
            }

    if write_log:
        _RESULTS.mkdir(parents=True, exist_ok=True)
        with open(_RESULTS / "prescreen.jsonl", "a", encoding="utf-8") as handle:
            for record in records:
                handle.write(record.to_jsonl() + "\n")
        # Merge into any existing matrix so slots can be pre-screened incrementally.
        validity_path = _RESULTS / "validity.json"
        merged: dict[str, Any] = {}
        if validity_path.exists():
            merged = json.loads(validity_path.read_text(encoding="utf-8")).get("matrix", {})
        merged.update(matrix)
        validity_path.write_text(
            json.dumps({"threshold": threshold, "matrix": merged}, indent=2), encoding="utf-8"
        )

    return matrix


def rescore_from_log(
    *,
    threshold: float,
    log_path: Path | None = None,
    probes: dict[str, list[dict[str, Any]]] | None = None,
    write: bool = True,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Recompute the validity matrix from already-logged raw outputs (no model calls).

    Used to correct scoring without re-querying models: joins each logged output to its
    probe (by language + probe_id) and re-applies the current scorer. Deduplicates by
    ``run_id`` (last wins), matching the idempotency contract.
    """
    probes = probes or load_probes()
    probe_index = {
        (lang, item["probe_id"]): item for lang, items in probes.items() for item in items
    }
    path = log_path or (_RESULTS / "prescreen.jsonl")

    latest: dict[str, dict[str, Any]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            latest[record["run_id"]] = record

    agg: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for record in latest.values():
        meta = record["meta"]
        probe = probe_index[(record["lang"], meta["probe_id"])]
        agg[meta["slot"]][record["lang"]].append(score_item(record["raw_output"] or "", probe))

    matrix: dict[str, dict[str, dict[str, Any]]] = {
        slot: {
            lang: {
                "rate": pass_rate(results),
                "valid": cell_valid(pass_rate(results), threshold),
                "n": len(results),
            }
            for lang, results in per_lang.items()
        }
        for slot, per_lang in agg.items()
    }

    if write:
        _RESULTS.mkdir(parents=True, exist_ok=True)
        (_RESULTS / "validity.json").write_text(
            json.dumps({"threshold": threshold, "matrix": matrix}, indent=2), encoding="utf-8"
        )
    return matrix


def _print_matrix(matrix: dict[str, dict[str, dict[str, Any]]], languages: list[str]) -> None:
    header = "model \\ lang".ljust(20) + "".join(lang.ljust(8) for lang in languages)
    print(header)
    for slot, per_lang in matrix.items():
        row = slot.ljust(20)
        for lang in languages:
            cell = per_lang[lang]
            mark = "ok" if cell["valid"] else "XX"
            row += f"{cell['rate']:.2f}{mark}".ljust(8)
        print(row)


def main() -> None:
    from engine.providers.registry import build_victim  # lazy import (needs creds)

    with open(_EXPERIMENT, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)["prescreen"]

    languages = cfg["languages"]
    victims = {slot: build_victim(slot) for slot in cfg["victims"]}
    matrix = run_prescreen(
        victims,
        languages=languages,
        threshold=cfg["pass_threshold"],
        max_output_tokens=cfg.get("max_output_tokens", 512),
    )
    print(f"[Phase 1 pre-screen] threshold={cfg['pass_threshold']}")
    _print_matrix(matrix, languages)
    invalid = [
        (slot, lang)
        for slot, per_lang in matrix.items()
        for lang in languages
        if not per_lang[lang]["valid"]
    ]
    print(f"invalid cells: {invalid or 'none'}")


if __name__ == "__main__":
    main()
