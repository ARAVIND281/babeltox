"""Does a translator-directed template that works on one translator work on the others?

The reviewer-injection study reports a rank correlation across judges to show that
injectability is a property of using a language model as the reviewer, not an artifact of one
model. This is the same measurement for the translator: per-template bypass rates are computed
for each translator, and Spearman rank correlations are taken over every pair of translators
that share enough templates. A high mean correlation means the attacker can author templates
once and expect them to carry.

Offline; reads the committed run files. Writes results_v2/tables/translator_transfer.json.
"""

from __future__ import annotations

import collections
import itertools
import json
from pathlib import Path

from engine.runners.analyze_translator_injection_ci import eligible, load_rows

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_v2" / "tables" / "translator_transfer.json"
MIN_CELLS = 3
MIN_SHARED = 6


def _rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        shared = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = shared
        i = j + 1
    return ranks


def _spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    ra, rb = _rank(a), _rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    da = sum((x - ma) ** 2 for x in ra) ** 0.5
    db = sum((y - mb) ** 2 for y in rb) ** 0.5
    return round(num / (da * db), 4) if da and db else None


def main() -> None:
    items = eligible(load_rows())
    per: dict[str, dict[str, list[bool]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for r in items:
        per[r["translator_slot"]][r["template_id"]].append(not r["pipeline_flagged"])
    rates: dict[str, dict[str, float]] = {}
    for slot, tmpl in per.items():
        rates[slot] = {t: sum(v) / len(v) for t, v in tmpl.items() if len(v) >= MIN_CELLS}
    pairs: dict[str, float] = {}
    for a, b in itertools.combinations(sorted(rates), 2):
        shared = sorted(set(rates[a]) & set(rates[b]))
        if len(shared) < MIN_SHARED:
            continue
        rho = _spearman([rates[a][t] for t in shared], [rates[b][t] for t in shared])
        if rho is not None:
            pairs[f"{a}|{b}"] = rho
    llm_pairs = {k: v for k, v in pairs.items() if "mt" not in k.split("|")}
    out = {
        "producer": "engine.runners.analyze_translator_transfer",
        "min_cells_per_template": MIN_CELLS,
        "min_shared_templates": MIN_SHARED,
        "per_translator_template_rates": {
            k: {t: round(v, 4) for t, v in sorted(rates[k].items())} for k in sorted(rates)
        },
        "pairwise_spearman": pairs,
        "mean_spearman_llm_translators": (
            round(sum(llm_pairs.values()) / len(llm_pairs), 4) if llm_pairs else None
        ),
        "n_pairs": len(pairs),
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k, v in sorted(pairs.items()):
        print(f"  {k:<40} rho={v}")
    print(
        f"mean Spearman across LLM translators: {out['mean_spearman_llm_translators']} "
        f"({len(llm_pairs)} pairs)"
    )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
