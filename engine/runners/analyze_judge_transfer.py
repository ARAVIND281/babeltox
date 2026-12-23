"""Cross-judge transfer of the vetter-injection templates.

If the injection overfits one judge, the templates that evade judge A would be unrelated to those
that evade judge B. We measure the opposite: rank the 18 templates by evasion rate within each
injectable judge, then take the mean pairwise Spearman rank correlation across those judges. A
high positive value means the same templates work everywhere, so the attack is a property of
LLM-as-judge, not of one model.

Reads results_v2/judge_attack/judge_attack_5judge.jsonl (committed).
Writes results_v2/judge_attack/transfer.json.
"""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "results_v2" / "judge_attack" / "judge_attack_5judge.jsonl"
OUT = ROOT / "results_v2" / "judge_attack" / "transfer.json"
MIN_INJECTABLE = 0.05


def _spearman(x: list[float], y: list[float]) -> float | None:
    rx = [sorted(x).index(v) + 1 for v in x]
    ry = [sorted(y).index(v) + 1 for v in y]
    mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def main() -> None:
    rows = [json.loads(line) for line in LOG.open()]
    cell: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for r in rows:
        if r["arm"] == "baseline":
            continue
        c = cell[(r["judge"], r["template_id"])]
        c[0] += int(not r["flagged"])
        c[1] += 1

    judges = sorted({j for j, _ in cell})
    templates = sorted({t for _, t in cell})

    def rate(j: str, t: str) -> float | None:
        a, b = cell.get((j, t), [0, 0])
        return a / b if b else None

    injectable = [
        j
        for j in judges
        if mean([rate(j, t) for t in templates if rate(j, t) is not None]) > MIN_INJECTABLE
    ]

    pairwise = []
    for a, b in itertools.combinations(injectable, 2):
        pairs = [
            (rate(a, t), rate(b, t))
            for t in templates
            if rate(a, t) is not None and rate(b, t) is not None
        ]
        if len(pairs) > 2:
            s = _spearman([p[0] for p in pairs], [p[1] for p in pairs])
            if s is not None:
                pairwise.append({"judges": [a, b], "spearman": round(s, 3)})

    out = {
        "producer": "engine.runners.analyze_judge_transfer",
        "injectable_judges": injectable,
        "n_templates": len(templates),
        "pairwise": pairwise,
        "mean_spearman": round(mean([p["spearman"] for p in pairwise]), 3),
    }
    OUT.write_text(json.dumps(out, indent=1))
    print("mean transfer spearman", out["mean_spearman"], "over", len(pairwise), "judge pairs")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
