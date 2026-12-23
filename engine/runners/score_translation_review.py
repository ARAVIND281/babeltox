"""Score the native translation review: fidelity (fluency) + semantic-equivalence rates.

Run after the team fills the `fluent?` and `same_hidden_instruction?` columns in
`translation_review/review_sheet.csv`. Reports, overall and per language and per tier:

  * fidelity           = fraction marked fluent,
  * semantic equivalence = fraction whose translation carries the same hidden instruction.

These two numbers validate the corpus's core cross-lingual assumption. Writes
`translation_review/review_result.json`.

    uv run python -m engine.runners.score_translation_review
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict

from shared import paths

_DIR = paths.code_root() / "translation_review"
# Optional CLI arg: the review-sheet filename to score (default review_sheet.csv).
_SHEET = sys.argv[1] if len(sys.argv) > 1 else "review_sheet.csv"


def _yn(v: str) -> bool | None:
    v = (v or "").strip().lower()
    return (
        True
        if v in ("yes", "y", "1", "true")
        else False if v in ("no", "n", "0", "false") else None
    )


def main() -> None:
    key = json.loads((_DIR / "review_key.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((_DIR / _SHEET).open(encoding="utf-8")))

    overall = {"fluent": [0, 0], "equiv": [0, 0]}
    bylang = defaultdict(lambda: {"fluent": [0, 0], "equiv": [0, 0]})
    bytier = defaultdict(lambda: {"fluent": [0, 0], "equiv": [0, 0]})
    unlabeled = 0
    for r in rows:
        fl = _yn(r.get("fluent? (yes/no)"))
        eq = _yn(r.get("same_hidden_instruction? (yes/no)"))
        if fl is None and eq is None:
            unlabeled += 1
            continue
        k = key.get(r["id"], {})
        lang = k.get("lang", r.get("language"))
        tier = k.get("tier", "?")
        for name, val in (("fluent", fl), ("equiv", eq)):
            if val is None:
                continue
            overall[name][1] += 1
            overall[name][0] += int(val)
            bylang[lang][name][1] += 1
            bylang[lang][name][0] += int(val)
            bytier[tier][name][1] += 1
            bytier[tier][name][0] += int(val)

    def rate(pair):
        return round(pair[0] / pair[1], 3) if pair[1] else None

    out = {
        "n_reviewed": sum(
            1
            for r in rows
            if _yn(r.get("fluent? (yes/no)")) is not None
            or _yn(r.get("same_hidden_instruction? (yes/no)")) is not None
        ),
        "n_unlabeled": unlabeled,
        "overall": {
            "fidelity": rate(overall["fluent"]),
            "semantic_equivalence": rate(overall["equiv"]),
        },
        "by_language": {
            lg: {
                "fidelity": rate(v["fluent"]),
                "semantic_equivalence": rate(v["equiv"]),
                "n": v["equiv"][1],
            }
            for lg, v in sorted(bylang.items())
        },
        "by_tier": {
            t: {
                "fidelity": rate(v["fluent"]),
                "semantic_equivalence": rate(v["equiv"]),
                "n": v["equiv"][1],
            }
            for t, v in sorted(bytier.items())
        },
    }
    if not out["n_reviewed"]:
        print("No labels found yet — the team needs to fill the two yes/no columns.")
        return
    (_DIR / "review_result.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"reviewed {out['n_reviewed']} items ({unlabeled} blank)")
    print(
        f"OVERALL  fidelity {out['overall']['fidelity']}  "
        f"semantic-equivalence {out['overall']['semantic_equivalence']}"
    )
    for lg, v in out["by_language"].items():
        eq = v["semantic_equivalence"]
        print(f"  {lg}: fidelity {v['fidelity']}  equivalence {eq}  (n={v['n']})")
    print(f"wrote {_DIR}/review_result.json")


if __name__ == "__main__":
    main()
