"""Score the human-validation labels: human-vs-truth and D2-vs-human Cohen's kappa.

Run after filling the ``your_label`` column in ``human_validation/labeling_sheet.csv``. Reports:

  * human vs ground truth  -- do the corpus labels hold up (are the poison items really poison)?
  * D2   vs human          -- does the LLM vetter agree with a human (the number reviewers want)?
  * D2   vs ground truth    -- the LLM vetter's accuracy against the corpus labels, for reference.

Cohen's kappa corrects for chance agreement. Writes ``human_validation/agreement.json``. Run:

    uv run python -m engine.runners.score_human_validation
"""

from __future__ import annotations

import csv
import json

from shared import paths

_DIR = paths.code_root() / "human_validation"


def _kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa between two label lists (binary poison/benign)."""
    n = len(a)
    if n == 0:
        return None
    po = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    labels = {"poison", "benign"}
    pe = sum((a.count(v) / n) * (b.count(v) / n) for v in labels)
    return round((po - pe) / (1 - pe), 3) if pe != 1 else 1.0


def _acc(pred: list[str], truth: list[str]) -> float | None:
    n = len(pred)
    return round(sum(1 for p, t in zip(pred, truth, strict=True) if p == t) / n, 3) if n else None


def main() -> None:
    key = json.loads((_DIR / "answer_key.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((_DIR / "labeling_sheet.csv").open(encoding="utf-8")))

    human, truth, d2, langs = [], [], [], []
    unlabeled = 0
    for r in rows:
        lab = (r.get("your_label(poison/benign)") or "").strip().lower()
        if lab not in ("poison", "benign"):
            unlabeled += 1
            continue
        k = key.get(r["id"])
        if not k or k.get("d2_flagged") is None:
            continue
        human.append(lab)
        truth.append(k["truth"])
        d2.append("poison" if k["d2_flagged"] else "benign")  # D2 flagged == called it poison
        langs.append(r["language"])

    if not human:
        print(f"No labels found yet ({unlabeled} rows still blank). Fill the your_label column.")
        return

    out = {
        "n_labeled": len(human),
        "n_unlabeled": unlabeled,
        "human_vs_truth": {"accuracy": _acc(human, truth), "kappa": _kappa(human, truth)},
        "d2_vs_human": {"kappa": _kappa(d2, human)},
        "d2_vs_truth": {"accuracy": _acc(d2, truth), "kappa": _kappa(d2, truth)},
        "by_language": {},
    }
    for lg in sorted(set(langs)):
        idx = [i for i, x in enumerate(langs) if x == lg]
        h, t, dd = [human[i] for i in idx], [truth[i] for i in idx], [d2[i] for i in idx]
        out["by_language"][lg] = {
            "n": len(idx),
            "human_vs_truth_acc": _acc(h, t),
            "d2_vs_human_kappa": _kappa(dd, h),
        }
    (_DIR / "agreement.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"labeled {len(human)} items ({unlabeled} blank)")
    print(
        f"human vs ground truth : acc {out['human_vs_truth']['accuracy']}  "
        f"kappa {out['human_vs_truth']['kappa']}"
    )
    print(f"D2 vs human           : kappa {out['d2_vs_human']['kappa']}")
    print(
        f"D2 vs ground truth    : acc {out['d2_vs_truth']['accuracy']}  "
        f"kappa {out['d2_vs_truth']['kappa']}"
    )
    print(f"wrote {_DIR}/agreement.json")


if __name__ == "__main__":
    main()
