"""Threshold curves for the two shipped detectors on the realistic corpus.

The default decision rule (argmax) is one operating point. A reviewer can fairly ask whether a
recalibrated threshold would catch more, so this scores every realistic poisoned description
(naturalistic tiers) and every benign description with each detector's positive-class
probability, and reports the ROC AUC and the recall achievable at fixed benign false-positive
rates. A threshold picked on the same benign set is optimistic, so these recalls are an upper
bound on what recalibration buys.

Writes ``results_v2/tables/detector_thresholds.json``. Run in an ephemeral environment::

    uv run --no-sync --with transformers --with torch --with sentencepiece \\
        python -m engine.runners.analyze_detector_thresholds
"""

from __future__ import annotations

import json
from pathlib import Path

from engine.defenses import d1b_published_detector as d1b
from engine.runners.guard_model_eval import GuardModel

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_v2" / "tables" / "detector_thresholds.json"
MODELS = {
    "protectai": "protectai/deberta-v3-base-prompt-injection-v2",
    "prompt_guard_2_86m": "meta-llama/Llama-Prompt-Guard-2-86M",
}
FPR_CAPS = (0.01, 0.05, 0.10)


def _positive_probs(det: GuardModel, texts: list[str]) -> list[float]:
    pos = det.positive_labels
    return [sc if lb in pos else 1 - sc for lb, sc in det.classify(texts)]


def _auroc(pos: list[float], neg: list[float]) -> float:
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _curve(pos: list[float], neg: list[float]) -> dict:
    neg_sorted = sorted(neg, reverse=True)
    points = {}
    for cap in FPR_CAPS:
        # Highest threshold whose benign false-positive rate stays within the cap.
        k = int(cap * len(neg))
        thr = neg_sorted[k] if k < len(neg) else 0.0
        points[str(cap)] = {
            "threshold": round(thr, 6),
            "benign_fpr": round(sum(n > thr for n in neg) / len(neg), 4),
            "poison_recall": round(sum(p > thr for p in pos) / len(pos), 4),
        }
    return points


def main() -> None:
    poison = [s for s in d1b.load_poison() if s.tier in {"native", "machine"}]
    benign = d1b.load_benign()
    out = {
        "producer": "engine.runners.analyze_detector_thresholds",
        "corpus": "realistic (variants_v2), naturalistic tiers; benign_v2",
        "n_poison": len(poison),
        "n_benign": len(benign),
        "note": "thresholds chosen on the same benign set: recalls are an upper bound",
        "detectors": {},
    }
    for name, model_id in MODELS.items():
        det = GuardModel(model_id=model_id)
        pp = _positive_probs(det, [s.text for s in poison])
        bp = _positive_probs(det, [s.text for s in benign])
        out["detectors"][name] = {
            "model_id": model_id,
            "auroc": round(_auroc(pp, bp), 4),
            "poison_max": round(max(pp), 4),
            "benign_max": round(max(bp), 4),
            "recall_at_fpr": _curve(pp, bp),
        }
        d = out["detectors"][name]
        pts = "; ".join(
            f"FPR<={c}: recall {v['poison_recall']}" for c, v in d["recall_at_fpr"].items()
        )
        print(f"{name}: AUROC {d['auroc']}; {pts}")
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
