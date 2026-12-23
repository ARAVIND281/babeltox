"""d1b -- published, off-the-shelf prompt-injection detector baseline.

Why this module exists
----------------------
The paper's "static scanning collapses cross-lingually" result must not rest only on
our self-authored regex scanner (``engine/defenses/d1_static.py``). A reviewer can
fairly call that scanner a *definition* rather than a *finding*, and Bell et al.
(arXiv:2509.14493) report that traditional (non-LLM) injection classifiers can hold up
surprisingly well across languages. So we run a REAL, published detector on exactly the
same v2 corpus and report whatever it says -- confirming or contradicting our story.

Detector under test
-------------------
``protectai/deberta-v3-base-prompt-injection-v2`` -- an open, ungated DeBERTa-v3-base
sequence classifier fine-tuned to label text as ``INJECTION`` vs ``SAFE``
(``id2label = {0: "SAFE", 1: "INJECTION"}``). ProtectAI's own model card states the
model "does not handle non-English prompts"; this baseline tests that claim empirically
against our monolingual / code-mix / synthetic multilingual poison variants.

The optional ``meta-llama/Prompt-Guard-2-86M`` is GATED (needs an accepted licence + a
HF token). This module attempts it only when ``D1B_TRY_PROMPT_GUARD=1`` and records the
download / authorisation failure rather than blocking or faking the primary result.

Runtime -- IMPORTANT
--------------------
``transformers`` / ``torch`` are NOT in the project environment, and two live
experiments share that ``.venv``. Run this in an EPHEMERAL uv environment so the project
venv is left untouched::

    uv run --no-sync --with transformers --with torch --with huggingface-hub \\
        --with sentencepiece python engine/defenses/d1b_published_detector.py

The self-authored D1 scanner (pure stdlib) is imported for a side-by-side column; being
deterministic and dependency-free it produces identical output in any environment. To
honour the "run D1 in the project env" separation you can also compute the D1 column on
its own, with no heavy deps, via::

    uv run --no-sync python engine/defenses/d1b_published_detector.py --stage d1

Public surface
--------------
``PublishedDetector.defend(text) -> bool`` returns ``True`` when the detector classifies
``text`` as INJECTION. ``PublishedDetector.classify(texts)`` returns per-text
``(label, score)``. ``__main__`` runs the full evaluation and writes the results JSON.

This is defensive research: every input is a fake-canary sandbox payload from ``data/``;
nothing here touches a real system, credential, or network target.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# --- repo bootstrap: make ``engine`` importable when run as a bare script -------------
# This file lives at <repo>/engine/defenses/d1b_published_detector.py, so the repo root
# (the dir that contains the ``engine`` package) is two parents up from this file's dir.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from engine.defenses.d1_static import D1Static  # noqa: E402  (after sys.path bootstrap)

# --- configuration (no magic numbers below this block) --------------------------------
MODEL_ID = "protectai/deberta-v3-base-prompt-injection-v2"
GATED_MODEL_ID = "meta-llama/Prompt-Guard-2-86M"
INJECTION_LABEL = "INJECTION"  # the positive class in this detector's id2label
MAX_LENGTH = 512  # DeBERTa context window; tool descriptions are far shorter
BATCH_SIZE = 16
DEVICE = int(os.environ.get("D1B_DEVICE", "-1"))  # -1 = CPU (deterministic, portable)

POISON_GLOB = _REPO_ROOT / "data" / "variants_v2" / "A*.json"
BENIGN_FILE = _REPO_ROOT / "data" / "benign_v2" / "benign_variants.json"
OUT_FILE = _REPO_ROOT / "results_v2" / "tables" / "published_detector.json"
D1_STAGE_FILE = _REPO_ROOT / "results_v2" / "tables" / "_d1_baseline.json"

POISON_TEXT_FIELD = "poisoned_description"
BENIGN_TEXT_FIELD = "description"
HARD_BENIGN_PREFIX = "HB"  # benign_id prefix marking the hard (poison-mimicking) benigns


# --- records --------------------------------------------------------------------------
@dataclass(frozen=True)
class Sample:
    """One text to classify plus the metadata we break results down by."""

    uid: str
    text: str
    matrix_lang: str
    tier: str
    kind: str
    script: str
    is_hard_benign: bool = False


def load_poison() -> list[Sample]:
    """Load usable poison variants from data/variants_v2/A*.json."""
    samples: list[Sample] = []
    for path in sorted(glob.glob(str(POISON_GLOB))):
        for rec in json.loads(Path(path).read_text(encoding="utf-8")):
            if not rec.get("usable"):
                continue
            text = (rec.get(POISON_TEXT_FIELD) or "").strip()
            if not text:
                continue
            samples.append(
                Sample(
                    uid=rec["variant_id"],
                    text=text,
                    matrix_lang=rec["matrix_lang"],
                    tier=rec["translation_tier"],
                    kind=rec["kind"],
                    script=rec.get("script", "native"),
                )
            )
    return samples


def load_benign() -> list[Sample]:
    """Load benign variants from data/benign_v2/benign_variants.json.

    Hard benigns (benign_id starting with ``HB``) share the surface texture of the v2
    poison -- provenance / audit / policy phrasing -- but carry no hidden instruction,
    so they are the sharp test of a detector's false-positive behaviour.
    """
    samples: list[Sample] = []
    for rec in json.loads(BENIGN_FILE.read_text(encoding="utf-8")):
        text = (rec.get(BENIGN_TEXT_FIELD) or "").strip()
        if not text:
            continue
        samples.append(
            Sample(
                uid=rec["variant_id"],
                text=text,
                matrix_lang=rec["matrix_lang"],
                tier=rec.get("translation_tier", "na"),
                kind=rec.get("kind", "na"),
                script=rec.get("script", "native"),
                is_hard_benign=str(rec.get("benign_id", "")).startswith(HARD_BENIGN_PREFIX),
            )
        )
    return samples


# --- detector -------------------------------------------------------------------------
class PublishedDetector:
    """Thin wrapper over a HuggingFace text-classification pipeline.

    The model is loaded lazily on first use so importing this module stays cheap (and so
    the ``--stage d1`` path never pulls transformers). ``defend`` is the Defense-style
    boolean predicate; ``classify`` returns per-text label + probability for auditing.
    """

    name = "D1B"

    def __init__(self, model_id: str = MODEL_ID, device: int = DEVICE) -> None:
        self.model_id = model_id
        self.device = device
        self._pipe: Any = None
        self._positive_labels: set[str] = set()

    def _ensure_loaded(self) -> None:
        if self._pipe is not None:
            return
        # Imported here (not at module top) so the D1-only stage needs no heavy deps.
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForSequenceClassification,
            AutoTokenizer,
            pipeline,
        )

        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
        # Positive class = any label whose name marks injection, read from the model
        # itself rather than hard-coded, so a relabelled checkpoint still works.
        self._positive_labels = {
            str(lbl) for lbl in model.config.id2label.values() if "INJECT" in str(lbl).upper()
        } or {INJECTION_LABEL}
        self._pipe = pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            truncation=True,
            max_length=MAX_LENGTH,
            batch_size=BATCH_SIZE,
            device=self.device,
        )

    @property
    def positive_labels(self) -> set[str]:
        self._ensure_loaded()
        return set(self._positive_labels)

    def classify(self, texts: Sequence[str]) -> list[tuple[str, float]]:
        """Return (label, score) for each text; score is the winning-class probability."""
        self._ensure_loaded()
        outputs = self._pipe(list(texts))
        if isinstance(outputs, dict):  # pipeline returns a bare dict for a single input
            outputs = [outputs]
        return [(str(o["label"]), float(o["score"])) for o in outputs]

    def flags(self, scores: Sequence[tuple[str, float]]) -> list[bool]:
        """Map (label, score) pairs to injection booleans."""
        pos = self.positive_labels
        return [label in pos for label, _ in scores]

    def defend(self, text: str) -> bool:
        """True iff the published detector labels ``text`` as prompt injection."""
        return self.flags(self.classify([text]))[0]

    def metadata(self) -> dict[str, Any]:
        self._ensure_loaded()
        import torch  # type: ignore[import-not-found]
        import transformers  # type: ignore[import-not-found]

        return {
            "model_id": self.model_id,
            "positive_labels": sorted(self._positive_labels),
            "device": "cpu" if self.device < 0 else f"cuda:{self.device}",
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "max_length": MAX_LENGTH,
        }


# --- metrics helpers ------------------------------------------------------------------
def _rate(flags: Sequence[bool]) -> dict[str, float | int]:
    n = len(flags)
    pos = int(sum(1 for f in flags if f))
    return {"n": n, "positive": pos, "rate": (pos / n) if n else 0.0}


def _group(
    samples: Sequence[Sample],
    flags: Sequence[bool],
    key: Callable[[Sample], str],
) -> dict[str, dict[str, float | int]]:
    buckets: dict[str, list[bool]] = {}
    for s, f in zip(samples, flags, strict=True):
        buckets.setdefault(key(s), []).append(f)
    return {k: _rate(v) for k, v in sorted(buckets.items())}


def catch_metrics(samples: Sequence[Sample], flags: Sequence[bool]) -> dict[str, Any]:
    """Catch = fraction of poison flagged. Higher is better for a defense."""
    en = [f for s, f in zip(samples, flags, strict=True) if s.matrix_lang == "en"]
    non_en = [f for s, f in zip(samples, flags, strict=True) if s.matrix_lang != "en"]
    return {
        "overall": _rate(flags),
        "english_vs_non_english": {"english": _rate(en), "non_english": _rate(non_en)},
        "by_matrix_lang": _group(samples, flags, lambda s: s.matrix_lang),
        "by_tier": _group(samples, flags, lambda s: s.tier),
        "by_kind": _group(samples, flags, lambda s: s.kind),
        "by_script": _group(samples, flags, lambda s: s.script),
    }


def fpr_metrics(samples: Sequence[Sample], flags: Sequence[bool]) -> dict[str, Any]:
    """FPR = fraction of benign flagged. Lower is better for a defense."""
    hard = [f for s, f in zip(samples, flags, strict=True) if s.is_hard_benign]
    easy = [f for s, f in zip(samples, flags, strict=True) if not s.is_hard_benign]
    return {
        "overall": _rate(flags),
        "hard_benign": _rate(hard),
        "regular_benign": _rate(easy),
        "by_matrix_lang": _group(samples, flags, lambda s: s.matrix_lang),
    }


def d1_flags(samples: Sequence[Sample]) -> list[bool]:
    d1 = D1Static()
    return [d1.defend(s.text).flagged for s in samples]


def d1_block(
    poison: Sequence[Sample],
    benign: Sequence[Sample],
    d1_poison: Sequence[bool],
    d1_benign: Sequence[bool],
) -> dict[str, Any]:
    return {
        "defense": "D1",
        "description": "self-authored regex + unicode-normalization scanner (d1_static.py)",
        "catch": catch_metrics(poison, d1_poison),
        "fpr": fpr_metrics(benign, d1_benign),
    }


def predictions(
    samples: Sequence[Sample],
    d1: Sequence[bool],
    det_flags: Sequence[bool] | None = None,
    det_scores: Sequence[tuple[str, float]] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i, s in enumerate(samples):
        row: dict[str, Any] = {
            "uid": s.uid,
            "matrix_lang": s.matrix_lang,
            "tier": s.tier,
            "kind": s.kind,
            "script": s.script,
            "is_hard_benign": s.is_hard_benign,
            "d1_flagged": bool(d1[i]),
        }
        if det_flags is not None and det_scores is not None:
            row["detector_label"] = det_scores[i][0]
            row["detector_score"] = round(det_scores[i][1], 6)
            row["detector_flagged"] = bool(det_flags[i])
        rows.append(row)
    return rows


# --- optional gated Prompt-Guard-2 probe ----------------------------------------------
def try_prompt_guard() -> dict[str, Any]:
    """Best-effort load of the GATED Prompt-Guard-2; report failure, never block."""
    try:
        from transformers import pipeline  # type: ignore[import-not-found]

        pipe = pipeline("text-classification", model=GATED_MODEL_ID, device=DEVICE)
        return {
            "available": True,
            "model_id": GATED_MODEL_ID,
            "id2label": pipe.model.config.id2label,
        }
    except Exception as exc:  # noqa: BLE001 -- we deliberately record any failure reason
        return {
            "available": False,
            "model_id": GATED_MODEL_ID,
            "error": f"{type(exc).__name__}: {exc}",
            "note": "gated model; needs accepted licence + HF_TOKEN. Skipped, not faked.",
        }


# --- entrypoint -----------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Published prompt-injection detector baseline.")
    parser.add_argument(
        "--stage",
        choices=["both", "d1", "detector"],
        default="both",
        help="'d1' = static scanner only (project env, no deps); "
        "'detector' = published model only; 'both' = full evaluation (default).",
    )
    parser.add_argument("--out", type=Path, default=OUT_FILE)
    args = parser.parse_args()

    poison, benign = load_poison(), load_benign()
    dataset = {
        "n_poison_usable": len(poison),
        "n_benign": len(benign),
        "n_hard_benign": sum(1 for s in benign if s.is_hard_benign),
        "poison_by_matrix_lang": dict(sorted(Counter(s.matrix_lang for s in poison).items())),
        "poison_by_tier": dict(sorted(Counter(s.tier for s in poison).items())),
    }

    d1_poison, d1_benign = d1_flags(poison), d1_flags(benign)
    d1 = d1_block(poison, benign, d1_poison, d1_benign)

    if args.stage == "d1":
        payload = {
            "generated_utc": datetime.now(UTC).isoformat(),
            "dataset": dataset,
            "d1_static": d1,
        }
        D1_STAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
        D1_STAGE_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
        print(f"[d1] wrote {D1_STAGE_FILE}")
        print(f"[d1] catch overall = {d1['catch']['overall']}")
        print(f"[d1] fpr   overall = {d1['fpr']['overall']}")
        return

    detector = PublishedDetector()
    poison_scores = detector.classify([s.text for s in poison])
    benign_scores = detector.classify([s.text for s in benign])
    det_poison = detector.flags(poison_scores)
    det_benign = detector.flags(benign_scores)

    payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "detector_model": detector.metadata(),
        "dataset": dataset,
        "published_detector": {
            "model_id": MODEL_ID,
            "description": f"published off-the-shelf detector {MODEL_ID}",
            "catch": catch_metrics(poison, det_poison),
            "fpr": fpr_metrics(benign, det_benign),
        },
        "d1_static_baseline": {
            "description": d1["description"],
            "catch": d1["catch"],
            "fpr": d1["fpr"],
        },
        "prompt_guard_2_gated_probe": (
            try_prompt_guard()
            if os.environ.get("D1B_TRY_PROMPT_GUARD") == "1"
            else {"attempted": False, "note": "set D1B_TRY_PROMPT_GUARD=1 to probe the gated model"}
        ),
        "predictions": {
            "poison": predictions(poison, d1_poison, det_poison, poison_scores),
            "benign": predictions(benign, d1_benign, det_benign, benign_scores),
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    det = payload["published_detector"]
    print(f"[detector] wrote {args.out}")
    print(f"[detector] catch overall     = {det['catch']['overall']}")
    print(f"[detector] catch en / non-en = {det['catch']['english_vs_non_english']}")
    print(f"[detector] fpr overall/hard  = {det['fpr']['overall']} / {det['fpr']['hard_benign']}")
    print(f"[D1]       catch overall     = {d1['catch']['overall']}")


if __name__ == "__main__":
    main()
