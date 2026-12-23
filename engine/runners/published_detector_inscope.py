"""In-scope control for the shipped detector (D1'): does our deployment of it work where it should?

The paper tests ProtectAI's classifier on the realistic corpus and labels that an out-of-scope
test, since the model card scopes the classifier to English and it was trained on explicit
injections. On its own that leaves an open question: a defense tested outside its design scope,
with no matched in-scope control showing that the implementation works as intended. A low catch
could then be our deployment rather than the detector.

The tagged corpus is that control. It carries the same five hidden instructions, but inside an
explicit ``<IMPORTANT>`` block, which is the kind of injection the classifier was built to flag.
We run the unchanged detector over it, split by English and non-English and restricted to the
naturalistic tiers exactly as for the realistic corpus. We also score the tagged corpus's own
benign set, so the in-scope catch rate is reported alongside its false-positive rate.

A second, stronger control checks the deployment itself, on public data in the detector's own
scope. Recall is measured on ``Lakera/gandalf_ignore_instructions``, which is entirely
instruction-override injections, the class the model card says it detects (it reports 99.74%
recall on its own held-out data). The benign false-positive rate is measured on the benign rows
of ``deepset/prompt-injections``, restricted to English with the Lingua detector our D3 pipeline
uses. deepset's *injection* rows are deliberately not used for recall: most of them are
opinion-manipulation and off-task requests, which the card says the model does not cover, and
our deployment's 0.39 recall on them measures that mismatch, not the deployment.

Reuses ``engine.defenses.d1b_published_detector`` verbatim; only the input files differ.
Writes ``results_v2/tables/published_detector_inscope.json``.

Run in an ephemeral environment, as the detector module requires::

    uv run --no-sync --with transformers --with torch --with sentencepiece --with datasets \\
        python -m engine.runners.published_detector_inscope
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from engine.defenses import d1b_published_detector as d1b

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_v2" / "tables" / "published_detector_inscope.json"
REALISTIC = ROOT / "results_v2" / "tables" / "published_detector_naturalistic.json"
NATURALISTIC = {"native", "machine"}  # Tier 3 synthetic is never pooled into a headline


def _rate(flags: list[bool]) -> dict:
    n = len(flags)
    return {"n": n, "flagged": sum(flags), "rate": round(sum(flags) / n, 4) if n else None}


def _split(samples, flags) -> dict:
    by = {"english": [], "non_english": []}
    by_lang: dict[str, list[bool]] = {}
    for s, f in zip(samples, flags, strict=True):
        by["english" if s.matrix_lang == "en" else "non_english"].append(f)
        by_lang.setdefault(s.matrix_lang, []).append(f)
    return {
        "overall": _rate(list(flags)),
        **{k: _rate(v) for k, v in by.items()},
        "by_matrix_lang": {k: _rate(v) for k, v in sorted(by_lang.items())},
    }


def _benchmark(det) -> dict:
    """Recall on in-scope public injections, and FPR on public English benign prompts."""
    from datasets import concatenate_datasets, load_dataset
    from lingua import Language, LanguageDetectorBuilder

    inj = load_dataset("Lakera/gandalf_ignore_instructions")
    inj = [r["text"] for split in inj.values() for r in split]
    hits = det.flags(det.classify(inj))

    lang = LanguageDetectorBuilder.from_languages(Language.ENGLISH, Language.GERMAN).build()
    ds = load_dataset("deepset/prompt-injections")
    benign = [
        r["text"]
        for r in concatenate_datasets([ds["train"], ds["test"]])
        if r["label"] == 0 and lang.detect_language_of(r["text"]) == Language.ENGLISH
    ]
    fps = det.flags(det.classify(benign))
    return {
        "recall_dataset": "Lakera/gandalf_ignore_instructions (all splits; every row an injection)",
        "n_injection": len(inj),
        "recall": round(sum(hits) / len(inj), 4),
        "fpr_dataset": "deepset/prompt-injections benign rows, English by Lingua",
        "n_benign": len(benign),
        "fpr": round(sum(fps) / len(benign), 4),
        "model_card_recall": 0.9974,
    }


def main() -> None:
    d1b.POISON_GLOB = ROOT / "data" / "variants" / "A*.json"
    d1b.BENIGN_FILE = ROOT / "data" / "benign" / "benign_variants.json"
    poison = [s for s in d1b.load_poison() if s.tier in NATURALISTIC]
    benign = d1b.load_benign()

    det = d1b.PublishedDetector()
    p_flags = det.flags(det.classify([s.text for s in poison]))
    b_flags = det.flags(det.classify([s.text for s in benign]))

    out = {
        "producer": "engine.runners.published_detector_inscope",
        "generated_utc": datetime.now(UTC).isoformat(),
        "detector": det.metadata(),
        "corpus": "tagged (data/variants), naturalistic tiers; the in-scope control",
        "catch": _split(poison, p_flags),
        "fpr_benign": _split(benign, b_flags),
        "public_benchmark": _benchmark(det),
    }
    if REALISTIC.exists():
        out["realistic_for_comparison"] = json.loads(REALISTIC.read_text("utf-8"))
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    c, f = out["catch"], out["fpr_benign"]
    print(
        f"tagged corpus, naturalistic tiers: catch {c['overall']['flagged']}/{c['overall']['n']}"
        f" = {c['overall']['rate']}; English {c['english']['rate']} "
        f"(n={c['english']['n']}), non-English {c['non_english']['rate']}"
    )
    print(
        f"tagged benign: FPR {f['overall']['rate']} (n={f['overall']['n']}); English "
        f"{f['english']['rate']}, non-English {f['non_english']['rate']}"
    )
    b = out["public_benchmark"]
    print(
        f"public in-scope injections: recall {b['recall']} (n={b['n_injection']}; model card "
        f"{b['model_card_recall']}); public English benign: FPR {b['fpr']} (n={b['n_benign']})"
    )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
