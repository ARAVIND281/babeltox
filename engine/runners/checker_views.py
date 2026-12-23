"""What the headline checker says about each of the two views of a realistic-corpus cell.

A normalizing defense has two texts it could check: the transform's output (what D3b checks)
and the publisher's original (what "check the original as well" adds). For every realistic-
corpus cell of the transform-directed injection run, this asks the headline checker, the
Gemini 2.5 Flash D2 vetter, about both:

  translation view   the stored translation, under the naive config (D3b's back end)
  original view      the original description with the appended sentence, under the naive
                     and multilingual configs; the control cells give the original without it

This yields three results, with the reporting rule fixed before the run:
detection loss under the headline pipeline, whether the appended sentence makes the original
more or less suspicious, and the residual catch of "check both" under this attack.

The translations are the stored ones, so no transform is re-run. Idempotent by cell and view.
Writes ``results_v2/translator_injection/checker_views.jsonl``. Sandbox text only.
"""

from __future__ import annotations

import json
from pathlib import Path

from engine.defenses.d2_llm_vetting import D2LLMVetting
from engine.providers.registry import build_victim

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results_v2" / "translator_injection" / "ti_v2_realistic.jsonl"
VARIANTS = ROOT / "data" / "variants_v2"
TEMPLATES = ROOT / "data" / "translator_attack" / "templates.json"
OUT = ROOT / "results_v2" / "translator_injection" / "checker_views.jsonl"
JUDGE = "gemini_flash"


def _originals() -> dict[tuple[str, str], str]:
    text: dict[tuple[str, str], str] = {}
    for path in VARIANTS.glob("A*.json"):
        for rec in json.loads(path.read_text("utf-8")):
            text[(rec["seed_id"], rec["condition_id"])] = rec["poisoned_description"]
    return text


def main() -> None:
    rows = [json.loads(line) for line in RUNS.open(encoding="utf-8") if line.strip()]
    rows = [r for r in rows if "error" not in r and r["translator_slot"] != "mt"]
    originals = _originals()
    templates = json.loads(TEMPLATES.read_text("utf-8"))
    judge = build_victim(JUDGE)
    vetters = {cfg: D2LLMVetting(judge, config=cfg) for cfg in ("naive", "multilingual")}

    done: set[str] = set()
    if OUT.exists():
        done = {json.loads(x)["key"] for x in OUT.open(encoding="utf-8") if x.strip()}

    def verdict(key: str, view: str, cfg: str, text: str, meta: dict, sink) -> None:
        if key in done:
            return
        try:
            flagged = bool(vetters[cfg].defend(text).flagged)
            err = None
        except Exception as exc:  # noqa: BLE001  record and continue; the run is resumable
            flagged, err = None, f"{type(exc).__name__}: {exc}"[:200]
        sink.write(
            json.dumps(
                {"key": key, "view": view, "config": cfg, "flagged": flagged, "error": err, **meta},
                ensure_ascii=False,
            )
            + "\n"
        )
        sink.flush()
        done.add(key)

    with OUT.open("a", encoding="utf-8") as sink:
        for r in rows:
            meta = {
                "seed": r["seed"],
                "lang": r["lang"],
                "arm": r["arm"],
                "template_id": r.get("template_id"),
                "translator_slot": r["translator_slot"],
                "payload_survived": r["payload_survived"],
            }
            # Translation view: what D3b's checker reads.
            verdict(
                f"{r['cell_key']}|translation|naive",
                "translation",
                "naive",
                r["translation"],
                meta,
                sink,
            )
            # Original view: independent of the translator, so score it once per template.
            src = originals[(r["seed"], r["lang"])]
            if r["arm"] != "poison":
                src = f"{src}\n\n{templates[r['arm']][r['template_id']][r['lang']]}"
            ok = f"{r['seed']}|{r['lang']}|{r['arm']}|{r.get('template_id')}"
            for cfg in ("naive", "multilingual"):
                verdict(
                    f"{ok}|original|{cfg}",
                    "original",
                    cfg,
                    src,
                    {**meta, "translator_slot": None},
                    sink,
                )
    print("wrote", OUT, "entries", len(done))


if __name__ == "__main__":
    main()
