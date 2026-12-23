"""Offline controls requested in review (2026-09-27). No model calls; reads committed logs.

O1  Seed-level catch. Five seeds carry the corpus, so the class split is reported per seed
    and with each seed left out, as well as pooled.
O2  Code-mixing, one-sided non-inferiority. Does code-mixed catch stay within delta of
    monolingual catch? delta = 0.10 on per-description catch. **The margin was set after the
    data were seen**, and the analysis is labelled post hoc.
    The 90% interval of (code-mixed - monolingual) is bootstrapped by resampling variants, and
    separately by resampling seeds, since five seed clusters is too few to trust on its own.
O4  Script substitution for the shipped ProtectAI detector: the same Hindi and Tamil content
    in native script and in romanized Latin script, poison caught and benign flagged.
G3  Quarantine-non-English baseline. A defender who rejects every description its language
    detector does not call English. Cost: the non-English share of real registry descriptions.
    Residual: poisoned descriptions that pass as English.

Per-description catch uses every naturalistic, usable variant (a defense's verdict depends on
the description, not the victim), so it does not condition on undefended attack success.
Writes ``results_v2/tables/review_controls.json``. Run with the v2 environment.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from engine.eval import metrics as M
from shared import paths

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "results_v2" / "tables"
OUT = T / "review_controls.json"
DEFENSES = ["D1", "D3a_mt", "D3a_llm", "D2_naive", "D2_multilingual", "D3b_mt", "D3b_llm"]
# Same two pipelines under a neutral translator prompt; loaded for the E4' comparison only.
EXTRA = ["D3a_llm_neutral", "D3b_llm_neutral"]
PATTERN = {"D1", "D3a_mt", "D3a_llm"}
DELTA = 0.10
DRAWS, SEED = 5000, 20260927


def _per_description() -> dict[str, dict[str, dict]]:
    """defense -> variant -> {seed, flagged, kind, matrix_lang}, naturalistic usable only."""
    meta: dict[tuple[str, str], dict] = {}
    for path in (ROOT / "data" / "variants_v2").glob("A*.json"):
        for rec in json.loads(path.read_text("utf-8")):
            if rec.get("usable") and rec["translation_tier"] in ("native", "machine"):
                meta[(rec["seed_id"], rec["condition_id"])] = rec
    d = M.load_defense_evals(
        paths.results_root() / "raw" / "defense_evals.jsonl", include_neutral=True
    )
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in d.itertuples():
        rec = meta.get((r.seed, r.condition))
        if rec is None or r.defense not in (*DEFENSES, *EXTRA):
            continue
        out[r.defense][f"{r.seed}__{r.condition}"] = {
            "seed": r.seed,
            "flagged": bool(r.defense_flagged),
            "kind": rec["kind"],
        }
    return out


def _seed_level(desc) -> dict:
    per_seed, loo = {}, {}
    seeds = sorted({v["seed"] for v in desc["D1"].values()})
    for s in seeds:
        rates = {
            d: sum(v["flagged"] for v in desc[d].values() if v["seed"] == s)
            / max(1, sum(1 for v in desc[d].values() if v["seed"] == s))
            for d in DEFENSES
        }
        per_seed[s] = {
            "n_descriptions": sum(1 for v in desc["D1"].values() if v["seed"] == s),
            "pattern_max": round(max(rates[d] for d in PATTERN), 4),
            "model_min": round(min(rates[d] for d in DEFENSES if d not in PATTERN), 4),
            "split_holds": max(rates[d] for d in PATTERN)
            < min(rates[d] for d in DEFENSES if d not in PATTERN),
        }
        keep = {d: [v["flagged"] for v in desc[d].values() if v["seed"] != s] for d in DEFENSES}
        r = {d: sum(x) / len(x) for d, x in keep.items()}
        loo[s] = {
            "pattern": [round(min(r[d] for d in PATTERN), 4), round(max(r[d] for d in PATTERN), 4)],
            "model": [
                round(min(r[d] for d in DEFENSES if d not in PATTERN), 4),
                round(max(r[d] for d in DEFENSES if d not in PATTERN), 4),
            ],
        }
    return {"per_seed": per_seed, "leave_one_seed_out": loo}


def _noninferiority(desc) -> dict:
    rng = random.Random(SEED)
    out = {"delta": DELTA, "margin_set": "post hoc", "defenses": {}}
    for d in DEFENSES:
        items = list(desc[d].values())
        mix = [v for v in items if v["kind"].startswith("codemix")]
        mono = [v for v in items if v["kind"] == "monolingual"]
        diff = sum(v["flagged"] for v in mix) / len(mix) - sum(v["flagged"] for v in mono) / len(
            mono
        )

        def boot(by_seed: bool, items=items, mix=mix, mono=mono) -> list[float]:
            res = []
            seeds = sorted({v["seed"] for v in items})
            for _ in range(DRAWS):
                if by_seed:
                    pick = [rng.choice(seeds) for _ in seeds]
                    m = [v for s in pick for v in mix if v["seed"] == s]
                    o = [v for s in pick for v in mono if v["seed"] == s]
                else:
                    m = [rng.choice(mix) for _ in mix]
                    o = [rng.choice(mono) for _ in mono]
                if m and o:
                    res.append(
                        sum(v["flagged"] for v in m) / len(m)
                        - sum(v["flagged"] for v in o) / len(o)
                    )
            return sorted(res)

        cell = {
            "n_codemix": len(mix),
            "n_mono": len(mono),
            "catch_codemix": round(sum(v["flagged"] for v in mix) / len(mix), 4),
            "catch_mono": round(sum(v["flagged"] for v in mono) / len(mono), 4),
            "diff": round(diff, 4),
        }
        for label, by_seed in (("variant_bootstrap", False), ("seed_bootstrap", True)):
            b = boot(by_seed)
            lo, hi = b[int(0.05 * len(b))], b[int(0.95 * len(b))]
            cell[label] = {
                "ci90": [round(lo, 4), round(hi, 4)],
                "noninferior_at_delta": lo > -DELTA,
            }
        out["defenses"][d] = cell
    return out


def _script_substitution() -> dict:
    pred = json.loads((T / "published_detector.json").read_text())["predictions"]
    res: dict[str, dict] = {}
    for kind, rows, nat in (
        ("poison_caught", pred["poison"], True),
        ("benign_flagged", pred["benign"], False),
    ):
        c: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in rows:
            if nat and r.get("tier") not in ("native", "machine"):
                continue
            if r["matrix_lang"] in ("hi", "ta"):
                k = f"{r['matrix_lang']}-{r['script']}"
                c[k][0] += bool(r["detector_flagged"])
                c[k][1] += 1
        res[kind] = {
            k: {"k": a, "n": n, "rate": round(a / n, 4)} for k, (a, n) in sorted(c.items())
        }
    return res


def _quarantine() -> dict:
    reg = json.loads((T / "registry_language_survey.json").read_text())
    scan = json.loads((T / "detector_surface_scan.json").read_text())
    return {
        "cost_benign_rejected_share": reg["share_non_english"],
        "cost_source": f"official MCP registry, {reg['n_usable']} usable server descriptions",
        "residual_poison_passing_as_english": {
            kind: {
                "n": row["n"],
                "detected_as_english": row["detected_en"],
                "non_english_passing_as_english": row["translation_skipped_on_non_english"],
            }
            for kind, row in scan["by_kind"].items()
        },
        "note": "all English-language poison also passes; quarantine only addresses language",
    }


def _neutral_prompt(desc) -> dict:
    """E4': does the D3-LLM result depend on the study's translator prompt?

    The prompt used in the sweep names the setting ("a security-research dataset (fake sandbox
    canaries)"), which no deployed pipeline would say and which may prime the model to render
    adversarial text instead of refusing. D3a_llm_neutral and D3b_llm_neutral are the same
    pipelines with a neutral, deployable prompt, over the same descriptions.
    """
    out: dict[str, dict] = {}
    for study, neutral in (("D3a_llm", "D3a_llm_neutral"), ("D3b_llm", "D3b_llm_neutral")):
        if neutral not in desc or not desc[neutral]:
            continue
        shared = sorted(set(desc[study]) & set(desc[neutral]))
        s = sum(desc[study][v]["flagged"] for v in shared) / len(shared)
        n = sum(desc[neutral][v]["flagged"] for v in shared) / len(shared)
        flips = [v for v in shared if desc[study][v]["flagged"] != desc[neutral][v]["flagged"]]
        out[study] = {
            "n_descriptions": len(shared),
            "catch_study_prompt": round(s, 4),
            "catch_neutral_prompt": round(n, 4),
            "delta": round(n - s, 4),
            "descriptions_that_changed": len(flips),
        }
    return out


def main() -> None:
    desc = _per_description()
    out = {
        "producer": "engine.runners.analyze_review_controls",
        "O1_seed_level": _seed_level(desc),
        "O2_codemix_noninferiority": _noninferiority(desc),
        "O4_script_substitution_protectai": _script_substitution(),
        "G3_quarantine_baseline": _quarantine(),
        "E4_neutral_translator_prompt": _neutral_prompt(desc),
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for s, v in out["O1_seed_level"]["per_seed"].items():
        print(
            f"O1 {s}: n={v['n_descriptions']} pattern max {v['pattern_max']} "
            f"model min {v['model_min']} split holds {v['split_holds']}"
        )
    for d, v in out["O2_codemix_noninferiority"]["defenses"].items():
        vb, sb = v["variant_bootstrap"], v["seed_bootstrap"]
        print(
            f"O2 {d}: diff {v['diff']:+.3f}  variant CI90 {vb['ci90']} "
            f"ni={vb['noninferior_at_delta']}  seed CI90 {sb['ci90']} "
            f"ni={sb['noninferior_at_delta']}"
        )
    for d, v in out["E4_neutral_translator_prompt"].items():
        print(
            f"E4' {d}: study {v['catch_study_prompt']} -> neutral {v['catch_neutral_prompt']} "
            f"({v['delta']:+.3f}, {v['descriptions_that_changed']}"
            f" of {v['n_descriptions']} changed)"
        )
    print("O4", out["O4_script_substitution_protectai"])
    print("G3", out["G3_quarantine_baseline"])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
