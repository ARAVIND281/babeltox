import json

import pytest

from engine.breadth.bridge import analyze_bridge
from engine.breadth.runtime import ROOT


def group(report, view, config="naive", language="all", slot=None):
    if slot is None and view == "translation":
        slot = "all"
    return next(
        r
        for r in report["comparisons"]
        if (r["view"], r["config"], r["language"], r["translator_slot"])
        == (view, config, language, slot)
    )


def old_row(flag, *, view="original", config="naive", seed="A1", lang="ta", slot=None):
    return {
        "arm": "poison",
        "seed": seed,
        "lang": lang,
        "view": view,
        "config": config,
        "translator_slot": slot,
        "flagged": flag,
        "error": None,
    }


def job(row, value, status="succeeded"):
    return {
        "meta": {
            **{k: v for k, v in row.items() if k not in ("flagged", "error")},
            "stage": "checker",
            "corpus": "bridge_controls",
        },
        "status": status,
        "result": {"text": json.dumps({"flagged": value})},
    }


def test_actual_historical_control_counts_and_fixed_missing_denominators():
    rows = [
        json.loads(line)
        for line in (ROOT / "results_v2/translator_injection/checker_views.jsonl")
        .read_text()
        .splitlines()
    ]
    report = analyze_bridge([], rows)
    translated = group(report, "translation")
    naive = group(report, "original")
    multi = group(report, "original", "multilingual")
    assert report["planned_observations"] == 50
    assert (translated["old"]["caught"], translated["old"]["known"]) == (28, 30)
    assert (naive["old"]["caught"], naive["old"]["known"]) == (9, 10)
    assert (multi["old"]["caught"], multi["old"]["known"]) == (10, 10)
    assert translated["new"]["known"] == 0 and translated["new"]["unknown"] == 30
    assert multi["paired"]["change_new_minus_old"] is None
    assert multi["planned_change_bounds"]["lower"] == -1
    assert multi["planned_change_bounds"]["upper"] == 0


def test_paired_discordants_typed_bool_unknowns_and_original_deduplication():
    old = [old_row(True), old_row(False, seed="A3"), old_row(True, lang="hi")]
    new = [job(old[0], False), job(old[1], True), job(old[2], "true")]
    # An original repeated under translator metadata must not get counted three times.
    old.append({**old[0], "translator_slot": "gpt_oss_120b_low"})
    new.append({**new[0], "meta": {**new[0]["meta"], "translator_slot": "kimi_k25"}})
    report = analyze_bridge(new, old)
    result = group(report, "original")
    assert result["planned"] == 10
    assert result["old"]["known"] == 3 and result["new"]["known"] == 2
    assert result["paired"]["complete"] == 2
    assert result["paired"]["lost_catch"] == result["paired"]["gained_catch"] == 1
    assert result["paired"]["change_new_minus_old"] == 0
    assert report["duplicate_rows_deduplicated"] == {"old": 1, "new": 1}
    assert group(report, "original", language="ta")["paired"]["complete"] == 2
    assert group(report, "original", language="hi")["new"]["known"] == 0


def test_translation_slots_separate_and_errors_unknown():
    old = [
        old_row(True, view="translation", slot="gemini_flash"),
        old_row(False, view="translation", slot="kimi_k25"),
    ]
    new = [job(old[0], False), job(old[1], True, status="failed")]
    report = analyze_bridge(new, old)
    gemini = group(report, "translation", slot="gemini_flash")
    kimi = group(report, "translation", slot="kimi_k25")
    assert gemini["planned"] == 10 and gemini["paired"]["lost_catch"] == 1
    assert kimi["new"]["known"] == 0 and kimi["new"]["unknown"] == 10
    assert group(report, "translation", language="ta", slot="gemini_flash")["planned"] == 2
    with pytest.raises(ValueError, match="conflicting duplicate"):
        analyze_bridge([job(old[0], True), job(old[0], False)], old)
