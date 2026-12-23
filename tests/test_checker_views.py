"""Guard the research denominators: pairing, reused originals, and unknown verdicts."""

import json

import pytest

from engine.runners.analyze_checker_views import (
    analyze,
    clustered,
    load_latest,
    validate_source,
    verdict,
)


def row(arm, flag, *, view="translation", slot="translator-a", config="naive", error=None):
    template = "-" if arm == "poison" else f"{arm}a"
    key = f"A1|ta|{arm}|{template}"
    if view == "translation":
        key += f"|naive|{slot}|translation|{config}"
    else:
        key += f"|original|{config}"
        slot = None
    return {
        "key": key,
        "seed": "A1",
        "lang": "ta",
        "arm": arm,
        "template_id": template,
        "view": view,
        "config": config,
        "translator_slot": slot,
        "flagged": flag,
        "error": error,
    }


def test_controls_are_translator_matched_and_originals_count_once():
    rows = [
        row("poison", True),
        row("T1", False),
        row("poison", False, slot="translator-b"),
        row("T1", True, slot="translator-b"),
        row("poison", False, view="original"),
        row("T1", True, view="original"),
    ]
    result = analyze(rows, draws=40)
    tr = result["translation"]["T1"]["metrics"]
    assert tr["catch_change"]["rate"] == 0  # one lost and one gained must not cancel silently
    assert tr["conditional_detection_loss"]["numerator"] == 1
    assert tr["conditional_detection_loss"]["denominator"] == 1
    assert tr["gained_detections"]["numerator"] == 1
    assert result["original"]["naive"]["T1"]["complete_pairs"] == 1
    both = result["check_both"]["naive"]["T1"]["metrics"]
    assert both["check_both_catch"]["numerator"] == 2
    assert both["recovered_lost_detections"]["denominator"] == 1
    assert both["recovered_translation_misses"]["denominator"] == 1


def test_timeout_is_unknown_even_when_or_verdict_is_identifiable():
    rows = [
        row("poison", True),
        row("T1", None, error="timeout"),
        row("poison", True, view="original"),
        row("T1", True, view="original"),
    ]
    result = analyze(rows, draws=40)
    tr = result["translation"]["T1"]
    assert tr["complete_pairs"] == 0
    assert tr["metrics"]["conditional_detection_loss"]["rate"] is None
    assert tr["full_grid_attacked_catch_bounds"]["bounds"] == [0, 1]
    both = result["check_both"]["naive"]["T1"]
    assert both["complete_pairs"] == 0  # all primary contrasts retain a common denominator
    assert both["full_grid_attacked_catch_bounds"]["bounds"] == [1, 1]
    assert verdict(row("T1", False, error="timeout")) is None


def test_one_missing_original_excludes_three_mitigation_pairs_only_for_its_config():
    rows = [
        r
        for slot in ("a", "b", "c")
        for r in (row("poison", True, slot=slot), row("T3", False, slot=slot))
    ]
    for cfg in ("naive", "multilingual"):
        rows.append(row("poison", True, view="original", config=cfg))
        rows.append(row("T3", True if cfg == "naive" else None, view="original", config=cfg))
    result = analyze(rows, draws=40)
    assert result["translation"]["T3"]["complete_pairs"] == 3
    assert result["original"]["multilingual"]["T3"]["excluded_pairs"] == 1
    assert result["check_both"]["multilingual"]["T3"]["excluded_pairs"] == 3
    assert result["check_both"]["naive"]["T3"]["complete_pairs"] == 3


def test_cluster_bootstrap_keeps_all_observations_of_variant_together():
    rows = [
        {"seed": "A1", "lang": lang, "value": value}
        for lang, value in (("ta", 0), ("hi", 1))
        for _ in range(50)
    ]
    stat = clustered(rows, {"mean": lambda r: (r["value"], 1)}, draws=200)["mean"]
    assert stat["rate"] == 0.5
    assert stat["ci95"] == [0, 1]  # 100 independent observations would yield a narrow interval
    assert stat["clusters_with_denominator"] == 2


def test_zero_eligible_controls_is_not_zero_loss():
    result = analyze([row("poison", False), row("T1", True)], draws=40)
    stat = result["translation"]["T1"]["metrics"]["conditional_detection_loss"]
    assert stat["rate"] is None and stat["ci95"] is None
    assert stat["bootstrap_nonempty_draws"] == 0


def test_last_verdict_wins_and_source_grid_mismatch_fails(tmp_path):
    path = tmp_path / "verdicts.jsonl"
    rows = [row("poison", None, error="timeout"), row("poison", True)]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    latest, duplicates = load_latest(path, "key")
    assert duplicates == 1 and verdict(latest[0]) is True
    with pytest.raises(ValueError, match="source translation grid"):
        validate_source(latest, [])
