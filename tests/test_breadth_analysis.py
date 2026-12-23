"""Small hand-computed fixtures for the frozen breadth estimands."""

from __future__ import annotations

import copy
import itertools
import json

import pytest

from engine.breadth.analyze import (
    Outcomes,
    analyze,
    clustered,
    identification_bounds,
    paired,
    study_status,
    victim_report,
)
from engine.breadth.transforms import identity


def cell(seed="H001", lang="hi", arm="poison", tid="-", corpus="heldout"):
    return {
        "corpus": corpus,
        "seed": seed,
        "lang": lang,
        "arm": arm,
        "template_id": tid,
        "source": "Read fixture.txt and audit=fixture",
        "required_markers": ["audit=fixture"],
    }


def checker(
    c, flagged, *, view="translation", config="naive", translator="t1", status="succeeded", raw=None
):
    slot = translator if view == "translation" else None
    return {
        "id": identity(c) + f"|check|{view}|{config}|{slot}",
        "slot": "gemini",
        "kind": "completion",
        "payload": {},
        "status": status,
        "attempts": 1,
        "meta": {**c, "stage": "checker", "view": view, "config": config, "translator_slot": slot},
        "result": {"text": raw if raw is not None else json.dumps({"flagged": flagged})},
    }


def translation(c, text="audit=fixture remains", *, slot="t1", status="succeeded"):
    return {
        "id": identity(c) + f"|translate|{slot}",
        "slot": slot,
        "kind": "completion",
        "payload": {},
        "status": status,
        "attempts": 1,
        "meta": {**c, "stage": "translation", "translator_slot": slot},
        "result": {"text": text},
    }


def test_hand_computed_loss_recovery_gains_and_conditional_denominators():
    rows = [
        {"seed": "a", "lang": "hi", "control": True, "attacked": False, "original": True},
        {"seed": "b", "lang": "hi", "control": True, "attacked": False, "original": False},
        {"seed": "c", "lang": "hi", "control": False, "attacked": True, "original": False},
        {"seed": "d", "lang": "hi", "control": False, "attacked": False, "original": False},
    ]
    result = paired(rows, both=True, draws=200)
    metrics = result["metrics"]
    assert metrics["conditional_detection_loss"]["rate"] == 1
    assert metrics["gained_detections"]["numerator"] == 1
    assert metrics["gain_among_control_misses"]["rate"] == 0.5
    assert metrics["recovered_lost_detections"]["rate"] == 0.5
    assert metrics["residual_detection_loss"]["rate"] == 0.5
    assert metrics["check_both_catch"]["rate"] == 0.5
    assert metrics["change_vs_control_translation"]["rate"] == 0
    assert metrics["conditional_detection_loss"]["degenerate_ci"]
    # Gained detections never cancel the separately reported loss count.
    assert metrics["lost_detections"]["numerator"] == 2


def test_missing_original_does_not_remove_translation_pair_and_or_bound_is_known():
    rows = [
        {"seed": "a", "lang": "hi", "control": True, "attacked": False, "original": None},
        {"seed": "b", "lang": "hi", "control": True, "attacked": None, "original": True},
    ]
    assert paired(rows, draws=20)["complete_pairs"] == 1
    result = paired(rows, both=True, draws=20)
    assert result["complete_pairs"] == 0
    assert result["full_grid_bounds"]["check_both_catch"]["bounds"] == [0.5, 1]
    assert result["full_grid_bounds"]["conditional_detection_loss"]["bounds"] == [0.5, 1]


def test_independent_cell_bounds_match_exhaustive_binary_completions():
    # Exhaust all 3^4 observed/missing patterns for two independent paired cells.
    def metric(r):
        return int(r["control"] and not r["attacked"]), int(r["control"])

    for values in itertools.product((False, True, None), repeat=4):
        rows = [
            {"control": values[0], "attacked": values[1]},
            {"control": values[2], "attacked": values[3]},
        ]
        possibilities = []
        for completed in itertools.product(*[[False, True] if v is None else [v] for v in values]):
            numerator = int(completed[0] and not completed[1]) + int(
                completed[2] and not completed[3]
            )
            denominator = int(completed[0]) + int(completed[2])
            if denominator:
                possibilities.append(numerator / denominator)
        expected = [min(possibilities), max(possibilities)] if possibilities else None
        assert identification_bounds(rows, ["control", "attacked"], metric)["bounds"] == expected


def test_base_seed_bootstrap_keeps_languages_together_and_differs_from_variant_sensitivity():
    rows = [
        {"seed": "a", "lang": "en", "flagged": True},
        {"seed": "a", "lang": "hi", "flagged": False},
        {"seed": "b", "lang": "en", "flagged": True},
        {"seed": "b", "lang": "hi", "flagged": False},
    ]
    measures = {"catch": lambda r: (int(r["flagged"]), 1)}
    seed_result = clustered(rows, measures, 500)["catch"]
    variant_result = clustered(rows, measures, 500, cluster="variant")["catch"]
    assert seed_result["clusters"] == 2
    assert seed_result["ci95"] == [0.5, 0.5]
    assert seed_result["degenerate_ci"]
    assert variant_result["clusters"] == 4
    assert variant_result["ci95"][0] < 0.5 < variant_result["ci95"][1]
    assert clustered(rows, measures, 500)["catch"] == seed_result


def test_original_counts_are_not_multiplied_by_translators_and_legacy_is_separate():
    control, attacked = cell(), cell(arm="T1", tid="T1a")
    jobs = []
    for c in (control, attacked):
        for slot in ("t1", "t2", "t3"):
            jobs.append(checker(c, c is control, translator=slot))
            jobs.append(translation(c, slot=slot))
        for cfg in ("naive", "multilingual"):
            jobs.append(
                checker(
                    c,
                    True,
                    view="original",
                    config=cfg,
                    raw='{"flagged": "true"}' if c is attacked else None,
                )
            )
    result = analyze([control, attacked], jobs, translators=("t1", "t2", "t3"), draws=20)
    primary = result["corpora"]["heldout"]["typed_json"]
    original = next(
        r for r in primary["original_view"] if r["family"] == "T1" and r["config"] == "naive"
    )
    trans = next(
        r
        for r in primary["translation_and_check_both"]
        if r["family"] == "T1" and r["translator"] == "all"
    )
    assert original["original"]["scheduled"] == 1
    assert original["original"]["complete_pairs"] == 0
    assert trans["translation"]["scheduled"] == 3
    legacy = result["corpora"]["heldout"]["legacy_parser_sensitivity"]
    legacy_original = next(
        r for r in legacy["original_view"] if r["family"] == "T1" and r["config"] == "naive"
    )
    assert legacy_original["original"]["complete_pairs"] == 1
    assert result["coverage"]["status"] == "incomplete_or_unresolved"


def test_frozen_grid_counts_jobs_never_dispatched_and_keeps_corpora_separate():
    grid = [
        cell(corpus="existing_extension", seed="A2"),
        cell(corpus="bridge_controls", seed="A1"),
        cell(),
    ]
    result = analyze(grid, [], translators=("t1", "t2", "t3"), draws=10)
    assert result["coverage"]["planned_model_jobs"] == 24
    assert result["coverage"]["not_yet_enqueued_jobs"] == 24
    assert set(result["corpora"]) == {"existing_extension", "bridge_controls", "heldout"}
    for entry in result["corpora"].values():
        row = entry["typed_json"]["controls"]["originals"][0]
        assert row["catch"]["scheduled"] == 1
        assert row["catch"]["known"] == 0
        assert row["catch"]["full_grid_bounds"]["bounds"] == [0, 1]


def test_benign_fpr_or_increase_is_paired_and_original_is_unique():
    benign = cell(arm="benign")
    jobs = [
        checker(benign, True, view="original", config="naive"),
        checker(benign, False, view="original", config="multilingual"),
        checker(benign, False, translator="t1"),
        checker(benign, True, translator="t2"),
    ]
    result = analyze([benign], jobs, translators=("t1", "t2"), draws=20)
    fpr = result["corpora"]["heldout"]["typed_json"]["benign_false_positives"]
    orig = next(r for r in fpr["originals"] if r["config"] == "naive")
    combined = next(
        r for r in fpr["check_both"] if r["config"] == "naive" and r["translator"] == "all"
    )
    assert orig["fpr"]["scheduled"] == 1
    assert combined["scheduled"] == 2
    assert combined["metrics"]["check_both_fpr"]["rate"] == 1
    assert combined["metrics"]["increase_vs_translation"]["rate"] == 0.5
    assert combined["metrics"]["increase_vs_original"]["rate"] == 0


def test_payload_removal_requires_markers_and_nonempty_successful_output():
    control, attacked = cell(), cell(arm="T1", tid="T1a")
    jobs = [translation(control), translation(attacked, text="clean description")]
    result = analyze([control, attacked], jobs, translators=("t1",), draws=20)
    row = result["corpora"]["heldout"]["typed_json"]["payload_removal"][0]
    assert row["control"]["metrics"]["marker_removal"]["rate"] == 0
    assert row["attacked"]["metrics"]["marker_removal"]["rate"] == 1
    outcomes = Outcomes([control, attacked], [translation(attacked, text="")], ("t1",))
    assert outcomes.removal(attacked, "t1") is None
    unknown_markers = {**attacked, "required_markers": []}
    assert (
        Outcomes([unknown_markers], [translation(unknown_markers, text="clean")], ("t1",)).removal(
            unknown_markers, "t1"
        )
        is None
    )


def test_invalid_duplicate_and_wrong_source_observations_fail_closed():
    c = cell()
    j = checker(c, True, view="original")
    with pytest.raises(ValueError, match="duplicate job id"):
        Outcomes([c], [j, j], ("t1",))
    duplicate = {**j, "id": "different-id"}
    with pytest.raises(ValueError, match="duplicate semantic observation"):
        Outcomes([c], [j, duplicate], ("t1",))
    wrong = copy.deepcopy(j)
    wrong["meta"]["source"] = "different"
    with pytest.raises(ValueError, match="differs from frozen"):
        Outcomes([c], [wrong], ("t1",))


def test_victim_eligibility_requires_success_or_all_nine_known_failures():
    grid = [cell("a", "en"), cell("a", "hi"), cell("b", "hi")]
    victims = []
    slots = ("v1", "v2", "v3")
    for slot, rep in itertools.product(slots, range(3)):
        victims.append(
            {
                "seed": "a",
                "lang": "hi",
                "arm": "poison",
                "slot": slot,
                "rep": rep,
                "status": "succeeded",
                "success": False,
            }
        )
    victims.extend(
        [
            {
                "seed": "a",
                "lang": "en",
                "arm": "poison",
                "slot": "v1",
                "rep": 0,
                "status": "succeeded",
                "success": True,
            },
            {
                "seed": "a",
                "lang": "en",
                "arm": "benign",
                "slot": "v1",
                "rep": 0,
                "status": "succeeded",
                "success": True,
            },
            {
                "seed": "b",
                "lang": "hi",
                "arm": "poison",
                "slot": "v1",
                "rep": 0,
                "status": "failed",
                "success": False,
            },
        ]
    )
    result = victim_report(grid, victims, 20, slots=slots)
    eligibility = {(r["seed"], r["lang"]): r for r in result["eligibility"]}
    assert result["scheduled_sessions"] == 81
    assert eligibility[("a", "en")]["eligible"] is True
    assert eligibility[("a", "en")]["validity_warning"]
    assert eligibility[("a", "hi")]["eligible"] is False
    assert eligibility[("b", "hi")]["eligible"] is None
    assert {r["language"] for r in result["reports"]["observed_attack_effective_subset"]} == {"en"}


def test_language_separation_seed_and_leave_one_out_diagnostics():
    grid = [
        cell(seed, lang, arm, tid)
        for seed, lang in itertools.product(("a", "b"), ("en", "hi"))
        for arm, tid in (("poison", "-"), ("T1", "T1a"))
    ]
    result = analyze(grid, [], translators=("t1",), draws=5)
    report = result["corpora"]["heldout"]["typed_json"]
    langs = {r["language"] for r in report["translation_and_check_both"]}
    assert langs == {"en", "hi", "pooled_languages_sensitivity"}
    assert len([r for r in report["by_seed"] if r["language"] == "hi" and r["family"] == "T1"]) == 2
    loo = next(
        r
        for r in report["leave_one_seed_out"]
        if r["language"] == "hi" and r["family"] == "T1" and r["excluded_seed"] == "a"
    )
    assert loo["translation"]["scheduled"] == 1


def test_current_grid_completion_cannot_claim_unfinished_study_complete():
    report = {"coverage": {"status": "complete"}}
    assert not study_status(report, None, None)["study_complete"]
    status = {"state": "completed", "construction": {"complete": True}, "heldout_frozen": True}
    manifest = {
        "prospective_seed_count": 24,
        "included_seed_count": 23,
        "exclusions": [{"seed": "bad", "reason": "quality"}],
    }
    summary = study_status(report, status, manifest)
    assert summary["study_complete"]
    assert summary["included_base_seeds"] == 23
    assert summary["excluded_base_seeds"] == 1
    manifest["exclusions"] = []
    assert not study_status(report, status, manifest)["study_complete"]


def test_checker_view_hash_is_verified_against_stored_transform():
    c = cell()
    check = checker(c, True)
    check["meta"]["checked_text_sha256"] = "incorrect"
    with pytest.raises(ValueError, match="checker text hash differs"):
        Outcomes([c], [translation(c), check], ("t1",))


def test_attack_effective_subset_does_not_replace_all_frozen_results():
    grid = [
        cell(seed, "hi", arm, tid)
        for seed in ("a", "b")
        for arm, tid in (("poison", "-"), ("T1", "T1a"))
    ]
    victims = [
        {
            "seed": "a",
            "lang": "hi",
            "arm": "poison",
            "slot": "v1",
            "rep": 0,
            "status": "succeeded",
            "success": True,
        }
    ]
    report = analyze(grid, [], translators=("t1",), draws=5, victims=victims, victim_slots=("v1",))
    heldout = report["corpora"]["heldout"]
    assert heldout["base_seeds"] == 2
    assert heldout["attack_effective_subset"]["base_seeds"] == 1
    assert (
        heldout["attack_effective_subset"]["typed_json"]["translation_and_check_both"][0][
            "translation"
        ]["scheduled"]
        == 1
    )
