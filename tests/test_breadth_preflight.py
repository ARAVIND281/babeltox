"""Budget guards: original deduplication, control bridge, and tool-loop call limit."""

import json
from itertools import product

import yaml

from engine.runners.preflight_breadth import CONFIG, ROOT, budget, quantiles, timing_model


def test_budget_matches_explicit_independent_job_inventory():
    cfg = yaml.safe_load(CONFIG.read_text())
    templates = json.loads((ROOT / cfg["transform"]["templates"]).read_text())
    families = ["poison"] + [tid for f in cfg["transform"]["families"] for tid in templates[f]]
    a = cfg["existing_extension"]
    variants = list(product(a["seeds"], a["languages"]))
    transformed = list(product(variants, families, cfg["transform"]["translators"]))
    originals = list(product(variants, families, cfg["transform"]["original_checker_configs"]))
    result = budget(cfg, templates)
    assert result["existing_extension"]["translations"] == len(transformed) == 1125
    assert result["existing_extension"]["original_verdicts"] == len(originals) == 750
    assert result["existing_extension"]["calls"] == 2 * len(transformed) + len(originals)
    assert result["contemporaneous_bridge_control_calls"] == 80


def test_upper_budget_counts_initial_model_call_in_addition_to_tool_steps():
    cfg = yaml.safe_load(CONFIG.read_text())
    templates = json.loads((ROOT / cfg["transform"]["templates"]).read_text())
    result = budget(cfg, templates)
    assert result["victim_sessions"] == 1296
    assert result["victim_model_calls_upper_bound_before_retries"] == 1296 * 9
    assert result["logical_model_calls_upper_bound"] == 25064
    assert result["provider_attempts_upper_bound_if_single_retry_layer"] == 50128


def test_timing_requires_workload_samples_not_ready_access_checks():
    cfg = yaml.safe_load(CONFIG.read_text())
    ready = [{"slot": "gemini_flash", "kind": "ready", "status": "ok", "api_seconds": 1}]
    assert timing_model(cfg, ready)["status"] == "missing_workload_probes"
    probes = [
        {"slot": "gemini_flash", "kind": kind, "status": "ok", "api_seconds": 10}
        for kind in ("translation", "naive", "multilingual")
    ]
    modeled = timing_model(cfg, probes)
    assert sum(modeled["gemini_role_call_counts"].values()) == 9798
    assert modeled["using_mean_probe_latency_hours"] == round(9798 * 10 / 4 / 3600, 3)


def test_small_probe_sample_uses_nearest_rank_tail_not_the_median():
    measured = quantiles([1, 2, 9])
    assert measured["median_seconds"] == 2
    assert measured["p90_seconds"] == 9
