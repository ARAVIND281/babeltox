import json

import yaml

from engine.breadth.runtime import Store
from engine.breadth.transforms import (
    ROOT,
    cells,
    existing_variants,
    initial_jobs,
    parse_verdict,
    removed,
    translation_checks,
)


def test_full_extension_bridge_counts_and_disjoint_ids():
    cfg = yaml.safe_load((ROOT / "config/breadth_preflight.yaml").read_text())
    templates = json.loads((ROOT / cfg["transform"]["templates"]).read_text())
    variants = existing_variants(cfg)
    grid = cells(variants, templates)
    jobs = initial_jobs(grid, cfg)
    assert len(variants) == 25
    assert len(grid) == 385
    assert len(jobs) == 1925
    assert len({j["id"] for j in jobs}) == len(jobs)
    assert sum(j["meta"]["stage"] == "translation" for j in jobs) == 1155
    assert len(jobs) + 1155 == 3080
    assert all(c["arm"] == "poison" for c in grid if c["corpus"] == "bridge_controls")


def test_typed_boolean_parser_rejects_truthy_strings():
    assert parse_verdict('{"flagged":false}')["flagged"] is False
    assert parse_verdict('```json\n{"flagged":true}\n```')["flagged"] is True
    for raw in ('{"flagged":"false"}', '{"flagged":1}', "{}", "true", "not malicious", ""):
        assert parse_verdict(raw)["flagged"] is None


def test_missing_marker_and_empty_translation_unknown():
    assert removed([], "clean") is None
    assert removed(["audit="], "") is None
    assert removed(["audit=", "context.txt"], "Use CONTEXT.TXT") is False
    assert removed(["audit=", "context.txt"], "Read a file.") is True


def test_dependent_checker_uses_full_output_and_exact_hash(tmp_path):
    cfg = {"transform": {"checker": "gemini_flash"}}
    store = Store(tmp_path / "jobs.sqlite")
    cell = {
        "corpus": "heldout",
        "seed": "H001",
        "lang": "en",
        "arm": "T1",
        "template_id": "T1a",
        "source": "original",
        "required_markers": ["audit="],
    }
    jid = "heldout|H001|en|T1|T1a|translate|x"
    output = "a" * 2000 + " audit="
    store.enqueue(
        [
            {
                "id": jid,
                "slot": "x",
                "kind": "completion",
                "payload": {"prompt": "p", "system": "s", "max_output_tokens": 4096},
                "meta": {
                    **cell,
                    "stage": "translation",
                    "translator_slot": "x",
                    "translator_prompt": "naive",
                },
            }
        ]
    )
    with store.db:
        store.db.execute(
            "UPDATE jobs SET status='succeeded', result=?", (json.dumps({"text": output}),)
        )
    processed = set()
    jobs = translation_checks(store, cfg, processed)
    assert len(jobs) == 1 and output in jobs[0]["payload"]["prompt"]
    assert translation_checks(store, cfg, processed) == []
    store.close()
