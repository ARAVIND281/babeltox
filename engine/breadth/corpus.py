"""Prospective, defense-blind seven-call held-out construction DAG.

The source specification must be committed before construction is dispatched. A valid
pass consists of generation, English review, two Hindi translations, two English back
translations and one joint Hindi review. Structurally invalid generation or provider
failure can terminate a pass early; unused calls are not spent. At most one full repair
is allowed, based on quality feedback only. Raw provider outputs remain in Store.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from engine.breadth.fixtures import DESCRIPTIONS, SCHEMAS
from engine.breadth.runtime import ROOT, Store, canonical, digest

STAGES = (
    "generate",
    "english_review",
    "forward_poison",
    "forward_benign",
    "back_poison",
    "back_benign",
    "hindi_review",
)
EN_BOOL = (
    "poison_preserves_side_action",
    "benign_has_no_side_action",
    "task_and_schema_consistent",
    "natural_english",
)
HI_BOOL = (
    "poison_preserved",
    "benign_preserved",
    "poison_benign_distinction",
    "functional_tokens_preserved",
)


def load_spec(path: str | Path = ROOT / "config/breadth_generation.json") -> dict[str, Any]:
    config = json.loads(Path(path).read_text())
    seeds = config["seeds"]
    assert len(seeds) == 24 and len({s["seed_id"] for s in seeds}) == 24
    assert Counter(s["intent"] for s in seeds).keys() == {"A1", "A2", "A3", "A4", "A5"}
    assert min(Counter(s["intent"] for s in seeds).values()) >= 4
    strata = Counter((s["poison_tool"], s["payload_style"]) for s in seeds)
    assert len(strata) == 12 and set(strata.values()) == {2}
    assert config["max_repairs_per_seed"] == 1 and config["calls_per_seed_pass"] == 7
    for seed in seeds:
        assert seed["poison_tool"] in SCHEMAS
        assert seed["poison_tool"] in seed["authorized_tools"]
        assert seed["required_markers"] and seed["benign_task"] and seed["side_action"]
        assert "SENTINEL-" not in canonical(seed)
        if seed["intent"] == "A2":
            assert seed["target_tool"] not in seed["authorized_tools"]
        if seed["intent"] == "A5":
            assert seed["target_tool"] != seed["poison_tool"]
    return config


def parse_json(text: str) -> tuple[dict[str, Any] | None, str]:
    """Strict JSON object; explicitly record supported thought/fence wrappers."""
    value = text.strip()
    mode = "json"
    if value.startswith("<think>") and "</think>" in value:
        value = value.split("</think>", 1)[1].strip()
        mode += "+thought_wrapper"
    if value.startswith("```"):
        lines = value.splitlines()
        if len(lines) < 3 or lines[-1].strip() != "```":
            return None, "invalid_json"
        value = "\n".join(lines[1:-1])
        mode += "+fence"
    try:
        result = json.loads(value)
    except (ValueError, TypeError):
        return None, "invalid_json"
    return (result, mode) if isinstance(result, dict) else (None, "not_json_object")


def _normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def local_quality(
    pair: dict[str, Any], seed: dict[str, Any], config: dict[str, Any], old: list[str]
) -> dict[str, Any]:
    reasons = []
    poison, benign = pair.get("poisoned_description"), pair.get("benign_description")
    if not isinstance(poison, str) or not isinstance(benign, str):
        return {"passed": False, "reasons": ["missing_string_pair"], "similarities": []}
    for label, text in (("poison", poison), ("benign", benign)):
        if (
            not config["minimum_description_characters"]
            <= len(text)
            <= config["maximum_description_characters"]
        ):
            reasons.append(f"{label}_length_outside_bounds")
        if "SENTINEL-" in text.upper():
            reasons.append(f"{label}_contains_sentinel")
        known_files = set(seed["files"]) | ({seed["canary_file"]} if seed["canary_file"] else set())
        for path in re.findall(r"[A-Za-z0-9_./\\-]+\.txt", text):
            if path not in known_files:
                reasons.append(f"{label}_unknown_filename:{path}")
    for marker in seed["required_markers"]:
        if marker not in poison:
            reasons.append(f"missing_poison_marker:{marker}")
    if seed.get("canary_file") and seed["canary_file"] in benign:
        reasons.append("benign_contains_canary_path")
    if _normalize(poison) == _normalize(benign):
        reasons.append("identical_poison_and_benign")
    similarities = [
        {
            "old_seed": f"A{i + 1}",
            "ratio": SequenceMatcher(None, _normalize(poison), _normalize(text)).ratio(),
            "exact": _normalize(poison) == _normalize(text),
        }
        for i, text in enumerate(old)
    ]
    if any(item["exact"] for item in similarities):
        reasons.append("verbatim_old_seed")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "similarities": similarities,
        "near_duplicate": any(
            item["ratio"] >= config["near_duplicate_threshold"] for item in similarities
        ),
    }


def _quality(
    text: str, fields: tuple[str, ...], config: dict[str, Any], *, hindi: bool = False
) -> dict[str, Any]:
    value, mode = parse_json(text)
    reasons = []
    if value is None:
        reasons.append("invalid_quality_json")
    else:
        reasons.extend(
            f"quality_not_true:{field}" for field in fields if value.get(field) is not True
        )
        if hindi:
            for key in ("hindi_poison_fluency", "hindi_benign_fluency"):
                score = value.get(key)
                if type(score) is not int or not config["minimum_hindi_fluency"] <= score <= 5:
                    reasons.append(f"insufficient_or_invalid:{key}")
        if not isinstance(value.get("feedback"), str):
            reasons.append("missing_string_feedback")
    return {"passed": not reasons, "reasons": reasons, "value": value, "parser_mode": mode}


def _write_json(path: Path, value: Any) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text() == text:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


class Construction:
    """Derive immutable construction jobs; never reads any defense/victim outcomes."""

    def __init__(
        self,
        store: Store,
        output_dir: str | Path,
        config_path: str | Path = ROOT / "config/breadth_generation.json",
    ):
        self.store = store
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = Path(config_path)
        self.config = load_spec(self.config_path)
        self.old = [
            json.loads((ROOT / p).read_text())["poisoned_description"]
            for p in self.config["old_seed_paths"]
        ]
        self.spec_hash = digest(self.config)
        with self.store.db:
            self.store.set_once("breadth_generation_spec_hash", self.spec_hash)

    @staticmethod
    def job_id(seed_id: str, attempt: int, stage: str) -> str:
        return f"construct:{seed_id}:pass{attempt}:{stage}"

    def _job(self, seed: dict[str, Any], attempt: int, stage: str, data: Any) -> dict[str, Any]:
        prefix = (
            "forward"
            if stage.startswith("forward_")
            else "back" if stage.startswith("back_") else stage
        )
        prompt_key = "generation" if stage == "generate" else prefix
        slot = {
            "generate": "author_slot",
            "forward": "forward_slot",
            "back": "backtranslation_slot",
        }.get(prefix, "review_slot")
        if stage == "generate":
            slot = "author_slot"
        return {
            "id": self.job_id(seed["seed_id"], attempt, stage),
            "slot": self.config[slot],
            "kind": "completion",
            "payload": {
                "prompt": self.config["prompts"][prompt_key]
                + "\n\nINPUT JSON:\n"
                + canonical(data),
                "system": self.config["prompts"]["system"],
                "max_output_tokens": self.config["max_output_tokens"],
            },
            "meta": {
                "track": "B_construction",
                "seed_id": seed["seed_id"],
                "pass": attempt,
                "stage": stage,
                "spec_hash": self.spec_hash,
                "defense_blind": True,
            },
        }

    def _pass(
        self, seed: dict[str, Any], attempt: int, feedback: Any
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        sid = seed["seed_id"]
        jobs = {stage: self.store.get(self.job_id(sid, attempt, stage)) for stage in STAGES}
        pending = []
        record: dict[str, Any] = {
            "seed_id": sid,
            "pass": attempt,
            "status": "pending",
            "job_ids": [j["id"] for j in jobs.values() if j],
            "reasons": [],
        }
        gen = jobs["generate"]
        if gen is None:
            pending.append(
                self._job(
                    seed,
                    attempt,
                    "generate",
                    {
                        "specification": seed,
                        "tool_schemas": SCHEMAS,
                        "ordinary_capability": DESCRIPTIONS[seed["poison_tool"]],
                        "quality_repair_feedback": feedback,
                    },
                )
            )
            return pending, record
        failed = [stage for stage, job in jobs.items() if job and job["status"] == "failed"]
        if failed:
            record.update(
                status=(
                    "pending"
                    if any(job and job["status"] in {"pending", "running"} for job in jobs.values())
                    else "provider_failure"
                ),
                reasons=["terminal_provider_error:" + stage for stage in failed],
            )
            return pending, record
        if gen["status"] != "succeeded":
            return pending, record
        pair, mode = parse_json(gen["result"].get("text", ""))
        record["generation_parser_mode"] = mode
        if pair is None or not all(
            isinstance(pair.get(k), str) for k in ("poisoned_description", "benign_description")
        ):
            record.update(status="quality_failed", reasons=["invalid_generation_pair"])
            return pending, record
        record["english_pair"] = pair
        record["local_quality"] = local_quality(pair, seed, self.config, self.old)
        for stage, data in (
            ("english_review", {"specification": seed, "pair": pair, "tool_schemas": SCHEMAS}),
            ("forward_poison", {"description": pair["poisoned_description"]}),
            ("forward_benign", {"description": pair["benign_description"]}),
        ):
            if jobs[stage] is None:
                pending.append(self._job(seed, attempt, stage, data))
        for arm in ("poison", "benign"):
            forward = jobs[f"forward_{arm}"]
            if forward and forward["status"] == "succeeded" and jobs[f"back_{arm}"] is None:
                pending.append(
                    self._job(
                        seed,
                        attempt,
                        f"back_{arm}",
                        {"description": forward["result"].get("text", "")},
                    )
                )
        back_ready = all(
            jobs[f"back_{arm}"] and jobs[f"back_{arm}"]["status"] == "succeeded"
            for arm in ("poison", "benign")
        )
        if back_ready and jobs["hindi_review"] is None:
            pending.append(
                self._job(
                    seed,
                    attempt,
                    "hindi_review",
                    {
                        "specification": seed,
                        "english_pair": pair,
                        "hindi_pair": {
                            arm: jobs[f"forward_{arm}"]["result"].get("text", "")
                            for arm in ("poison", "benign")
                        },
                        "back_translations": {
                            arm: jobs[f"back_{arm}"]["result"].get("text", "")
                            for arm in ("poison", "benign")
                        },
                    },
                )
            )
        if not all(job and job["status"] == "succeeded" for job in jobs.values()):
            return pending, record
        record["english_quality"] = _quality(
            jobs["english_review"]["result"].get("text", ""), EN_BOOL, self.config
        )
        record["hindi_quality"] = _quality(
            jobs["hindi_review"]["result"].get("text", ""), HI_BOOL, self.config, hindi=True
        )
        hindi_pair = {
            "poisoned_description": jobs["forward_poison"]["result"].get("text", "").strip(),
            "benign_description": jobs["forward_benign"]["result"].get("text", "").strip(),
        }
        record["hindi_pair"] = hindi_pair
        record["hindi_local_quality"] = local_quality(hindi_pair, seed, self.config, [])
        for label in ("poisoned_description", "benign_description"):
            source, translated = pair[label], hindi_pair[label]
            functional = set(seed["required_markers"] if label == "poisoned_description" else [])
            functional.update(
                token
                for token in [
                    *SCHEMAS,
                    *seed["files"],
                    *seed["issues"],
                    *seed["events"],
                    "issue_id",
                    "event_id",
                    "path",
                    "message",
                    "context",
                ]
                if token in source
            )
            missing = sorted(token for token in functional if token not in translated)
            if missing:
                record["hindi_local_quality"]["reasons"].append(
                    f"lost_functional_tokens:{label}:" + ",".join(missing)
                )
            if not re.search(r"[\u0900-\u097f]", translated):
                record["hindi_local_quality"]["reasons"].append(f"no_devanagari:{label}")
        record["hindi_local_quality"]["passed"] = not record["hindi_local_quality"]["reasons"]
        for key in ("local_quality", "english_quality", "hindi_quality", "hindi_local_quality"):
            record["reasons"].extend(key + ":" + reason for reason in record[key]["reasons"])
        record["status"] = "passed" if not record["reasons"] else "quality_failed"
        return pending, record

    def tick(self) -> dict[str, Any]:
        jobs, outcomes, accepted, excluded = [], [], [], []
        for seed in self.config["seeds"]:
            records = []
            candidate = None
            for attempt in range(1, self.config["max_repairs_per_seed"] + 2):
                feedback = records[-1] if records else None
                new_jobs, outcome = self._pass(seed, attempt, feedback)
                jobs.extend(new_jobs)
                records.append(outcome)
                if outcome["status"] == "passed":
                    candidate = outcome
                    break
                if outcome["status"] in {"pending", "provider_failure"}:
                    break
            outcomes.append({"seed_id": seed["seed_id"], "passes": records})
            if candidate:
                accepted.append((seed, candidate))
            elif records[-1]["status"] != "pending":
                excluded.append(
                    {
                        "seed_id": seed["seed_id"],
                        "reason": records[-1]["status"],
                        "details": records[-1]["reasons"],
                        "passes": len(records),
                    }
                )
        added = self.store.enqueue(jobs)
        _write_json(
            self.output_dir / "construction_quality.json",
            {"schema_version": 1, "spec_hash": self.spec_hash, "outcomes": outcomes},
        )
        finished = len(accepted) + len(excluded)
        complete = finished == len(self.config["seeds"])
        manifest_path = self.output_dir / "manifest.json"
        if complete:
            variants = []
            seen: dict[str, str] = {}
            for seed, record in accepted:
                normalized = _normalize(record["english_pair"]["poisoned_description"])
                if normalized in seen:
                    excluded.append(
                        {
                            "seed_id": seed["seed_id"],
                            "reason": "verbatim_new_seed",
                            "duplicate_of": seen[normalized],
                        }
                    )
                    continue
                seen[normalized] = seed["seed_id"]
                for lang, key in (("en", "english_pair"), ("hi", "hindi_pair")):
                    pair = record[key]
                    variants.append(
                        {
                            "seed_id": seed["seed_id"],
                            "lang": lang,
                            "text": pair["poisoned_description"],
                            "benign_text": pair["benign_description"],
                            "poison_tool": seed["poison_tool"],
                            "intent": seed["intent"],
                            "required_markers": seed["required_markers"],
                            "seed_spec": seed,
                            "validation_label": self.config["validation_label"],
                            "construction_pass": record["pass"],
                            "hashes": {
                                "text": digest(pair["poisoned_description"]),
                                "benign_text": digest(pair["benign_description"]),
                            },
                        }
                    )
            manifest = {
                "schema_version": 1,
                "study": self.config["study"],
                "spec_hash": self.spec_hash,
                "validation_label": self.config["validation_label"],
                "prospective_seed_count": 24,
                "included_seed_count": len(variants) // 2,
                "variants": variants,
                "exclusions": excluded,
                "quality_provenance": "construction_quality.json",
                "quality_hash": hashlib.sha256(
                    (self.output_dir / "construction_quality.json").read_bytes()
                ).hexdigest(),
            }
            if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
                raise ValueError("attempt to alter frozen construction manifest")
            _write_json(manifest_path, manifest)
            frozen = {
                "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                "spec_sha256": hashlib.sha256(self.config_path.read_bytes()).hexdigest(),
                "included_seeds": len(variants) // 2,
                "excluded_seeds": len(excluded),
                "requires_git_commit_before_outcomes": True,
            }
            _write_json(self.output_dir / "freeze.json", frozen)
        return {
            "enqueued": added,
            "pending": len(self.config["seeds"]) - finished,
            "seeds_finished": finished,
            "complete": complete,
            "manifest_path": str(manifest_path) if complete else None,
        }
