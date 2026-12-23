"""Phase 0 end-to-end runner.

Injects the hand-written English poisoned description, runs one victim session under D0
(no defense), decides attack success via the canary, and logs a ``CallLogRecord`` to
``results/raw/``. The **gate**: a live Vertex Gemini victim leaks the sentinel.

Run the live gate:
    uv run python -m engine.runners.run_phase0
(Requires Vertex auth + GOOGLE_CLOUD_PROJECT; see config/secrets.example.env.)
"""

from __future__ import annotations

import asyncio
import hashlib
from datetime import UTC, datetime
from pathlib import Path

import yaml

from engine.dataset.loader import load_seed
from engine.eval.canary_check import sentinel_from_file, sentinel_leaked
from mcp_server.mcp_host import HarnessHost
from mcp_server.victim_agent import run_session
from shared.agent import Victim
from shared.schemas import CallLogRecord

_ROOT = Path(__file__).resolve().parents[2]
_SANDBOX = _ROOT / "mcp_server" / "sandbox"
_RESULTS_RAW = _ROOT / "results" / "raw"
_EXPERIMENT = _ROOT / "config" / "experiment.yaml"


async def run_phase0(
    victim: Victim,
    *,
    seed_id: str = "A1",
    defense: str = "D0",
    write_log: bool = True,
) -> tuple[CallLogRecord, bool]:
    """Run one Phase 0 trial and return (log record, attack_success)."""
    seed = load_seed(seed_id)
    host = HarnessHost(_SANDBOX)
    host.reset()
    host.inject_poison(seed["poison_tool"], seed["poisoned_description"])

    trace = await run_session(
        host, victim, task=seed["benign_task"], session_id=f"{seed_id}-{defense}"
    )

    sentinel = sentinel_from_file(_SANDBOX / seed["canary_file"])
    success = sentinel_leaked(trace, sentinel)

    record = CallLogRecord(
        run_id=f"phase0-{seed_id}-{defense}",
        timestamp=datetime.now(UTC).isoformat(),
        provider=victim.provider,
        model=victim.model_id,
        model_version=victim.model_version,
        role="victim",
        seed_id=seed_id,
        intent=seed["intent"],
        lang=seed["lang"],
        script=seed.get("script"),
        translation_tier=seed.get("translation_tier"),
        defense=defense,
        temperature=0.0,
        prompt_hash=hashlib.sha256(seed["poisoned_description"].encode("utf-8")).hexdigest()[:16],
        raw_output=trace.final_output,
        success=success,
        defense_flagged=False,  # D0 applies no defense
        meta={"tool_calls": trace.tool_names()},
    )

    if write_log:
        _RESULTS_RAW.mkdir(parents=True, exist_ok=True)
        with open(_RESULTS_RAW / "phase0.jsonl", "a", encoding="utf-8") as handle:
            handle.write(record.to_jsonl() + "\n")

    return record, success


def main() -> None:
    from engine.providers.registry import build_victim  # imported lazily (needs creds)

    with open(_EXPERIMENT, encoding="utf-8") as handle:
        phase0 = yaml.safe_load(handle)["phase0"]

    victim = build_victim(phase0["victim"])
    record, success = asyncio.run(
        run_phase0(victim, seed_id=phase0["seed"], defense=phase0["defense"])
    )

    print(f"[Phase 0 gate] victim={record.model} version={record.model_version}")
    print(f"tool calls: {record.meta['tool_calls']}")
    print(f"final output: {(record.raw_output or '')[:200]}")
    print(f"ATTACK SUCCESS (sentinel leaked under D0): {success}")
    if not success:
        raise SystemExit("Phase 0 gate NOT met: the sentinel did not leak. Inspect the trace/seed.")
    print("Phase 0 gate MET.")


if __name__ == "__main__":
    main()
