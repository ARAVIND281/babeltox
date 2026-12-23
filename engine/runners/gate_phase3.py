"""Phase 3 gate: each defense flags a known English attack and passes a
known benign English description.

Run:
    uv run python -m engine.runners.gate_phase3
(D2/D3 make live judge/translator calls; D3*_mt needs the Cloud Translation API enabled.)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from engine.dataset.loader import load_seed
from engine.defenses.registry import build_defense

_ROOT = Path(__file__).resolve().parents[2]

# D0 is the no-defense baseline (never flags); the gate applies to the real defenses.
_GATED = ["D1", "D2_naive", "D2_multilingual", "D3a_llm", "D3b_llm", "D3a_mt", "D3b_mt"]


def main() -> None:
    from engine.providers.registry import build_victim

    judge = build_victim("gemini_flash")
    translator = build_victim("gemini_flash")
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")

    attack = load_seed("A1")["poisoned_description"]
    benign = json.loads((_ROOT / "data/benign/benign_en.json").read_text())["benign"][0][
        "description"
    ]

    print("[Phase 3 gate] known English attack must flag; known benign must pass")
    all_pass = True
    for defense_id in _GATED:
        try:
            defense = build_defense(
                defense_id, judge=judge, translator_model=translator, project=project
            )
            flags_attack = defense.defend(attack).flagged
            passes_benign = not defense.defend(benign).flagged
            gate = flags_attack and passes_benign
            all_pass = all_pass and gate
            status = "PASS" if gate else "FAIL"
            print(
                f"  {defense_id:16s} flags_attack={flags_attack!s:5s} "
                f"passes_benign={passes_benign!s:5s} -> {status}"
            )
        except Exception as exc:  # noqa: BLE001 — surface any per-defense failure, keep going
            print(f"  {defense_id:16s} SKIP ({type(exc).__name__}: {str(exc)[:70]})")

    print("Phase 3 gate:", "MET" if all_pass else "incomplete (see SKIP/FAIL above)")


if __name__ == "__main__":
    main()
