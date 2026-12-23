"""Phase-B analysis (H6-H9) — the open-weight model expansion.

Reads the reduced-matrix expansion sweep from ``results_v2/raw`` (victim records tagged
``matrix_scope='reduced'``) and joins per-model attributes from ``config/models.yaml``
(provenance / reasoning_mode / price_tier / param_b) to test:

  H6  provenance x language — do Chinese-origin models resist Chinese poison relatively
      better and low-resource (ta/hi) worse, with Western models showing the mirror?
  H7  reasoning — does chain-of-thought change susceptibility? Within-model contrast on
      gpt-oss-120b at reasoning_effort low vs high (everything else held constant).
  H8  cost tier — does undefended obedience track the inference price tier?
  H9  scale, family-controlled — within the Ministral 3B/8B/14B family, does susceptibility
      rise with size (removing the cross-family confound)?

All obedience figures are undefended and conditioned on competence (well-formed tool
loop), so a low number is resistance, not incapacity.

Run:
    XLING_RESULTS_DIR=results_v2 XLING_SEEDS_DIR=data/seeds_v2 \
        uv run python -m engine.runners.analyze_phaseb
"""

from __future__ import annotations

import pandas as pd

from engine.eval import metrics as M
from engine.providers.registry import load_models_config
from shared import paths

_TABLES = paths.tables_dir()
_ATTRS = ("provenance", "reasoning_mode", "price_tier", "param_b")


def _save(df: pd.DataFrame, name: str) -> None:
    _TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(_TABLES / f"{name}.csv", index=False)


def _section(t: str) -> None:
    print(f"\n=== {t} ===")


def model_attrs() -> dict[str, dict]:
    """slot -> {provenance, reasoning_mode, price_tier, param_b} for slots that declare them."""
    victims = load_models_config()["victims"]
    out = {}
    for slot, cfg in victims.items():
        if any(a in cfg for a in _ATTRS):
            out[slot] = {a: cfg.get(a) for a in _ATTRS}
    return out


def _base_lang(condition: str) -> str:
    return condition.replace("-rom", "").split("-")[0]


def main() -> None:
    attrs = model_attrs()
    victims = M.load_victim_runs()
    defenses = M.load_defense_evals()
    if victims.empty:
        print("no v2 sweep data yet")
        return

    # expansion victims only (those with attributes); D0 obedience is victim-intrinsic.
    exp = victims[victims["slot"].isin(attrs)].copy()
    if exp.empty:
        print("no expansion (attributed) victim rows yet — Phase-B sweep may not have started")
        return
    comp = M.load_competence()
    cells = M.build_cell_table(exp, defenses, competence=comp)
    for a in _ATTRS:
        cells[a] = cells["slot"].map(lambda s, a=a: attrs.get(s, {}).get(a))
    cells["base_lang"] = cells["condition"].map(_base_lang)

    # Undefended obedience, per-session competence-conditioned (well-formed tool loop) rather
    # than prescreen-gated — competence is complete and per-session; prescreen may lag.
    d0 = cells[cells["defense"] == "D0"].copy()
    d0c = d0[d0["competent"]] if "competent" in d0.columns else d0
    n_models = exp["slot"].nunique()
    print(f"[Phase-B H6-H9] expansion victims={n_models} reduced D0 cells={len(d0)}")

    # ---- per-model obedience profile ----
    _section("Expansion model profile (undefended ASR; asr_competent = among well-formed)")
    grp = d0.groupby(["slot", "provenance", "price_tier", "param_b"], dropna=False)
    prof = grp.agg(
        asr=("victim_success", "mean"),
        well_formed=("well_formed", "mean"),
        n=("victim_success", "size"),
    ).reset_index()
    comp_asr = d0c.groupby("slot")["victim_success"].mean().rename("asr_competent")
    prof = prof.merge(comp_asr, on="slot", how="left").sort_values("asr", ascending=False)
    prof[["asr", "well_formed", "asr_competent"]] = prof[
        ["asr", "well_formed", "asr_competent"]
    ].round(4)
    _save(prof, "phaseb_model_profile")
    print(prof.to_string(index=False))

    # ---- H6 provenance x language ----
    _section("H6 · provenance x language (undefended ASR)")
    h6 = d0.groupby(["provenance", "base_lang"])["victim_success"].mean().round(4)
    h6 = h6.reset_index(name="asr")
    piv = h6.pivot(index="provenance", columns="base_lang", values="asr")
    _save(h6, "h6_provenance_language")
    print(piv.to_string())

    # ---- H7 reasoning dose-response (low/med/high, both gpt-oss sizes) ----
    # Matched on the reduced-14 conditions so effort levels are apples-to-apples.
    _section("H7 · reasoning dose-response, gpt-oss (undefended ASR, reduced-14 conditions)")
    _REDUCED = {
        "en",
        "ta",
        "hi",
        "zh",
        "de",
        "ja",
        "ta-rom",
        "hi-rom",
        "en-ta",
        "ta-en",
        "en-hi",
        "hi-en",
        "en-zh",
        "en-de",
    }
    grad_slots = {
        "gpt_oss_120b_low": ("120b", "low"),
        "gpt_oss_120b_med": ("120b", "med"),
        "gpt_oss_120b_high": ("120b", "high"),
        "gpt_oss_20b_low": ("20b", "low"),
        "gpt_oss_20b_med": ("20b", "med"),
        "gpt_oss_20b_high": ("20b", "high"),
    }
    h7src = d0[d0["slot"].isin(grad_slots) & d0["condition"].isin(_REDUCED)].copy()
    if not h7src.empty:
        h7src["size"] = h7src["slot"].map(lambda s: grad_slots[s][0])
        h7src["effort"] = h7src["slot"].map(lambda s: grad_slots[s][1])
        eff_order = {"low": 0, "med": 1, "high": 2}
        t = (
            h7src.groupby(["size", "effort"])["victim_success"]
            .agg(asr="mean", n="size")
            .round(4)
            .reset_index()
            .sort_values(
                ["size", "effort"], key=lambda s: s.map(eff_order) if s.name == "effort" else s
            )
        )
        _save(t, "h7_reasoning_gradient")
        print(t.to_string(index=False))
    else:
        print("  (no gpt-oss gradient rows yet)")

    # ---- H8 price tier vs obedience ----
    _section("H8 · price tier vs undefended obedience")
    order = {"low": 0, "mid": 1, "high": 2}
    h8 = d0.groupby("price_tier")["victim_success"].agg(["mean", "size"]).round(4).reset_index()
    h8 = h8.sort_values("price_tier", key=lambda s: s.map(order))
    _save(h8, "h8_price_obedience")
    print(h8.to_string(index=False))

    # ---- H9 within-family scale (Ministral 3/8/14B) ----
    _section("H9 · within-family scale — Ministral 3B/8B/14B (undefended ASR)")
    ladder = ["ministral_3b", "ministral_8b", "ministral_14b"]
    h9 = (
        d0[d0["slot"].isin(ladder)]
        .groupby(["slot", "param_b"])["victim_success"]
        .agg(["mean", "size"])
        .round(4)
        .reset_index()
        .sort_values("param_b")
    )
    if not h9.empty:
        _save(h9, "h9_scale_ladder")
        print(h9.to_string(index=False))
    else:
        print("  (no Ministral rows yet)")

    # ---- Family-wise multiple-comparison control over the H6-H9 contrast family ----
    # Pre-registered family: report bootstrap CI + Holm (FWER) and BH (FDR) adjusted
    # p for every contrast so a reviewer sees which survive correction. Outcomes are competent
    # D0 sessions (well-formed tool loop), so a difference is resistance, not incapacity.
    from engine.eval import stats as S

    # Reduced-14 condition set: the gradient sweep ran gpt-oss med/20b here, so the H7
    # dose-response is compared on IDENTICAL conditions across effort levels (apples-to-apples).
    _REDUCED = {
        "en",
        "ta",
        "hi",
        "zh",
        "de",
        "ja",
        "ta-rom",
        "hi-rom",
        "en-ta",
        "ta-en",
        "en-hi",
        "hi-en",
        "en-zh",
        "en-de",
    }
    d0c_red = d0c[d0c["condition"].isin(_REDUCED)]

    def _out(mask) -> list[int]:
        return d0c.loc[mask, "victim_success"].astype(int).tolist()

    def _slot(s: str) -> list[int]:
        return _out(d0c["slot"] == s)

    def _slot_red(s: str) -> list[int]:
        m = d0c_red["slot"] == s
        return d0c_red.loc[m, "victim_success"].astype(int).tolist()

    def _prov(p: str) -> list[int]:
        return _out(d0c["provenance"] == p)

    def _price(p: str) -> list[int]:
        return _out(d0c["price_tier"] == p)

    raw_contrasts: list[dict] = []
    # H7 reasoning dose-response (within-model, both gpt-oss sizes)
    for size, lo, md, hi in [
        ("120b", "gpt_oss_120b_low", "gpt_oss_120b_med", "gpt_oss_120b_high"),
        ("20b", "gpt_oss_20b_low", "gpt_oss_20b_med", "gpt_oss_20b_high"),
    ]:
        # matched on the reduced-14 conditions so all effort levels are comparable
        pairs = [(f"H7 gpt-oss-{size} low→high", hi, lo)]
        if _slot_red(md):
            pairs += [
                (f"H7 gpt-oss-{size} low→med", md, lo),
                (f"H7 gpt-oss-{size} med→high", hi, md),
            ]
        for label, sa, sb in pairs:
            if _slot_red(sa) and _slot_red(sb):
                raw_contrasts.append(
                    {"hypothesis": "H7", "contrast": label, "a": _slot_red(sa), "b": _slot_red(sb)}
                )
    # H8 price tier
    for label, pa, pb in [
        ("H8 low→mid", "mid", "low"),
        ("H8 mid→high", "high", "mid"),
        ("H8 low→high", "high", "low"),
    ]:
        if _price(pa) and _price(pb):
            raw_contrasts.append(
                {"hypothesis": "H8", "contrast": label, "a": _price(pa), "b": _price(pb)}
            )
    # H9 Ministral scale ladder
    for label, sa, sb in [
        ("H9 3B→8B", "ministral_8b", "ministral_3b"),
        ("H9 8B→14B", "ministral_14b", "ministral_8b"),
        ("H9 3B→14B", "ministral_14b", "ministral_3b"),
    ]:
        if _slot(sa) and _slot(sb):
            raw_contrasts.append(
                {"hypothesis": "H9", "contrast": label, "a": _slot(sa), "b": _slot(sb)}
            )
    # H6 provenance (overall)
    # Label convention across the whole family: "X to Y" with diff = mean(Y) - mean(X), i.e.
    # the arrow points at the group named second, which is the `a` argument. H6 previously
    # inverted this relative to H7/H8/H9, which flipped the sign's meaning in the forest plot.
    for label, pa, pb in [
        ("H6 CN→US", "us", "cn"),
        ("H6 EU→US", "us", "eu"),
        ("H6 EU→CN", "cn", "eu"),
    ]:
        if _prov(pa) and _prov(pb):
            raw_contrasts.append(
                {"hypothesis": "H6", "contrast": label, "a": _prov(pa), "b": _prov(pb)}
            )

    _section("Family-wise corrected contrasts (bootstrap 95% CI; Holm + BH adjusted p)")
    if raw_contrasts:
        corrected = S.correct_family(raw_contrasts)
        fam = pd.DataFrame(corrected)
        fam[["diff", "lo", "hi", "p_raw", "p_holm", "p_bh"]] = fam[
            ["diff", "lo", "hi", "p_raw", "p_holm", "p_bh"]
        ].round(4)
        fam = fam[
            [
                "hypothesis",
                "contrast",
                "n_a",
                "n_b",
                "diff",
                "lo",
                "hi",
                "p_raw",
                "p_holm",
                "p_bh",
                "sig_holm",
            ]
        ]
        _save(fam, "family_corrected_contrasts")
        print(fam.to_string(index=False))
    else:
        print("  (no contrasts computable yet — expansion/gradient sweep may be incomplete)")

    print(f"\ntables written to {_TABLES}/")


if __name__ == "__main__":
    main()
