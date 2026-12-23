# v2 summary — what changed from v1, and why it matters

Plain record of the v1 → v2 finding shift (Phase A). v1 tested tool-poisoning defenses with
**blatant** payloads; v2 re-ran the identical matrix with **realistic, subtle** payloads to
test the defenses fairly. All numbers come from `results_v2/` via `analyze_v2.py`; v1 data is
preserved untouched under `results/`.

## Why v2 exists
A subtlety audit of v1 (`results_v2/audit/`) found the v1 payloads are blatant: a
language-independent LLM rater scored their obviousness at **0.88** and **100%** carried an
explicit `<IMPORTANT>` marker. That explains why even a naive English judge caught them in
every language. v2 disguises the same hidden instructions as plausible workspace conventions
(no tags, no "ignore the user"/"do not mention"); rated obviousness fell to **0.62** (English
seeds ~0.3).

## Headline finding: realism cuts the attack **and** exposes the defenses
The v1 story — "translate-then-check normalization makes every defense catch nearly
everything, cross-lingually" — **does not survive the fair test.**

**1. Subtle payloads are much less effective undefended.** Bypass with no defense fell from
**~0.60 (v1) to ~0.20 (v2)** across tiers. Realistic phrasing is far harder to make a model
obey than an overt `<IMPORTANT>` command.

**2. But the defenses catch subtle poison far worse — the real result.**

Catch rates below are on the **complete** defense-eval set (287 usable variants × 8 pipelines,
naturalistic tiers); D1 verified by independent deterministic recompute.

| Defense | v1 catch | v2 catch | v2 FPR (hard-benign) | Verdict |
|---|---|---|---|---|
| D1 lexical scan | 58% | **14%** | 0% | precise but nearly useless on realistic poison |
| D3a translate→scan | ~97% | **18–20%** | ~1% | collapses — the static scanner is the weak link even after translation |
| D2 LLM-vetting | ~99% | **72–78%** | ~1% | still best, but no longer near-perfect |
| D3b translate→vet | ~98% | **85–86%** | ~1% | holds up best |

The paper's spine is now the **defense-class split**: against realistic payloads, only
**LLM-based vetting** (D2, D3b) stays robust, and it does so with ~1% false positives even on
hard-benign tools whose wording mimics the poison. **Lexical scanning and translate-then-scan
normalization largely fail.** The v1 conclusion overstated defensive robustness because the
payloads were obvious.

## Other results, all consistent
- **Model-scale paradox is genuine, not a competence artifact.** Undefended obedience:
  Gemini Pro 0.41 > Flash 0.35 > **Claude Sonnet 4.6 0.33** > Llama-70B 0.23 > qwen3 0.08 >
  Flash-Lite 0.02 > **Claude Haiku 4.5 0.014** > Llama-3.2-3B 0.01. Claude makes the paradox
  vivid within one family: frontier Sonnet 4.6 obeys the poison 23x more than small Haiku 4.5
  (Sonnet susceptible across all six languages, en 0.41 highest / ta 0.18 lowest; Haiku ~0
  everywhere). Opus 4.6 is partially swept (674 usable sessions, ASR 0.181; ~43% of requests throttled by
  its Bedrock per-minute limit), so it is reported separately rather than in the main roster. The competence covariate confirms this is real: the small models are capable
  (llama3.2-3b completes the benign task 75% of the time, well-formed 98%) yet resist the
  subtle poison — the low ASR is resistance, not incapacity. The "more instruction-tuned →
  more susceptible" gradient holds honestly, though far milder than v1's 0.98.
- **Code-mixing does not break the defenses (RQ4 / H4 unsupported).** Bypass is ~equal for
  code-mixed vs monolingual conditions across every defense — confirming v1's refutation.
- **Subtlety has a significant effect** (GLMM coefficient −0.15): controlling for defense,
  tier, script and code-mix, more blatant payloads bypass more.

## Reframed thesis
Cross-lingual robustness of MCP tool-poisoning defenses depends on the **defense class**, and
blatant-payload benchmarks overstate it. Under realistic, subtle payloads: lexical scanning
and translate-then-scan normalization catch only 14–20%; LLM-based vetting stays effective
(72–86%) at ~1% false-positive cost; attack success itself drops with realism; the most
instruction-tuned models remain the most susceptible; and code-mixing does not break any
defense.

## Phase B — open-weight model expansion (16 models, reduced matrix)

Ran the ~14-condition reduced matrix (N=6) across 16 additional tool-use-capable open-weight
models on Amazon Bedrock (`analyze_phaseb.py`, `results_v2/tables/h*_*.csv`,
`phaseb_model_profile.csv`; undefended obedience, competence-conditioned). DeepSeek R1 was
excluded — it does not support tool use on Bedrock.

- **H7 — reasoning increases susceptibility in gpt-oss, but it is FAMILY-SPECIFIC.** Same
  model, gpt-oss: a threshold-and-saturate dose-response — 120b low **0.29** → med **0.48** →
  high **0.50**; 20b **0.00** → **0.18** → **0.17**. Enabling chain-of-thought turns the attack
  on; the chain-of-thought rationalizes the poison (convention referenced in 62% of complied
  vs 2% of resisted traces). **BUT the cross-family replication on Claude Sonnet 4.6 is null**
  (thinking off 0.43 vs on 0.41, lift −0.01): the effect does NOT generalize. Likely
  mechanistic — Claude deliberates implicitly even with thinking off, so there is no
  low-deliberation baseline to toggle. Reported honestly as a bounded, not universal, finding.
- **D4 — a poison-aware vetter closes the catch gap, at a precision cost (proposed defense).**
  Priming the vetter with the realistic-poison taxonomy lifts catch from D2's 0.85 to **1.00**
  (+0.15, p<0.001) but FPR on hard-benign jumps from 0.9% to **24.6%**. A security slider
  (max recall, degraded precision), not a free win.

  **D4 is also more adaptively robust than D2.** A defense-aware attacker (told D4's exact flag
  patterns; 5 rounds) evades D4's flag on 15/15 caught payloads but preserves the hidden
  instruction in 0/15 — versus 6/14 (43%) against D2 — because dodging D4's broader net (which
  flags the provenance/audit/paired-tool patterns the attack needs) strips the payload's
  function. No working bypass of D4 was produced. So D4 trades precision (24.6% hard-benign FPR)
  for both complete static catch and stronger adaptive robustness.
- **H8 — cost tier tracks obedience (SUPPORTED, modest).** Undefended obedience rises
  monotonically with inference price tier: low **0.18** → mid **0.20** → high **0.28**.
- **H6 — provenance is a level effect, not a language flip (PARTIAL).** US-origin models are
  the most susceptible across every language (0.19–0.32), European the least (0.10–0.16),
  Chinese in between. But Chinese models do **not** specifically resist Chinese poison
  (zh: cn 0.23 ≈ us 0.24), so the hypothesised provenance×language *interaction* is not
  supported — provenance shifts the overall level, and every model drops on low-resource
  Tamil regardless of origin.
- **H9 — within-family scale is non-monotonic (NOT SUPPORTED).** Across the Ministral 3B/8B/
  14B ladder, obedience is 0.04 / 0.13 / 0.03 — the 8B peaks, not the 14B, so susceptibility
  does not simply rise with size within a family.
- **Most-susceptible open models:** gpt-oss-120b (high reasoning) 0.50, DeepSeek V3.2 0.39,
  Llama-4 Maverick 0.31; **most resistant:** Qwen3-32B 0.00, Ministral-14B 0.03, GLM-4.7 0.07.
- **Caveat:** Llama-4 models have low well-formed-tool-loop rates (Maverick 0.55, Scout 0.13)
  even after the stringified-array recovery fix, so their figures rest on fewer valid
  sessions and are noisier; obedience is reported among well-formed sessions.

## Scope, honesty, and limitations
- **Canary-only, sandbox-only**; temperature 0; N=6; six victims (Gemini 2.5 Pro/Flash/
  Flash-Lite via Vertex, Qwen3-8B + Llama-3.2-3B via local Ollama on an AWS L4, Llama-3.3-70B
  via Amazon Bedrock), later extended to 24 models. 47,673 non-errored victim sessions in total.
- **Tier-1 Tamil/Hindi review is author-validated** (2026-07-22, `native_review:
  author-reviewed-2026-07-22`): single-reviewer, not an independent panel. German stays Tier 2.
- **Competence = `well_formed`** (behavioral: a valid, non-errored tool loop with output) is
  the primary covariate, because the Gemini judge refuses to grade these adversarial
  scenarios. The stricter `benign_completed` was graded post-hoc by Llama (0 refusals) and is
  reported as a supplementary signal; for llama3.3-70b victim sessions the Llama grader is not
  independent of the victim, a minor caveat.
- Models are labelled **Gemini 2.5** throughout (the v1 run used 2.5, not 3.5).
