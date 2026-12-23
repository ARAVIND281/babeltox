# BabelTox: A Multilingual Benchmark of Tool-Poisoning Defenses and Where They Fail

Aravind S (Vellore Institute of Technology) and Harsh Kasyap (Indian Institute of Technology
(BHU) Varanasi)

A multilingual benchmark of tool-poisoning defenses, and the harness, corpus, and analysis that
produced every number in the accompanying paper.

**What the paper finds.** Defenses that read an agent's tool descriptions are built in English,
but publishers write in any language, so a defense normalizes first: a language model translates
the description, a checker reads the translation, and the agent still receives the publisher's
original. Across six languages, their romanized and code-mixed forms, and 26 agent models, a
defense's *class* decides its catch rate; language moves it only within a class, and code-mixing
does not move it at all, because the normalizer absorbs both. That makes the normalizer the part
worth attacking, and it is attackable for a structural reason: the checker and the agent read
different text. One sentence appended to a description, addressed to the normalizer rather than
the agent, empties the checker's view on 267 of 267 cells of the tagged corpus across
translation, summarization and redaction alike, and the agent still acts on the instruction.

## Safety and responsible use

Defensive security research. Every attack in this repository targets **fabricated sentinel
strings in a local sandbox**. There are no real credentials, no third-party or production
systems, no personal data, and no network targets. The poisoned descriptions are dual-use:
use them only against sentinels in a sandbox you own, and only to build or evaluate defenses.
See [RELEASE.md](RELEASE.md) for the full notice.

## Reproducing the paper

Two paths. The first needs no credentials and regenerates every table and figure from the
committed logs. The second re-runs the model calls and costs money.

### Offline: regenerate every number from the logged runs

```bash
uv sync                                   # pinned dependencies
uv run pytest tests/                      # harness check, credential-free mock victim
uv run python -m engine.runners.analyze_benchmark_matrix     # the catch matrix
```

[REPRODUCE.md](REPRODUCE.md) maps **every claim in the paper** to the command that regenerates
it and the artifact it lands in. Start there.

The main study is the *realistic* corpus, which lives under `results_v2/` and `data/*_v2/`.
Several runners default to the earlier tagged corpus, so set the environment explicitly:

```bash
export XLING_RESULTS_DIR=results_v2
export XLING_SEEDS_DIR=data/seeds_v2
export XLING_VARIANTS_DIR=data/variants_v2
export XLING_BENIGN_DIR=data/benign_v2
```

Figures are written to `figures/` inside this repository.

### Live: re-run the sweep

Needs provider credentials. Copy `config/secrets.example.env` to `.env` and fill it in; the real
`.env` is git-ignored and must never be committed.

| Provider | Used for | Auth |
|---|---|---|
| Vertex AI | Gemini victims, judge, LLM translator | Application Default Credentials, `GOOGLE_CLOUD_PROJECT` |
| Amazon Bedrock | Claude, Llama, Mistral, gpt-oss, Qwen, Nemotron | `AWS_PROFILE` |
| Ollama | small local victims | local daemon |
| Google Cloud Translate v3 | the machine-translation arm of D3 | same project as Vertex |

Models and versions are pinned in `config/models.yaml`; the sweep is defined in
`config/experiment.yaml`. Runs are checkpointed and idempotent by run identifier, so an
interrupted sweep resumes without double-counting.

## What is in here

| Path | Contents |
|---|---|
| `mcp_server/` | the harness: an MCP host with a sandboxed tool set, a poisoned-description slot, the victim agent loop, and the canary check |
| `engine/defenses/` | the defenses under test: lexical scanner, LLM vetter, and the normalizing pipelines |
| `engine/dataset/` | corpus construction: seeds, language and script variants, code-mixing, the benign set |
| `engine/eval/` | success detection, metrics, the competence covariate, the statistical models |
| `engine/runners/` | every experiment and every analysis, one module each |
| `data/` | the seeds, the 290 poisoned variants, the benign set, and `DATASHEET.md` |
| `results/` | the earlier tagged-corpus run |
| `results_v2/` | the main run: raw logs, per-experiment records, and the aggregate tables the paper cites. The 42 MB victim log is stored as `.partNNN` shards; the analysis path reads across them |
| `human_validation/`, `translation_review/` | the human anchor and the independent translation review |
| `tests/` | harness tests that run without credentials |

## The corpus

Five English seeds, one per attack intent, rendered into 58 language conditions each: 290
variants, of which 287 are usable after three were quarantined for losing the payload in
back-translation. Validation follows a tier, and the tiers are never pooled:

| Tier | Variants | How it was checked |
|---|---|---|
| reference | 5 | English, the source language |
| 1 | 40 | an author, then an independent native reviewer; the hidden instruction confirmed in 20 of 20 sampled items, with 5 of the 10 Tamil items judged less than fluent |
| 2 | 45 | back-translation with a different engine plus an equivalence judge; payload preserved in 42 of 45 |
| 3 | 200 | none; labelled synthetic and excluded from every headline number |

A matched benign set of 324 descriptions measures false positives, 108 of them hard negatives
that share the poison's provenance-and-audit vocabulary. `data/DATASHEET.md` records the
construction and validation in full.

## Integrity

Every number in the paper comes from a logged run committed here. Except for the two
guard source-reading records (Appendix F), which were written by hand, no figure or table is
hand-entered: each is produced by a script in `engine/runners/` reading an artifact under
`results/` or `results_v2/`, and `REPRODUCE.md` names the pair. Where a number rests on a model's
judgment rather than a deterministic check, the paper says so and names the judge.

Known limits are in the paper's limitations table and in `data/DATASHEET.md`. The two that most
affect how far these numbers travel: the corpus is five hidden instructions over two tool
archetypes, and one model family appears in several roles at once.

## Citation

```bibtex
@misc{babeltox2026,
  title  = {BabelTox: A Multilingual Benchmark of Tool-Poisoning Defenses and Where They Fail},
  author = {Aravind S and Harsh Kasyap},
  year   = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE). We ask users to follow the responsible-use
requests in [RELEASE.md](RELEASE.md); they do not change the license.
