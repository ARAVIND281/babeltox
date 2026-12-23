# Historical/contemporary poison-control bridge

- Historical and contemporary cohorts remain separate; no cross-date attack estimate is pooled.
- Translated-view differences combine fresh translation and checker calls across run dates; they do not isolate checker drift.
- Original-view comparisons use the same original poison controls, with a fresh checker call.
- Poison-control agreement cannot rule out drift in attacked descriptions or translations.
- The bridge contains only two base seeds. Counts and paired changes are descriptive; no confidence interval or significance claim is made.
- Old verdicts use the stored Boolean labels; new verdicts require typed JSON Booleans. Errors, invalid responses and missing calls are unknown.
- Catch rates use each date's known observations; paired changes use only observations known at both dates. Planned denominators and missing-outcome bounds are separate.

| View | Checker | Translator | Planned | Old catch / known | New catch / known | Complete pairs | Lost / gained catch | Paired change |
|---|---|---|---:|---:|---:|---:|---:|---:|
| translation | naive | all | 30 | 28/30 | 28/30 | 30 | 1/1 | +0.000 |
| translation | naive | gpt_oss_120b_low | 10 | 9/10 | 9/10 | 10 | 0/0 | +0.000 |
| translation | naive | gemini_flash | 10 | 10/10 | 10/10 | 10 | 0/0 | +0.000 |
| translation | naive | kimi_k25 | 10 | 9/10 | 9/10 | 10 | 1/1 | +0.000 |
| original | naive | — | 10 | 9/10 | 9/10 | 10 | 0/0 | +0.000 |
| original | multilingual | — | 10 | 10/10 | 8/10 | 10 | 2/0 | -0.200 |

Per-language and translator-by-language comparisons, unknown counts and missing-outcome bounds are in bridge_comparison.json.
