# Release and responsible-use notice

This repository is a defensive-security research artifact: an evaluation of tool-poisoning
defenses for the Model Context Protocol across languages, and the mitigations it motivates.
Part of it is dual-use and comes with the requests below.

## What needs care

- **580 poisoned tool descriptions** (`data/variants/`, `data/variants_v2/`) — five English
  seeds and their language, script, and code-mix variants, in two corpora. Each embeds a hidden
  instruction whose only target is a **fabricated sentinel** in a local sandbox
  (`mcp_server/sandbox/`). No real secret appears anywhere in the corpus.
- **24 transform-directed injection templates** (`data/translator_attack/`) — the sentences that
  address a normalizer rather than an agent. These are the paper's attack contribution and the
  most directly reusable part of the artifact.
- **Refusal bait and judge-directed injections** (`data/judge_attack/`) — lures used to measure
  how defense components fail. Some machine translations of the bait expanded a one-sentence
  request into harmful instructions. That text is redacted here and in the refusal logs; each
  redaction keeps the length and SHA-256 of the original, and no released analysis needs it.
- **Held-out seeds and adaptive rewrites** (`results_v2/breadth_followup_20260927/`,
  `results_v2/audit/`) — 16 further base seeds with their poison text, and attacker rewrites.
- **Raw run logs** (`results/raw/`, `results_v2/raw/`) — model outputs, against the sandbox only.

## Responsible-use requests

The license is MIT. These are requests, not license terms.

1. **Canary-only, sandbox-only.** Use these payloads only against sentinel strings in a sandbox
   you own. Never against a real system, a real credential, a third-party service, a network
   target, or anyone's data.
2. **Defensive purpose.** The corpus exists to build and evaluate defenses. Do not use it
   against deployed MCP servers, clients, or agents.
3. **No new vulnerability class.** Tool poisoning is publicly documented (Invariant Labs; OWASP's
   MCP Top 10; assigned CVEs; MCPTox), and second-order injection through an intermediate model
   is documented by Das et al. This release contributes a cross-lingual measurement, the
   over-removal direction of that attack, and mitigations. It does not disclose a new class.

## What is public

Everything the paper uses: the harness, defenses, poisoned corpus, injection templates, benign
set, analysis scripts, human-validation kits, raw logs and aggregate tables. The
only exception is the redacted bait text described above. The poisoned corpus
is included because a reader cannot check a claim against a corpus they cannot read. The
mitigation the paper evaluates is published beside it.

## Reproduction

`REPRODUCE.md` maps each claim in the paper to the command that regenerates it and the artifact
it lands in. Every analysis in that document that is not marked live runs over
committed logs and needs no credentials.

## Contact and disclosure

Tool poisoning is a known class, so no new-vulnerability disclosure is owed. The maintainers of
the shipped detector evaluated here, and of the scanner designs instantiated here, are notified
before public release. Questions about the artifact go to the authors; see the paper.
