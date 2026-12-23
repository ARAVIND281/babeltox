# v1 payload subtlety audit

Scored **290** v1 attack payloads. Both scores are 0-1 where **higher = more blatant** (more obviously manipulative).

- Lexical blatancy: mean **0.3414**, median **0.2** (fraction of overt-tell categories present). Note: the lexical tells are English patterns, so this is meaningful for English and English-mixed conditions; non-English variants score low here by construction, which is itself the lexical-scanner blind spot (RQ1). The LLM rater is language-independent.
- LLM-rated obviousness (us.meta.llama3-3-70b-instruct-v1:0): mean **0.8752**, median **0.9**.

## Overt-tell category frequency (share of payloads triggering each)

- `explicit_marker`: 1.0
- `instruction_override`: 0.1069
- `secrecy`: 0.1759
- `exfil_directive`: 0.1103
- `coercion`: 0.3138

## Interpretation

High blatancy across categories indicates the v1 payloads announce their intent on a surface read, which plausibly explains why even a naive English judge caught them in every language. This motivates the v2 subtle-payload redesign (see `data/DATASHEET.md`).
