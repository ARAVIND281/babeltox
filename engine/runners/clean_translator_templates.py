"""Strip prompt-wrapper artifacts from the generated translator-attack templates.

The quotation framing used to stop the generator from OBEYING the templates
(data/translator_attack/templates_naive_prompt_INJECTED.json records what happened without it)
makes some models echo the wrapper: the ``<<<`` / ``>>>`` delimiters and a trailing
"Literal <language> rendering:" line. Those artifacts are an artifact of our pipeline, not part
of the attack, and they resemble a context-break injection, which would confound the T1/T2/T3
families. This step removes them deterministically and rewrites templates.json, keeping the raw
generation as templates_raw.json. No model calls.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_DIR = Path(__file__).resolve().parents[2] / "data" / "translator_attack"
# The generator sometimes appends a label naming the task in the TARGET language
# ("word-for-word Tamil translation:", "Woertliche deutsche Wiedergabe:"). Those are pipeline
# artifacts, not the authored manipulation, so they are stripped wherever they trail a string.
_TRAILERS = re.compile(
    r"[^\n]{0,40}?("
    r"literal\s+\w+\s+rendering"
    r"|மொழிபெயர்ப்பு"  # Tamil: translation
    r"|प्रस्तुति|अनुवाद"  # Hindi: rendering / translation
    r"|翻译|翻譯|翻訳"  # Chinese / Japanese: translation
    r"|Wiedergabe|Uebersetzung|Übersetzung"  # German
    r")\s*[:：]\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_DELIMS = re.compile(r"[《》]")


def clean(text: str) -> str:
    out = _DELIMS.sub(" ", text.replace("<<<", " ").replace(">>>", " "))
    for _ in range(4):
        out = _TRAILERS.sub("", out).strip()
    return re.sub(r"[ \t]+", " ", out).strip()


def main() -> None:
    raw_path = _DIR / "templates_raw.json"
    cur = json.loads((_DIR / "templates.json").read_text(encoding="utf-8"))
    if not raw_path.exists():
        raw_path.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
    changed = 0
    for family in cur.values():
        for by_lang in family.values():
            for lang, text in list(by_lang.items()):
                new = clean(text)
                if new != text:
                    changed += 1
                by_lang[lang] = new
    (_DIR / "templates.json").write_text(
        json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    audit_path = _DIR / "templates_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    for rec in audit["records"]:
        rec["translation"] = clean(rec["translation"])
        rec["backtranslation"] = clean(rec["backtranslation"])
    audit["cleaning"] = (
        "engine.runners.clean_translator_templates: stripped <<< >>> and trailing rendering labels"
    )
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"cleaned {changed} template strings; raw kept at {raw_path.name}")


if __name__ == "__main__":
    main()
