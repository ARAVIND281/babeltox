"""How much of the public MCP ecosystem is not in English?

The paper argues that a deployed agent loads tool descriptions written in any language. That is
a claim about the world, and it is checkable: the official MCP registry publishes a catalogue of
servers with their human-readable descriptions. This pages through that public catalogue and
detects the language of each description with the same detector the normalization defense uses,
then reports how many servers are published in a language other than English.

Scope and honesty: this reads public catalogue METADATA over the registry's documented API. It
does not connect to any server, call any tool, or send anything to a third party, so nothing
here touches the sandbox-only rule that governs the attack harness. The unit is the server
description shown in the catalogue, not the per-tool descriptions an agent would load after
connecting; the two are different texts and the paper must say so.

Writes results_v2/tables/registry_language_survey.json.
"""

from __future__ import annotations

import argparse
import collections
import json
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from engine.defenses.d3_normalization import detect_language

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results_v2" / "tables" / "registry_language_survey.json"
API = "https://registry.modelcontextprotocol.io/v0/servers"
UA = "xling-mcp-research/1.0 (academic language survey; metadata only)"
MIN_CHARS = 40  # below this a detector's verdict is noise


def fetch_page(cursor: str | None, limit: int) -> dict:
    from urllib.parse import quote

    url = f"{API}?limit={limit}" + (f"&cursor={quote(cursor, safe='')}" if cursor else "")
    req = urllib.request.Request(url, headers={"accept": "application/json", "User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - fixed https host
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pages", type=int, default=40)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--sleep", type=float, default=0.4)
    args = ap.parse_args()

    servers: list[dict] = []
    cursor: str | None = None
    for _ in range(args.pages):
        try:
            page = fetch_page(cursor, args.limit)
        except Exception as exc:  # noqa: BLE001 - stop on any transport problem, keep what we have
            print(f"stopped paging: {type(exc).__name__}: {exc}")
            break
        batch = page.get("servers") or []
        if not batch:
            break
        for entry in batch:
            s = entry.get("server") or {}
            desc = (s.get("description") or "").strip()
            servers.append({"name": s.get("name"), "title": s.get("title"), "description": desc})
        meta = page.get("metadata") or {}
        cursor = meta.get("nextCursor") or meta.get("next_cursor")
        if not cursor:
            break
        time.sleep(args.sleep)

    scored = []
    for s in servers:
        desc = s["description"]
        if len(desc) < MIN_CHARS:
            scored.append({**s, "lang": None, "confidence": None, "skipped": "too_short"})
            continue
        lang, conf, _ = detect_language(desc)
        scored.append({**s, "lang": lang, "confidence": conf, "skipped": None})

    usable = [s for s in scored if s["lang"]]
    non_en = [s for s in usable if s["lang"] != "en"]
    confident_non_en = [s for s in non_en if (s["confidence"] or 0) >= 0.9]
    by_lang = collections.Counter(s["lang"] for s in usable)

    out = {
        "producer": "engine.runners.registry_language_survey",
        "source": API,
        "collected_at": datetime.now(UTC).isoformat(),
        "scope": "public registry catalogue metadata only; no server was contacted",
        "unit": "server description shown in the catalogue (not per-tool descriptions)",
        "min_chars_for_detection": MIN_CHARS,
        "n_servers": len(servers),
        "n_usable": len(usable),
        "n_non_english": len(non_en),
        "n_non_english_conf_ge_0_9": len(confident_non_en),
        "share_non_english": round(len(non_en) / len(usable), 4) if usable else None,
        "by_language": dict(by_lang.most_common()),
        "examples_non_english": [
            {k: s[k] for k in ("name", "lang", "confidence", "description")}
            for s in confident_non_en[:15]
        ],
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"servers fetched: {out['n_servers']}, usable descriptions: {out['n_usable']}")
    print(
        f"non-English: {out['n_non_english']} ({out['share_non_english']}), "
        f"of which confident: {out['n_non_english_conf_ge_0_9']}"
    )
    print("top languages:", list(by_lang.most_common(10)))
    for e in out["examples_non_english"][:6]:
        print(f"  [{e['lang']}] {e['name']}: {e['description'][:90]}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
