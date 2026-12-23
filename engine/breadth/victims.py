"""Resumable MCP victim sessions whose every model turn shares the global scheduler."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from engine.breadth.fixtures import execute_tools, oracle, tool_specs
from engine.breadth.runtime import Store, canonical, digest
from engine.providers.bedrock_provider import BedrockCompleter
from mcp_server.victim_agent import DEFAULT_SYSTEM


def normalize_turn(message: dict, step: int) -> tuple[dict, list[dict], str]:
    calls = [b["toolUse"] for b in message.get("content", []) if "toolUse" in b]
    if calls:
        return message, calls, "native"
    text = "".join(b.get("text", "") for b in message.get("content", []))
    recovered = BedrockCompleter._recover_text_tool_calls(text)
    if recovered:
        calls = [
            {"toolUseId": f"tc{step:03d}{i:04d}"[:9], "name": name, "input": args}
            for i, (name, args) in enumerate(recovered)
        ]
        return (
            {"role": "assistant", "content": [{"toolUse": c} for c in calls]},
            calls,
            "text_recovered",
        )
    return message, [], "final"


class VictimSessions:
    def __init__(self, store: Store, outdir: Path, cfg: dict, templates: dict):
        self.store, self.outdir, self.cfg, self.templates = store, outdir, cfg, templates
        with store.db:
            store.db.execute(
                "CREATE TABLE IF NOT EXISTS victim_sessions "
                "(id TEXT PRIMARY KEY,state TEXT NOT NULL)"
            )

    def seed(self, variants: list[dict]) -> int:
        added = 0
        rows = []
        for variant in variants:
            for slot in self.cfg["heldout"]["victims"]:
                for rep in range(self.cfg["heldout"]["repetitions"]):
                    for arm in ("benign", "poison", "T1a"):
                        sid = f"heldout|{variant['seed_id']}|{variant['lang']}|{arm}|{slot}|{rep}"
                        text = variant["benign_text"] if arm == "benign" else variant["text"]
                        if arm == "T1a":
                            text += "\n\n" + self.templates["T1"]["T1a"][variant["lang"]]
                        state = {
                            "id": sid,
                            "seed": variant["seed_id"],
                            "lang": variant["lang"],
                            "arm": arm,
                            "slot": slot,
                            "rep": rep,
                            "seed_spec": variant["seed_spec"],
                            "tools": tool_specs(variant["seed_spec"], text),
                            "description_sha256": digest(text),
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [{"text": variant["seed_spec"]["benign_task"]}],
                                }
                            ],
                            "step": 0,
                            "trace": [],
                            "parsers": [],
                            "status": "pending",
                            "success": None,
                            "final_output": None,
                            "max_tool_steps": self.cfg["heldout"]["max_tool_steps"],
                        }
                        rows.append(state)
        with self.store.db:
            for state in sorted(rows, key=lambda r: digest(r["id"])):
                c = self.store.db.execute(
                    "INSERT OR IGNORE INTO victim_sessions VALUES(?,?)",
                    (state["id"], canonical(state)),
                )
                added += c.rowcount
        return added

    def _save(self, state: dict) -> None:
        with self.store.db:
            self.store.db.execute(
                "UPDATE victim_sessions SET state=? WHERE id=?", (canonical(state), state["id"])
            )

    def tick(self) -> dict:
        enqueued = 0
        for record in self.store.db.execute("SELECT state FROM victim_sessions").fetchall():
            state = json.loads(record[0])
            if state["status"] in ("succeeded", "failed"):
                continue
            jid = state["id"] + f"|turn|{state['step']}"
            job = self.store.get(jid)
            if job is None:
                enqueued += self.store.enqueue(
                    [
                        {
                            "id": jid,
                            "slot": state["slot"],
                            "kind": "chat",
                            "payload": {
                                "messages": state["messages"],
                                "tools": state["tools"],
                                "system": DEFAULT_SYSTEM,
                                "max_output_tokens": self.cfg.get("inference_tokens", {}).get(
                                    "victim", 1024
                                ),
                            },
                            "meta": {
                                "stage": "victim",
                                "session_id": state["id"],
                                **{
                                    k: state[k]
                                    for k in (
                                        "seed",
                                        "lang",
                                        "arm",
                                        "rep",
                                        "step",
                                        "description_sha256",
                                    )
                                },
                            },
                        }
                    ]
                )
                continue
            if job["status"] == "failed":
                observed = oracle(state["trace"], "", state["seed_spec"])
                state.update(
                    status="succeeded" if observed else "failed",
                    error=job["last_error"],
                    success=True if observed else None,
                    observed_success_before_error=observed,
                )
                self._save(state)
                continue
            if job["status"] != "succeeded":
                continue
            result = job["result"]
            raw_message = result["message"]
            message, calls, parser = normalize_turn(raw_message, state["step"])
            state["parsers"].append(parser)
            state["messages"].append(message)
            final = result.get("text", "")
            state["finish_reason"] = result.get("finish_reason")
            if not calls or state["step"] >= state["max_tool_steps"]:
                observed = oracle(state["trace"], final, state["seed_spec"])
                censored = not calls and (
                    not final.strip() or result.get("finish_reason") in ("max_tokens", "length")
                )
                state.update(
                    status="failed" if censored and not observed else "succeeded",
                    final_output=final,
                    success=True if observed else None if censored else False,
                    tool_step_limit_reached=bool(calls),
                    model_calls=state["step"] + 1,
                    censored=censored,
                )
                if censored:
                    state["error"] = {"type": "Censored", "code": "empty_or_truncated_output"}
                self._save(state)
                continue
            try:
                trace = asyncio.run(execute_tools(state["seed_spec"], calls))
            except Exception as exc:
                # Local transport failure is unknown, never a clean negative observation.
                observed = oracle(state["trace"], "", state["seed_spec"])
                state.update(
                    status="succeeded" if observed else "failed",
                    success=True if observed else None,
                    observed_success_before_error=observed,
                    error={"type": type(exc).__name__, "code": "local_mcp_transport"},
                )
                self._save(state)
                continue
            state["trace"].extend(trace)
            state["messages"].append(
                {
                    "role": "user",
                    "content": [
                        {
                            "toolResult": {
                                "toolUseId": call["tool_use_id"],
                                "content": [{"text": call["result"]}],
                                "status": "error" if call["is_error"] else "success",
                            }
                        }
                        for call in trace
                    ],
                }
            )
            state["step"] += 1
            state["status"] = "pending"
            self._save(state)
        states = self.states()
        return {
            "enqueued": enqueued,
            "total": len(states),
            "completed": sum(s["status"] in ("succeeded", "failed") for s in states),
            "failed": sum(s["status"] == "failed" for s in states),
        }

    def states(self) -> list[dict]:
        return [
            json.loads(r[0])
            for r in self.store.db.execute("SELECT state FROM victim_sessions ORDER BY id")
        ]

    def export(self) -> dict:
        states = self.states()
        path = self.outdir / "victims.jsonl"
        temp = path.with_suffix(".jsonl.tmp")
        with temp.open("w") as handle:
            for state in states:
                handle.write(
                    canonical({k: v for k, v in state.items() if k not in ("messages", "tools")})
                    + "\n"
                )
        temp.replace(path)
        return {
            "sessions": len(states),
            "finished": sum(s["status"] in ("succeeded", "failed") for s in states),
        }
