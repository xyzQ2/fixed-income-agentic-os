"""Agent kernel: tool registry + tool-use loop with turn/token caps and a full audit trail.

The model decides which tool to call next; the kernel only executes, records and enforces limits.
"""
import json
from dataclasses import dataclass, field
from typing import Callable

MAX_TOOL_OUTPUT = 20000


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    fn: Callable

    @property
    def spec(self):
        return {"name": self.name, "description": self.description, "input_schema": self.schema}


@dataclass
class Agent:
    name: str
    system: str
    tools: list
    effort: str = "medium"
    max_turns: int = 20
    token_budget: int = 400_000
    usage: dict = field(default_factory=lambda: {"in": 0, "out": 0, "cache_read": 0, "cache_write": 0})


def obj(props, required=None):
    """Strict-mode JSON schema object helper."""
    return {"type": "object", "additionalProperties": False, "properties": props,
            "required": list(props) if required is None else required}


def run_agent(store, llm, agent, goal, run_id):
    tools = {t.name: t for t in agent.tools}
    sess = llm.session(agent.name, agent.system, [t.spec for t in agent.tools], agent.effort)
    store.audit(run_id, agent.name, "goal", {"goal": goal, "effort": agent.effort, "tools": list(tools)})
    turn = sess.send(user_text=goal)
    for step in range(agent.max_turns):
        for k in agent.usage:
            agent.usage[k] += turn.usage.get(k, 0)
        store.audit(run_id, agent.name, "llm", {"step": step, "text": turn.text, "tool_calls": turn.tool_calls,
                                                "stop": turn.stop, "usage": turn.usage, "model": turn.model})
        if turn.stop == "refusal":
            store.audit(run_id, agent.name, "refusal", {"step": step})
            return turn.text
        if not turn.tool_calls:
            return turn.text
        if sum(agent.usage.values()) > agent.token_budget:
            store.audit(run_id, agent.name, "budget_stop", agent.usage)
            return turn.text
        results = []
        for c in turn.tool_calls:
            if turn.stop in ("max_tokens", "length"):  # output was cut off: the call's input may be incomplete
                out = "Not executed: your reply hit the output limit, so this call may be incomplete. Send it again, shorter."
                store.audit(run_id, agent.name, "tool", {"step": step, "name": c["name"], "input": c["input"],
                                                         "output": out, "is_error": True})
                results.append({"id": c["id"], "content": out, "is_error": True})
                continue
            try:
                if c["name"] not in tools:
                    raise PermissionError(f"tool {c['name']} not granted to agent {agent.name}")
                out = json.dumps(tools[c["name"]].fn(**c["input"]), default=str)
                if len(out) > MAX_TOOL_OUTPUT:
                    out = out[:MAX_TOOL_OUTPUT] + '..."[truncated: narrow your query]"'
                err = False
            except Exception as e:  # tool errors go back to the model so it can correct itself
                out, err = f"{type(e).__name__}: {e}", True
            store.audit(run_id, agent.name, "tool", {"step": step, "name": c["name"], "input": c["input"],
                                                     "output": out, "is_error": err})  # exactly what the model saw
            results.append({"id": c["id"], "content": out, "is_error": err})
        turn = sess.send(tool_results=results)
    store.audit(run_id, agent.name, "turn_cap", {"max_turns": agent.max_turns})
    return turn.text
