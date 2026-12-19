"""Model-agnostic LLM adapter.

Each Session keeps the provider-NATIVE transcript (so e.g. Claude thinking blocks are replayed
unchanged) and hands the kernel only normalized turns: text, tool_calls, stop, usage.

Providers (AGENTOS_PROVIDER):
  anthropic      Claude API (default; server-side refusal fallback on)
  gemini         Google Gemini API (GEMINI_API_KEY or GOOGLE_API_KEY)
  bedrock        Claude via Amazon Bedrock          (AWS_REGION)
  vertex         Claude via Google Vertex AI        (VERTEX_PROJECT_ID, VERTEX_REGION)
  foundry        Claude via Microsoft Foundry       (ANTHROPIC_FOUNDRY_API_KEY, FOUNDRY_RESOURCE)
  openai_compat  any OpenAI-style /chat/completions endpoint: on-prem vLLM, Azure OpenAI, etc.
                 (OPENAI_COMPAT_BASE_URL, OPENAI_COMPAT_API_KEY)
  replay         recorded cassette (tests, offline demo, model-risk replay)
Set AGENTOS_RECORD=path.jsonl to record every normalized turn for later replay.
"""
import json, os
from dataclasses import asdict, dataclass, field

DEFAULT_MODEL = {"anthropic": "claude-opus-5-5", "gemini": "gemini-3.1-pro-preview", "bedrock": "anthropic.claude-opus-5-5",
                 "vertex": "claude-opus-5-5", "foundry": "claude-opus-5-5"}
GEMINI_OPENAI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"


@dataclass
class Turn:
    text: str = ""
    tool_calls: list = field(default_factory=list)  # [{id, name, input}]
    stop: str = "end_turn"
    usage: dict = field(default_factory=dict)
    model: str = ""  # model that actually served the turn (differs from request if a fallback ran)


class AnthropicSession:
    def __init__(self, client, model, system, tools, effort, first_party):
        self.c, self.model, self.system, self.effort, self.first_party = client, model, system, effort, first_party
        self.tools = [{**t, "strict": True} for t in tools]
        self.messages = []

    def send(self, user_text=None, tool_results=None):
        if tool_results is not None:  # all results of one turn go back in ONE user message
            self.messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": r["id"], "content": r["content"], "is_error": r.get("is_error", False)}
                for r in tool_results]})
        else:
            self.messages.append({"role": "user", "content": user_text})
        kw = dict(model=self.model, max_tokens=16000, system=self.system, tools=self.tools, messages=self.messages,
                  output_config={"effort": self.effort})
        if self.first_party:  # prompt auto-caching + policy-refusal fallback routed server-side by category
            resp = self.c.beta.messages.create(**kw, cache_control={"type": "ephemeral"},
                                               betas=["server-side-fallback-2026-07-01"],
                                               extra_body={"fallbacks": "default"})
        else:
            resp = self.c.messages.create(**kw)
        self.messages.append({"role": "assistant", "content": resp.content})  # native blocks, unchanged
        u = resp.usage
        return Turn(model=resp.model, text="".join(b.text for b in resp.content if b.type == "text"),
                    tool_calls=[{"id": b.id, "name": b.name, "input": b.input} for b in resp.content if b.type == "tool_use"],
                    stop=resp.stop_reason, usage={"in": u.input_tokens, "out": u.output_tokens,
                                                  "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                                                  "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0})


def _args(raw):
    """Malformed tool arguments go back to the model as a tool error instead of crashing the run."""
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else {"__invalid_arguments__": raw}
    except ValueError:
        return {"__invalid_arguments__": raw}


class OpenAICompatSession:
    def __init__(self, http, model, system, tools, effort):
        self.http, self.model = http, model
        self.tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                         "parameters": t["input_schema"]}} for t in tools]
        self.messages = [{"role": "system", "content": system}]

    def send(self, user_text=None, tool_results=None):
        if tool_results is not None:
            self.messages += [{"role": "tool", "tool_call_id": r["id"], "content": r["content"]} for r in tool_results]
        else:
            self.messages.append({"role": "user", "content": user_text})
        r = self.http.post("/chat/completions", json={"model": self.model, "messages": self.messages, "tools": self.tools})
        r.raise_for_status()
        body = r.json()
        msg = body["choices"][0]["message"]
        self.messages.append(msg)
        calls = [{"id": c["id"], "name": c["function"]["name"], "input": _args(c["function"]["arguments"])}
                 for c in msg.get("tool_calls") or []]
        u = body.get("usage", {})
        finish = body["choices"][0].get("finish_reason", "end_turn")
        return Turn(model=body.get("model") or self.model, text=msg.get("content") or "", tool_calls=calls,
                    stop="max_tokens" if finish == "length" else "tool_use" if calls else finish,
                    usage={"in": u.get("prompt_tokens", 0), "out": u.get("completion_tokens", 0)})


class ReplaySession:
    def __init__(self, queue):
        self.queue = queue

    def send(self, user_text=None, tool_results=None):
        return Turn(**self.queue.pop(0)) if self.queue else Turn(text="(cassette exhausted)")


class Recorder:
    def __init__(self, inner, path, agent):
        self.inner, self.path, self.agent = inner, path, agent

    def send(self, **kw):
        t = self.inner.send(**kw)
        with open(self.path, "a") as f:
            f.write(json.dumps({"agent": self.agent, "turn": asdict(t)}) + "\n")
        return t


class LLM:
    def __init__(self, provider=None, model=None, cassette=None, http=None):
        self.provider = provider or os.environ.get("AGENTOS_PROVIDER", "anthropic")
        self.model = model or os.environ.get("AGENTOS_MODEL") or DEFAULT_MODEL.get(self.provider, "")
        self.record = os.environ.get("AGENTOS_RECORD")
        p = self.provider
        if p == "replay":
            self.queues = {}
            for line in open(cassette or os.environ["AGENTOS_CASSETTE"]):
                r = json.loads(line)
                self.queues.setdefault(r["agent"], []).append(r["turn"])
        elif p == "openai_compat":
            import httpx
            self.client = http or httpx.Client(base_url=os.environ["OPENAI_COMPAT_BASE_URL"], timeout=600,
                                               headers={"Authorization": f"Bearer {os.environ.get('OPENAI_COMPAT_API_KEY', '')}"})
        elif p == "gemini":
            import httpx
            key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
            self.client = http or httpx.Client(base_url=os.environ.get("GEMINI_BASE_URL", GEMINI_OPENAI_BASE),
                                               timeout=600, headers={"Authorization": f"Bearer {key}"})
        else:
            import anthropic
            self.client = {
                "anthropic": lambda: anthropic.Anthropic(),
                "bedrock": lambda: anthropic.AnthropicBedrockMantle(aws_region=os.environ["AWS_REGION"]),
                "vertex": lambda: anthropic.AnthropicVertex(project_id=os.environ["VERTEX_PROJECT_ID"],
                                                            region=os.environ.get("VERTEX_REGION", "global")),
                "foundry": lambda: anthropic.AnthropicFoundry(resource=os.environ["FOUNDRY_RESOURCE"]),
            }[p]()

    def session(self, agent, system, tools, effort="medium"):
        if self.provider == "replay":
            return ReplaySession(self.queues.get(agent, []))
        if self.provider in ("openai_compat", "gemini"):
            s = OpenAICompatSession(self.client, self.model, system, tools, effort)
        else:
            s = AnthropicSession(self.client, self.model, system, tools, effort, self.provider == "anthropic")
        return Recorder(s, self.record, agent) if self.record else s
