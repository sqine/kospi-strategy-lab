"""
LLM providers behind one small interface, so the chat agents work with Gemini,
OpenAI, Claude or a local/OpenAI-compatible server (Ollama, LM Studio, vLLM).

Conversation format (provider-neutral):
    {"role": "user", "content": str}
    {"role": "assistant", "content": str, "tool_calls": [ToolCall], "raw": <provider message>}
    {"role": "tool", "tool_call_id": str, "name": str, "content": dict}
`raw` keeps the provider's own assistant message so it can be replayed exactly
(Gemini 3 models require their thought signatures to be sent back).

Configuration (data/config/ai_config.json):
    {"provider": "gemini" | "openai" | "anthropic" | "ollama", "model_name": "...", "base_url": "..."}
Keys come from the environment / .env:
    GOOGLE_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY  (ollama needs none)
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

PROVIDERS = {
    "gemini": {"label": "Google Gemini", "env": "GOOGLE_API_KEY", "default_model": "gemini-3.1-flash-lite-preview",
               "models": ["gemini-3.1-flash-lite-preview", "gemini-3.1-pro-preview"]},
    "openai": {"label": "OpenAI", "env": "OPENAI_API_KEY", "default_model": "gpt-5-mini",
               "models": ["gpt-5-mini", "gpt-5", "gpt-4.1-mini"]},
    "anthropic": {"label": "Anthropic Claude", "env": "ANTHROPIC_API_KEY", "default_model": "claude-sonnet-5-5",
                  "models": ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"]},
    "ollama": {"label": "Ollama / OpenAI 호환 (로컬)", "env": None, "default_model": "qwen3:8b",
               "models": ["qwen3:8b", "llama3.1:8b", "gemma3:12b"], "base_url": "http://localhost:11434/v1"},
}


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: Dict[str, Any]          # JSON Schema object


@dataclass
class ToolCall:
    name: str
    args: Dict[str, Any]
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:12])


@dataclass
class Reply:
    text: str
    tool_calls: List[ToolCall]
    raw: Any = None                      # provider-specific assistant message, replayed as-is


def assistant_message(reply: Reply) -> Dict[str, Any]:
    return {"role": "assistant", "content": reply.text, "tool_calls": reply.tool_calls, "raw": reply.raw}


def tool_message(call: ToolCall, result: Any) -> Dict[str, Any]:
    return {"role": "tool", "tool_call_id": call.id, "name": call.name, "content": result}


def _json(x) -> str:
    return x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, default=str)


TRANSIENT_MARKERS = ("429", "500", "502", "503", "504", "unavailable", "overloaded", "rate limit",
                     "resource_exhausted", "timeout", "timed out", "high demand")


def is_transient(err: Exception) -> bool:
    status = getattr(err, "status_code", None) or getattr(err, "code", None)
    if isinstance(status, int) and (status == 429 or status >= 500):
        return True
    msg = str(err).lower()
    return any(m in msg for m in TRANSIENT_MARKERS)


class LLMProvider:
    name = "base"
    retries = 3              # extra attempts on temporary errors (rate limit, overload, 5xx)
    backoff = 2.0            # seconds, doubled each attempt

    def __init__(self, model: str):
        self.model = model

    def complete(self, system: str, messages: List[Dict], tools: Optional[List[ToolSpec]] = None) -> Reply:
        import time
        for attempt in range(self.retries + 1):
            try:
                return self._complete(system, messages, tools)
            except Exception as e:
                if attempt == self.retries or not is_transient(e):
                    raise
                time.sleep(self.backoff * (2 ** attempt))

    def _complete(self, system, messages, tools=None) -> Reply:
        raise NotImplementedError


# ─── OpenAI (and OpenAI-compatible servers such as Ollama) ──────────────────

def to_openai_messages(system: str, messages: List[Dict]) -> List[Dict]:
    out = [{"role": "system", "content": system}] if system else []
    for m in messages:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant":
            msg = {"role": "assistant", "content": m.get("content") or None}
            if m.get("tool_calls"):
                msg["tool_calls"] = [{"id": c.id, "type": "function",
                                      "function": {"name": c.name, "arguments": _json(c.args)}} for c in m["tool_calls"]]
            out.append(msg)
        elif m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": _json(m["content"])})
    return out


def to_openai_tools(tools: Optional[List[ToolSpec]]):
    return [{"type": "function", "function": {"name": t.name, "description": t.description,
                                              "parameters": t.parameters}} for t in tools or []]


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, model: str, api_key: Optional[str] = None, base_url: Optional[str] = None, client=None):
        super().__init__(model)
        if client is None:
            from openai import OpenAI
            client = OpenAI(api_key=api_key, base_url=base_url)
        self.client = client

    def _complete(self, system, messages, tools=None) -> Reply:
        kw = {"model": self.model, "messages": to_openai_messages(system, messages)}
        if tools:
            kw["tools"] = to_openai_tools(tools)
        msg = self.client.chat.completions.create(**kw).choices[0].message
        calls = []
        for c in msg.tool_calls or []:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_raw_arguments": c.function.arguments}
            calls.append(ToolCall(name=c.function.name, args=args, id=c.id))
        return Reply(text=(msg.content or "").strip(), tool_calls=calls)


# ─── Anthropic Claude ────────────────────────────────────────────────────────

def to_anthropic_messages(messages: List[Dict]) -> List[Dict]:
    out: List[Dict] = []
    for m in messages:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "assistant":
            blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
            blocks += [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.args} for c in m.get("tool_calls") or []]
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
        elif m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": _json(m["content"])}
            # results for one assistant turn go together in a single user message
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) \
                    and out[-1]["content"] and out[-1]["content"][0].get("type") == "tool_result":
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
    return out


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, model: str, api_key: Optional[str] = None, client=None, max_tokens: int = 4096):
        super().__init__(model)
        if client is None:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
        self.client = client
        self.max_tokens = max_tokens

    def _complete(self, system, messages, tools=None) -> Reply:
        kw = {"model": self.model, "max_tokens": self.max_tokens, "system": system,
              "messages": to_anthropic_messages(messages)}
        if tools:
            kw["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]
        resp = self.client.messages.create(**kw)
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
        calls = [ToolCall(name=b.name, args=dict(b.input or {}), id=b.id)
                 for b in resp.content if getattr(b, "type", "") == "tool_use"]
        return Reply(text=text, tool_calls=calls)


# ─── Google Gemini (google-genai SDK) ───────────────────────────────────────

class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, model: str, api_key: Optional[str] = None, client=None):
        super().__init__(model)
        from google.genai import types
        self.types = types
        if client is None:
            from google import genai
            client = genai.Client(api_key=api_key)
        self.client = client

    def to_contents(self, messages: List[Dict]) -> list:
        T = self.types
        out = []
        for m in messages:
            if m["role"] == "user":
                out.append(T.Content(role="user", parts=[T.Part(text=m["content"])]))
            elif m["role"] == "assistant":
                if m.get("raw") is not None:          # replay exactly (keeps thought signatures)
                    out.append(m["raw"])
                    continue
                parts = [T.Part(text=m["content"])] if m.get("content") else []
                parts += [T.Part(function_call=T.FunctionCall(name=c.name, args=c.args, id=c.id))
                          for c in m.get("tool_calls") or []]
                out.append(T.Content(role="model", parts=parts))
            elif m["role"] == "tool":
                part = T.Part(function_response=T.FunctionResponse(
                    name=m["name"], id=m["tool_call_id"],
                    response={"result": m["content"]} if not isinstance(m["content"], dict) else m["content"]))
                if out and out[-1].role == "user" and out[-1].parts and out[-1].parts[0].function_response:
                    out[-1].parts.append(part)
                else:
                    out.append(T.Content(role="user", parts=[part]))
        return out

    def _complete(self, system, messages, tools=None) -> Reply:
        T = self.types
        config = T.GenerateContentConfig(
            system_instruction=system or None,
            tools=[T.Tool(function_declarations=[T.FunctionDeclaration(
                name=t.name, description=t.description, parameters_json_schema=t.parameters) for t in tools])]
            if tools else None,
            automatic_function_calling=T.AutomaticFunctionCallingConfig(disable=True) if tools else None,
        )
        resp = self.client.models.generate_content(model=self.model, contents=self.to_contents(messages), config=config)
        cand = resp.candidates[0]
        parts = list(cand.content.parts or []) if cand.content else []
        text = "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False)).strip()
        calls = [ToolCall(name=p.function_call.name, args=dict(p.function_call.args or {}),
                          id=p.function_call.id or ("call_" + uuid.uuid4().hex[:12]))
                 for p in parts if getattr(p, "function_call", None)]
        return Reply(text=text, tool_calls=calls, raw=cand.content)


# ─── factory ─────────────────────────────────────────────────────────────────

def make_provider(config: Optional[Dict[str, Any]] = None) -> Optional[LLMProvider]:
    """Build the configured provider, or None when its API key is missing."""
    from dotenv import load_dotenv
    load_dotenv()
    config = config or {}
    name = config.get("provider", "gemini")
    meta = PROVIDERS.get(name)
    if meta is None:
        raise ValueError(f"알 수 없는 provider: {name}")
    model = config.get("model_name") or meta["default_model"]
    if name == "gemini" and model.startswith("models/"):
        model = model[len("models/"):]
    key = os.getenv(meta["env"]) if meta["env"] else None
    if meta["env"] and not key:
        return None
    if name == "gemini":
        return GeminiProvider(model, api_key=key)
    if name == "openai":
        return OpenAIProvider(model, api_key=key, base_url=config.get("base_url") or None)
    if name == "anthropic":
        return AnthropicProvider(model, api_key=key)
    return OpenAIProvider(model, api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
                          base_url=config.get("base_url") or meta["base_url"])


def provider_status(config: Optional[Dict[str, Any]] = None) -> str:
    """One-line status for the settings page."""
    config = config or {}
    meta = PROVIDERS.get(config.get("provider", "gemini"), {})
    env = meta.get("env")
    if env is None:
        return f"키가 필요 없습니다. 서버 주소: {config.get('base_url') or meta.get('base_url')}"
    from dotenv import load_dotenv
    load_dotenv()
    return f"{env} {'설정됨' if os.getenv(env) else '없음 (.env에 추가하세요)'}"
