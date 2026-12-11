"""Provider adapters: message/tool translation and reply parsing, with fake SDK clients."""
import json
from types import SimpleNamespace as NS

from src.agents.llm import (
    AnthropicProvider, GeminiProvider, OpenAIProvider, Reply, ToolCall, ToolSpec, assistant_message,
    make_provider, tool_message, to_anthropic_messages, to_openai_messages,
)

TOOL = ToolSpec("get_x", "x", {"type": "object", "properties": {"k": {"type": "string"}}})
CALL = ToolCall("get_x", {"k": "v"}, id="call_1")
CONVO = [{"role": "user", "content": "hi"},
         assistant_message(Reply("checking", [CALL])),
         tool_message(CALL, {"value": 3})]


def test_openai_translation_and_parsing():
    msgs = to_openai_messages("sys", CONVO)
    assert msgs[0] == {"role": "system", "content": "sys"}
    assert msgs[2]["tool_calls"][0]["function"] == {"name": "get_x", "arguments": '{"k": "v"}'}
    assert msgs[3] == {"role": "tool", "tool_call_id": "call_1", "content": '{"value": 3}'}

    captured = {}

    def create(**kw):
        captured.update(kw)
        tc = NS(id="c9", function=NS(name="get_x", arguments='{"k": "w"}'))
        return NS(choices=[NS(message=NS(content="ok", tool_calls=[tc]))])

    p = OpenAIProvider("gpt-x", client=NS(chat=NS(completions=NS(create=create))))
    r = p.complete("sys", CONVO, [TOOL])
    assert captured["tools"][0]["function"]["name"] == "get_x" and captured["model"] == "gpt-x"
    assert r.text == "ok" and r.tool_calls[0].args == {"k": "w"} and r.tool_calls[0].id == "c9"


def test_anthropic_translation_groups_tool_results():
    two = CONVO[:2] + [tool_message(CALL, 1), tool_message(ToolCall("get_x", {}, id="call_2"), 2)]
    msgs = to_anthropic_messages(two)
    assert msgs[1]["content"][1] == {"type": "tool_use", "id": "call_1", "name": "get_x", "input": {"k": "v"}}
    assert msgs[2]["role"] == "user" and [b["tool_use_id"] for b in msgs[2]["content"]] == ["call_1", "call_2"]

    def create(**kw):
        assert kw["system"] == "sys" and kw["tools"][0]["input_schema"]["type"] == "object"
        return NS(content=[NS(type="text", text="done"), NS(type="tool_use", id="tu1", name="get_x", input={"k": "z"})])

    r = AnthropicProvider("claude-x", client=NS(messages=NS(create=create))).complete("sys", CONVO, [TOOL])
    assert r.text == "done" and r.tool_calls[0].id == "tu1" and r.tool_calls[0].args == {"k": "z"}


def test_gemini_translation_and_raw_replay():
    from google.genai import types as T
    captured = {}

    def generate_content(model, contents, config):
        captured.update(model=model, contents=contents, config=config)
        content = T.Content(role="model", parts=[T.Part(text="thinking", thought=True), T.Part(text="answer"),
                                                 T.Part(function_call=T.FunctionCall(name="get_x", args={"k": "q"}, id="g1"))])
        return NS(candidates=[NS(content=content)])

    p = GeminiProvider("gemini-x", client=NS(models=NS(generate_content=generate_content)))
    r = p.complete("sys", CONVO, [TOOL])
    assert r.text == "answer"                              # thought parts are not shown
    assert r.tool_calls[0].name == "get_x" and r.tool_calls[0].id == "g1"
    decl = captured["config"].tools[0].function_declarations[0]
    assert decl.name == "get_x" and decl.parameters_json_schema["type"] == "object"
    assert captured["config"].system_instruction == "sys"
    roles = [c.role for c in captured["contents"]]
    assert roles == ["user", "model", "user"]
    assert captured["contents"][2].parts[0].function_response.id == "call_1"
    # a raw assistant message is replayed unchanged (keeps thought signatures)
    convo2 = [CONVO[0], assistant_message(r), tool_message(r.tool_calls[0], {"ok": True})]
    p.complete("sys", convo2, [TOOL])
    assert captured["contents"][1] is r.raw


def test_make_provider_without_key_returns_none(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: None)
    assert make_provider({"provider": "anthropic"}) is None
    p = make_provider({"provider": "ollama", "model_name": "qwen3:8b", "base_url": "http://localhost:11434/v1"})
    assert isinstance(p, OpenAIProvider) and p.model == "qwen3:8b"


def test_transient_errors_are_retried():
    calls = []

    def create(**kw):
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("503 UNAVAILABLE: high demand")
        return NS(choices=[NS(message=NS(content="ok", tool_calls=None))])

    p = OpenAIProvider("m", client=NS(chat=NS(completions=NS(create=create))))
    p.backoff = 0
    assert p.complete("s", [{"role": "user", "content": "x"}]).text == "ok" and len(calls) == 3

    def bad(**kw):
        raise ValueError("invalid schema")
    p2 = OpenAIProvider("m", client=NS(chat=NS(completions=NS(create=bad))))
    p2.backoff = 0
    try:
        p2.complete("s", [])
        assert False
    except ValueError:
        pass
