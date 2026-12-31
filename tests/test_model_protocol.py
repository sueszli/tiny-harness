import copy
import itertools
import json
import re
from typing import Any, ClassVar, Self

import pytest

from tiny_harness.llms.model import Model, Reply


def env(*calls: tuple[str, str], content: str = "") -> str:
    return json.dumps({"content": content, "calls": [{"name": name, "arguments": arguments} for name, arguments in calls]})


class Const:
    SCHEMA: ClassVar[dict[str, Any]] = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
    TOOL_SPEC: ClassVar[dict[str, object]] = {"type": "function", "function": {"name": "t"}}
    ENVELOPE = json.dumps({"content": "x", "calls": [{"name": "read", "arguments": json.dumps({"path": "a"})}]})
    EMPTY = json.dumps({"content": "", "calls": []})
    PLAIN = Model.plain_prefix.removesuffix("\n\n")
    BAD_CALL = "error: bad tool call format. none ran"
    GRAMMAR_PREFIX = "error: reply violates response grammar: "
    MESSAGES = (None, [{"role": "user", "content": "hi"}])
    TOOLS = (None, [], [TOOL_SPEC])
    GRAMMARS = (None, SCHEMA)
    REQUESTS = (None, [])
    USER: ClassVar[dict[str, str]] = {"role": "user", "content": "q"}
    TOOL: ClassVar[dict[str, str]] = {"role": "tool", "content": "r"}
    METER_CASES = (pytest.param([USER], None, id="no-assistant"), pytest.param([USER, {"role": "assistant", "content": "a"}, TOOL], None, id="assistant-without-tokens"), pytest.param([USER, {"role": "assistant", "content": "a", "tokens": 0}, TOOL], 0, id="zero-tokens-still-metered"), pytest.param([USER, {"role": "assistant", "content": "a", "tokens": 5}, TOOL, {"role": "assistant", "content": "b", "tokens": 9}, TOOL], 9, id="latest-assistant-wins"), pytest.param([USER, {"role": "assistant", "content": "a", "tokens": 5}, TOOL, {"role": "assistant", "content": "b"}, TOOL], None, id="latest-assistant-without-tokens-wins"))
    ARGS = json.dumps({"path": "a"})
    GOOD: ClassVar[list[tuple[str, dict[str, object]]]] = [("write", {"path": "a"})]
    TWO: ClassVar[list[tuple[str, dict[str, object]]]] = [("a", {}), ("b", {"x": 1})]
    ENVELOPES = (("empty-batch", env(), [], []), ("one-call", env(("write", ARGS), content="hi"), GOOD, GOOD), ("two-calls-in-order", env(("a", "{}"), ("b", json.dumps({"x": 1}))), TWO, TWO), ("empty-name", env(("", "{}")), [("", {})], None), ("extra-call-key", json.dumps({"content": "", "calls": [{"name": "w", "arguments": "{}", "extra": 1}]}), [("w", {})], None), ("extra-top-key", json.dumps({"content": "", "calls": [], "extra": 1}), [], None), ("numeric-content", '{"content": 1, "calls": []}', [], None), ("missing-content", '{"calls": []}', [], None), ("bad-arguments-json", env(("w", "{bad")), None, None), ("list-arguments", env(("w", "[1]")), None, None), ("object-arguments", json.dumps({"content": "", "calls": [{"name": "w", "arguments": {}}]}), None, None), ("numeric-name", json.dumps({"content": "", "calls": [{"name": 1, "arguments": "{}"}]}), None, None), ("missing-calls", '{"content": ""}', None, None), ("string-calls", '{"content": "", "calls": "write"}', None, None), ("top-level-list", "[]", None, None), ("empty-text", "", None, None), ("prose-around-json", "Here you go: " + env(), None, None), ("one-bad-call-poisons-the-batch", env(("a", "{}"), ("b", "{bad")), None, None))

    def __new__(cls) -> None:
        pass


class Probe(Model, abstract=True):
    def __new__(cls, *, content: str = "", fail: str | None = None) -> Self:
        instance = object.__new__(cls)
        requests: list[tuple[str, int, list[dict[str, Any]], dict[str, Any]]] = []
        record = lambda instructions, tokens, metered, response_grammar: (requests.append((instructions, tokens, metered, response_grammar)), (Reply(content=content), fail))[1]
        instance.__dict__.update({"content": content, "fail": fail, "requests": requests, "max_prompt_tokens": 1000, "_request": record})
        return instance


class NoSchemaProbe(Probe, abstract=True):
    _supports_schema = False

    def __new__(cls, *, content: str = "", fail: str | None = None) -> Self:
        return Probe.__new__(cls, content=content, fail=fail)


class StrictProbe(Probe, abstract=True):
    _strict_calls = True

    def __new__(cls, *, content: str = "", fail: str | None = None) -> Self:
        return Probe.__new__(cls, content=content, fail=fail)


class Modes(Model, abstract=True):
    def __new__(cls) -> Self:
        instance = object.__new__(cls)
        calls: list[str] = []
        complete_text = lambda _messages: (calls.append("text"), "text")[1]
        respond = lambda _messages, _tools, *, response_grammar=None: (calls.append("respond" if response_grammar is None else "respond-grammar"), (Reply(content='{"ok": true}'), None))[1]
        instance.__dict__.update({"calls": calls, "max_prompt_tokens": 1000, "_complete_text": complete_text, "_respond": respond})
        return instance


def expected_mode(messages: object, tools: object, grammar: object, requests: object) -> str:
    if requests is not None:
        return "requests must be used alone" if (messages is not None or tools is not None or grammar is not None) else "sample"
    if messages is None:
        return "messages are required"
    if tools is None:
        return "response_grammar requires a tools list" if grammar is not None else "text"
    if grammar is not None and tools:
        return "response_grammar cannot be used with tools"
    return "respond"


@pytest.mark.parametrize("combo", list(itertools.product(range(2), range(3), range(2), range(2))), ids=lambda combo: "m{}t{}g{}r{}".format(*combo))
def test_every_argument_combination_takes_exactly_one_path(combo: tuple[int, int, int, int]) -> None:
    messages, tools, grammar, requests = Const.MESSAGES[combo[0]], Const.TOOLS[combo[1]], Const.GRAMMARS[combo[2]], Const.REQUESTS[combo[3]]
    before = copy.deepcopy(messages)
    model = Modes()
    want = expected_mode(messages, tools, grammar, requests)
    if want in ("requests must be used alone", "messages are required", "response_grammar requires a tools list", "response_grammar cannot be used with tools"):
        with pytest.raises(AssertionError, match=re.escape(want)):
            model(messages, tools, response_grammar=grammar, requests=requests)
        assert model.calls == []
    else:
        result = model(messages, tools, response_grammar=grammar, requests=requests)
        if want == "text":
            assert result == "text" and model.calls == ["text"]
        elif want == "sample":
            assert result == [] and model.calls == []
        else:
            reply, error = result
            assert error is None and reply.content == '{"ok": true}'
            assert model.calls == ["respond-grammar" if grammar is not None else "respond"]
    assert messages == before


@pytest.mark.parametrize(("messages", "used"), Const.METER_CASES)
def test_the_footer_uses_the_latest_assistant_turn(messages: list[dict[str, Any]], used: int | None) -> None:
    before = copy.deepcopy(messages)
    probe = Probe(content=Const.EMPTY)
    assert probe(messages, [])[1] is None
    ((_, _, metered, _),) = probe.requests
    expected = before if used is None else [*before[:-1], {**before[-1], "content": f"{before[-1]['content']}\n\ncontext: {used} of 1000 tokens"}]
    assert metered == expected and messages == before


def conversation() -> list[dict[str, Any]]:
    return [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a", "reasoning": "r", "tokens": 9, "images": (("l", b"x"),)}, {"role": "tool", "content": "t"}]


def test_the_chat_prompt_strips_replay_metadata_and_keeps_it_for_the_request() -> None:
    messages = conversation()
    probe = Probe(content=Const.ENVELOPE)
    reply, error = probe(messages, [Const.TOOL_SPEC])
    assert error is None and reply.calls == [("read", {"path": "a"})]
    assert messages == conversation()
    ((instructions, tokens, metered, schema),) = probe.requests
    prompt, separator, payload = instructions.partition("\n\n")
    assert separator == "\n\n" and "Reply as the assistant to the last message" in prompt and "JSON schema" not in prompt
    assert json.loads(payload) == {"tools": [Const.TOOL_SPEC], "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}, {"role": "tool", "content": "t\n\ncontext: 9 of 1000 tokens"}]}
    assert tokens == len(instructions.encode()) // 3
    assert metered[:3] == conversation()[:3] and metered[3] == {"role": "tool", "content": "t\n\ncontext: 9 of 1000 tokens"}
    assert schema["required"] == ["content", "calls"] and set(schema["properties"]) == {"content", "calls"} and schema["additionalProperties"] is False


def test_a_model_without_schema_support_gets_the_schema_in_the_prompt() -> None:
    probe = NoSchemaProbe(content=Const.ENVELOPE)
    assert probe(conversation(), [Const.TOOL_SPEC])[1] is None
    ((instructions, _, _, schema),) = probe.requests
    prompt = instructions.partition("\n\n")[0]
    assert prompt.endswith("Return only raw JSON matching this schema.\nJSON schema: " + json.dumps(schema))


def test_grammar_mode_sends_only_the_history_and_strips_the_reply() -> None:
    messages = conversation()[1:]
    probe = Probe(content='  {"ok": true}  ')
    reply, error = probe(messages, [], response_grammar=Const.SCHEMA)
    assert error is None and reply.content == '{"ok": true}' and reply.calls == []
    history = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}, {"role": "tool", "content": "t\n\ncontext: 9 of 1000 tokens"}]
    ((instructions, _, _, schema),) = probe.requests
    assert instructions == f"{Const.PLAIN} Return only raw JSON matching the required schema.\n\n{json.dumps(history)}" and schema == Const.SCHEMA


def test_grammar_mode_without_schema_support_puts_the_schema_in_the_prompt() -> None:
    probe = NoSchemaProbe(content='{"ok": true}')
    assert probe([Const.USER], [], response_grammar=Const.SCHEMA)[1] is None
    ((instructions, _, _, _),) = probe.requests
    assert instructions == f"{Const.PLAIN} Return only raw JSON matching this schema.\nJSON schema: {json.dumps(Const.SCHEMA)}\n\n{json.dumps([Const.USER])}"


@pytest.mark.parametrize(("content", "kind", "detail"), [pytest.param("not json", "malformed", "invalid json", id="malformed"), pytest.param('{"ok": 1}', "schema", None, id="wrong-type"), pytest.param("{}", "schema", None, id="missing-key"), pytest.param('{"ok": true, "x": 1}', "schema", None, id="extra-key")])
def test_grammar_violations_are_typed_and_keep_the_reply(content: str, kind: str, detail: str | None) -> None:
    reply, error = Probe(content=content)([Const.USER], [], response_grammar=Const.SCHEMA)
    assert reply.error == kind and error is not None and error.startswith(Const.GRAMMAR_PREFIX)
    assert (detail in error) if detail else ("invalid json" not in error)


@pytest.mark.parametrize("grammar", [None, Const.SCHEMA], ids=["chat", "grammar"])
def test_a_request_error_passes_through_unvalidated(grammar: dict[str, Any] | None) -> None:
    reply, error = Probe(content="  junk ", fail="error: backend down")([Const.USER], [], response_grammar=grammar)
    assert error == "error: backend down" and reply.content == "  junk " and reply.error is None and reply.calls == []


@pytest.mark.parametrize("strict", [False, True], ids=["lenient", "strict"])
@pytest.mark.parametrize("envelope", Const.ENVELOPES, ids=[row[0] for row in Const.ENVELOPES])
def test_call_parsing_publishes_the_whole_batch_or_nothing(strict: bool, envelope: tuple[str, str, list[tuple[str, dict[str, object]]] | None, list[tuple[str, dict[str, object]]] | None]) -> None:
    _name, content, lenient, strict_calls = envelope
    probe = (StrictProbe if strict else Probe)(content=content)
    reply, error = probe([Const.USER], [])
    expected = strict_calls if strict else lenient
    if expected is None:
        assert error == Const.BAD_CALL and reply.calls == []
    else:
        assert error is None and reply.calls == expected


@pytest.mark.parametrize(("content", "expected"), [pytest.param('{"content": " x ", "calls": []}', "x", id="envelope-unwrapped"), pytest.param('  {"content": "x", "calls": []}\n', "x", id="envelope-whitespace"), pytest.param('{"content": "  ", "calls": []}', "", id="blank-envelope"), pytest.param('{"content": "x", "calls": [], "extra": 1}', "", id="extra-key-hides-the-text"), pytest.param('{"content": 1, "calls": []}', "", id="numeric-content"), pytest.param('{"content": "x"}', "", id="content-only"), pytest.param('{"calls": []}', "", id="calls-only"), pytest.param('{"content": "x", "calls": [{"name": "a", "arguments": "{}"}]}', "", id="envelope-with-calls"), pytest.param('["a"]', '["a"]', id="list"), pytest.param("5", "5", id="number"), pytest.param("null", "null", id="null"), pytest.param('"s"', '"s"', id="string"), pytest.param("{}", "{}", id="empty-object"), pytest.param('{"other": 1}', '{"other": 1}', id="unrelated-object"), pytest.param("plain prose", "plain prose", id="prose"), pytest.param("  padded \n", "padded", id="padded-prose"), pytest.param("", "", id="empty"), pytest.param("[" * 100000, "", id="deep-nesting")])
def test_reply_text_unwraps_only_a_bare_content_envelope(content: str, expected: str) -> None:
    assert str(Reply(content=content)) == expected
