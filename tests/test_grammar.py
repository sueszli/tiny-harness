import json
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from anyio.from_thread import start_blocking_portal
from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams

from tests.test_harness import fake_cli, load_tokenizer, mock_openai, openai_payload
from tiny_harness.llms import vllm
from tiny_harness.llms.antigravity import Antigravity
from tiny_harness.llms.claude import Claude
from tiny_harness.llms.codex import Codex
from tiny_harness.llms.model import HarnessWrapper, Reply
from tiny_harness.llms.pi import Pi
from tiny_harness.llms.vllm import Qwen9B
from tiny_harness.tools.write import Write


class _C:
    VERDICT_SCHEMA: ClassVar[dict[str, Any]] = {"type": "object", "properties": {"verdict": {"enum": ["confirmed", "disputed"]}, "score": {"type": "integer", "minimum": 0, "maximum": 10}}, "required": ["verdict", "score"], "additionalProperties": False}
    CLI_PROVIDERS: tuple[type[HarnessWrapper], ...] = (Claude, Codex, Antigravity, Pi)
    QWEN9B_REPO = "RedHatAI/Qwen3.5-9B-quantized.w8a8"
    QWEN9B_REV = "4257ccf0e5c6f87246fd96ea2e4fb16817101558"
    QWEN27B_REPO = "Qwen/Qwen3.8-27B"
    QWEN27B_REV = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"

    def __new__(cls) -> None:
        return None


async def _recording_generate(state: SimpleNamespace, hooks: tuple[Callable[[SamplingParams], None], Callable[[], str]], prompt: dict[str, list[int]], params: SamplingParams) -> AsyncIterator[SimpleNamespace]:
    on_param, pop_reply = hooks
    on_param(params)
    yield SimpleNamespace(prompt_token_ids=prompt["prompt_token_ids"], outputs=[SimpleNamespace(text=pop_reply(), token_ids=[0], finish_reason=state.finish)])


def _recording_engine(replies: list[str]) -> SimpleNamespace:
    queue = list(replies)
    params_seen: list[SamplingParams] = []
    engine = SimpleNamespace(replies=queue, tokenizer=load_tokenizer(_C.QWEN27B_REPO, revision=_C.QWEN27B_REV), params=params_seen, finish="stop")
    engine.get_tokenizer = lambda: engine.tokenizer
    engine.generate = lambda prompt, params, _request_id: _recording_generate(engine, (params_seen.append, lambda: queue.pop(0)), prompt, params)
    return engine


@contextmanager
def _qwen(replies: list[str], room: int = 100000) -> Iterator[tuple[Qwen9B, SimpleNamespace]]:
    model = Qwen9B.__new__(Qwen9B)
    engine = _recording_engine(replies)
    model.engine, model.token_budget, model.max_prompt_tokens, model.enable_thinking = engine, 100, room, True
    with start_blocking_portal() as model.portal:
        yield model, engine


@pytest.mark.parametrize(("schema", "good", "bad"), [({"type": "null"}, ["null"], ["false", "0", '""']), ({"type": "boolean"}, ["true", "false"], ["1", "0", '"true"']), ({"type": "integer", "minimum": 1, "maximum": 5, "exclusiveMinimum": 0, "exclusiveMaximum": 6, "multipleOf": 2}, ["2", "4"], ["true", "false", "1", "3", "6", "2.5"]), ({"type": "number", "multipleOf": 0.5}, ["1.5", "1"], ["true", "1.25", "NaN", "Infinity", "-Infinity", "1e500", "-1e500"]), ({"type": "number", "multipleOf": 0.1}, ["1e100"], ["1e500"]), ({"type": "string", "minLength": 2, "maxLength": 4, "pattern": "^[a-z]+$"}, ['"ab"', '"abcd"'], ['"a"', '"abcde"', '"A1"', "12"]), ({"type": ["string", "null"]}, ['"ok"', "null"], ["1", "false"]), ({"enum": [1, "a", False]}, ["1", '"a"', "false"], ["true", "0", '"b"']), ({"const": False}, ["false"], ["0", "true"]), ({"type": "array", "prefixItems": [{"type": "integer"}], "items": {"type": "string"}, "minItems": 1, "maxItems": 3, "uniqueItems": True}, ["[1]", '[1, "a", "b"]'], ["[]", '[1, "a", "b", "c"]', '[1, "a", "a"]', '["x"]', "[1, 2]"]), ({"type": "array", "uniqueItems": True}, ["[1, true]", '[{"a": 1}, {"a": 2}]'], ['[{"a": 1}, {"a": 1}]', "[1, 1]"]), ({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": {"type": "string"}, "minProperties": 1, "maxProperties": 2}, ['{"a": 1}', '{"a": 1, "b": "x"}'], ["{}", '{"b": "x"}', '{"a": 1, "b": 2}', '{"a": 1, "b": "x", "c": "y"}', '{"a": 1, "a": 2}']), ({"type": "object", "patternProperties": {"^x_": {"type": "integer"}}, "additionalProperties": False}, ['{"x_1": 2}'], ['{"x_1": "bad"}', '{"y": 1}']), ({"anyOf": [{"type": "integer"}, {"type": "string"}]}, ["1", '"x"'], ["true", "null"]), ({"oneOf": [{"type": "integer", "minimum": 0}, {"type": "integer", "maximum": 10}]}, ["-1", "11"], ["5", '"x"']), ({"allOf": [{"type": "integer"}, {"minimum": 5}]}, ["5"], ["4", '"5"']), ({"not": {"type": "null"}}, ["1", '"a"'], ["null"]), ({"$defs": {"node": {"type": "object", "properties": {"val": {"type": "integer"}, "next": {"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}}, "required": ["val", "next"], "additionalProperties": False}}, "$ref": "#/$defs/node"}, ['{"val": 1, "next": {"val": 2, "next": null}}'], ['{"val": 1, "next": {"val": "bad", "next": null}}']), ({"definitions": {"tag": {"type": "string"}}, "type": "object", "properties": {"t": {"$ref": "#/definitions/tag"}}, "required": ["t"], "additionalProperties": False}, ['{"t": "ok"}'], ['{"t": 1}']), ({}, ["{}", "[]", '"hi"', "1", "true", "null"], ["not json", "NaN", "1e500", "[Infinity]", '{"x": {"a": 1, "a": 2}}', "", '{"a": 1, "a": 2}', "[" * 10000 + "]" * 10000]), ({"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "integer"}, ["1"], ['"1"']), ({"$schema": "https://json-schema.org/draft/2020-12/schema#", "type": "integer"}, ["1"], ['"1"'])])
def test_local_schema_validation(monkeypatch: pytest.MonkeyPatch, schema: dict[str, Any], good: list[str], bad: list[str]) -> None:
    model, _ = mock_openai(monkeypatch, [openai_payload(text=text or " ") for text in good + bad])
    for _ in good:
        reply, err = model([], [], response_grammar=schema)
        assert err is None and reply.error is None
    for _ in bad:
        reply, err = model([], [], response_grammar=schema)
        assert err is not None and reply.error in ("malformed", "schema")


@pytest.mark.parametrize("schema", [{"$ref": "#/$defs/missing"}, {"$ref": "https://example.com/s.json"}, {"$defs": {"loop": {"$ref": "#/$defs/loop"}}, "$ref": "#/$defs/loop"}])
def test_local_schema_ref_errors_fail_offline(monkeypatch: pytest.MonkeyPatch, schema: dict[str, Any]) -> None:
    model, _ = mock_openai(monkeypatch, [openai_payload(text='{"a": 1}')])
    reply, err = model([], [], response_grammar=schema)
    assert err is not None and reply.error == "schema"


def test_deep_schema_recursion_rejected_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    model, requests = mock_openai(monkeypatch, [])
    deep: dict[str, Any] = {"type": "string"}
    for _ in range(150):
        deep = {"not": deep}
    with pytest.raises(AssertionError, match="invalid response grammar:"):
        model([], [], response_grammar=deep)
    assert not requests


@pytest.mark.parametrize("bad_schema", ["not-a-dict", {1: "a"}, {"properties": {1: {"type": "string"}}}, {"type": ("string", "null")}, {"$schema": "http://json-schema.org/draft-07/schema#"}, {"$schema": "https://json-schema.org/draft/2019-09/schema"}, {"type": "bogus"}, {"type": []}, {"type": "string", "pattern": "["}, {"type": "string", "minLength": -1}, {"type": "integer", "minimum": True}, {"type": "number", "multipleOf": 0}, {"type": "object", "required": "a"}, {"type": "object", "properties": 1}, {"default": float("nan")}])
def test_invalid_schema_rejected_before_backend_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_schema: Any) -> None:
    cli_model, runs = fake_cli(tmp_path, monkeypatch, Codex, [])
    oa_model, requests = mock_openai(monkeypatch, [])
    with _qwen([]) as (vllm_model, engine):
        for model in (cli_model, oa_model, vllm_model):
            with pytest.raises(AssertionError, match="invalid response grammar"):
                model([{"role": "user", "content": "hi"}], [], response_grammar=bad_schema)
        assert runs == [] and requests == [] and engine.params == []


@pytest.mark.parametrize("cls", _C.CLI_PROVIDERS)
def test_simultaneous_grammar_and_tools_rejected_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[HarnessWrapper]) -> None:
    model, runs = fake_cli(tmp_path, monkeypatch, cls, [])
    with pytest.raises(AssertionError, match="response_grammar cannot be used with tools"):
        model([{"role": "user", "content": "hi"}], [Write.spec], response_grammar=_C.VERDICT_SCHEMA)
    assert runs == []


def test_simultaneous_grammar_and_tools_rejected_openai_and_vllm(monkeypatch: pytest.MonkeyPatch) -> None:
    oa_model, requests = mock_openai(monkeypatch, [])
    with _qwen([]) as (vllm_model, engine):
        for model in (oa_model, vllm_model):
            with pytest.raises(AssertionError, match="response_grammar cannot be used with tools"):
                model([{"role": "user", "content": "hi"}], [Write.spec], response_grammar=_C.VERDICT_SCHEMA)
        assert requests == [] and engine.params == []


@pytest.mark.parametrize("cls", _C.CLI_PROVIDERS)
def test_cli_grammar_valid_invalid_empty_and_context_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[HarnessWrapper]) -> None:
    good = json.dumps({"verdict": "confirmed", "score": 7})
    bad_replies = ['{"verdict": "maybe", "score": 7}', '{"verdict": "confirmed", "score": 7, "extra": 1}', "```json\n" + good + "\n```", "not json", '{"verdict": "confirmed", "score": NaN}']
    model, runs = fake_cli(tmp_path, monkeypatch, cls, [good, *bad_replies, "42"])
    reply, err = model([{"role": "user", "content": "check"}], [], response_grammar=_C.VERDICT_SCHEMA)
    assert err is None and reply.content == good and reply.calls == []
    _, instructions, options = runs[0]
    assert "You are the model of a coding harness" not in instructions
    if issubclass(cls, Pi):
        assert options["schema"] is None and f"JSON schema: {json.dumps(_C.VERDICT_SCHEMA)}" in instructions
    else:
        assert options["schema"] == _C.VERDICT_SCHEMA

    for _ in bad_replies:
        bad_reply, bad_err = model([{"role": "user", "content": "check"}], [], response_grammar=_C.VERDICT_SCHEMA)
        assert bad_err is not None and bad_err.startswith("error: reply violates response grammar:") and bad_reply.calls == []

    empty_reply, empty_err = model([{"role": "user", "content": "num"}], [], response_grammar={})
    assert empty_err is None and empty_reply.content == "42" and empty_reply.calls == []

    over_reply, over_err = model([{"role": "user", "content": "x" * 3 * model.max_prompt_tokens}], [], response_grammar=_C.VERDICT_SCHEMA)
    assert over_err == "error: context full. your last reply was dropped. call compact alone" and over_reply.usage["prompt_tokens"] > model.max_prompt_tokens


@pytest.mark.parametrize(("structured_output", "expected", "with_tool"), [(False, "false", False), (0, "0", False), ([], "[]", False), (None, "null", True)])
def test_claude_grammar_handles_falsy_structured_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, structured_output: object, expected: str, with_tool: bool) -> None:
    events: list[dict[str, Any]] = []
    if with_tool:
        events.append({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "StructuredOutput", "input": {}}]}})
    events.append({"type": "result", "is_error": False, "result": "", "structured_output": structured_output, "usage": {"output_tokens": 5}})
    raw = "\n".join(map(json.dumps, events))
    model, _ = fake_cli(tmp_path, monkeypatch, Claude, [raw], raw=True)
    reply, err = model([{"role": "user", "content": "val"}], [], response_grammar={})
    assert err is None and reply.content == expected and reply.calls == []


def test_claude_unstructured_empty_result_with_null_structured_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty_null = json.dumps({"type": "result", "is_error": False, "result": "", "structured_output": None, "usage": {"output_tokens": 0}})
    plain_null = json.dumps({"type": "result", "is_error": False, "result": "plain text", "structured_output": None, "usage": {"output_tokens": 5}})
    model, _ = fake_cli(tmp_path, monkeypatch, Claude, [empty_null, empty_null, plain_null], raw=True)
    assert model([{"role": "user", "content": "hi"}]) == ""
    ambig_reply, ambig_err = model([{"role": "user", "content": "hi"}], [], response_grammar={"type": "null"})
    assert ambig_reply.content == "" and ambig_err is not None and ambig_err.startswith("error: reply violates response grammar:")
    reply, err = model([{"role": "user", "content": "hi"}], [], response_grammar={})
    assert reply.content == "plain text" and err is not None and err.startswith("error: reply violates response grammar:")


def test_openai_grammar_valid_invalid_cutoff_overflow_and_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    good = json.dumps({"verdict": "disputed", "score": 3})
    bad = json.dumps({"verdict": "disputed", "score": "three"})
    cut = openai_payload(text='{"verdict": "dis', status="incomplete", incomplete_reason="max_output_tokens", input_tokens=50, output_tokens=20)
    overflow = (400, {"error": {"message": "too long", "type": "invalid_request_error", "code": "context_length_exceeded"}})
    model, requests = mock_openai(monkeypatch, [openai_payload(text=good), openai_payload(text=bad), cut, overflow])

    reply, err = model([{"role": "user", "content": "check"}], [], response_grammar=_C.VERDICT_SCHEMA)
    assert err is None and reply.content == good and reply.calls == []
    body = requests[0][2]
    assert body["text"] == {"format": {"type": "json_schema", "name": "reply", "schema": _C.VERDICT_SCHEMA, "strict": True}}
    assert "You are the model of a coding harness" not in body["input"]

    bad_reply, bad_err = model([{"role": "user", "content": "check"}], [], response_grammar=_C.VERDICT_SCHEMA)
    assert bad_err is not None and bad_err.startswith("error: reply violates response grammar:") and bad_reply.calls == []

    cut_reply, cut_err = model([{"role": "user", "content": "check"}], [], response_grammar=_C.VERDICT_SCHEMA)
    assert cut_err == "error: reply cut off. think less" and cut_reply.calls == []

    over_reply, over_err = model([{"role": "user", "content": "check"}], [], response_grammar=_C.VERDICT_SCHEMA)
    assert over_err == "error: context full. your last reply was dropped. call compact alone" and over_reply.usage["prompt_tokens"] > model.max_prompt_tokens

    pre_reply, pre_err = model([{"role": "user", "content": "x" * 3 * model.max_prompt_tokens}], [], response_grammar=_C.VERDICT_SCHEMA)
    assert pre_err == "error: context full. your last reply was dropped. call compact alone" and pre_reply.usage["prompt_tokens"] > model.max_prompt_tokens

    model.__exit__()
    with pytest.raises(AssertionError, match="openai client is closed"):
        model([{"role": "user", "content": "check"}], [], response_grammar=_C.VERDICT_SCHEMA)


def _make_dummy_engine(args: SimpleNamespace, on_arg: Callable[[SimpleNamespace], None]) -> SimpleNamespace:
    on_arg(args)
    return SimpleNamespace(generate=None, get_tokenizer=lambda: None, shutdown=lambda: None)


def _assert_vllm_grammar_replies(note_schema: dict[str, Any], good: str) -> None:
    with _qwen([f"thinking</think>\n{good}", "thinking</think>plain", 'thinking</think>{"note": 1}', "unclosed thinking", f"thinking</think>{good}"]) as (model, engine):
        reply, err = model([{"role": "user", "content": "hi"}], [], response_grammar=note_schema)
        assert err is None and reply.reasoning == "thinking" and reply.content == good and reply.calls == []
        assert engine.params[0].structured_outputs == StructuredOutputsParams(json=note_schema)
        plain_reply, plain_err = model([{"role": "user", "content": "hi"}], [])
        assert plain_err is None and plain_reply.content == "plain" and engine.params[1].structured_outputs is None
        bad_reply, bad_err = model([{"role": "user", "content": "hi"}], [], response_grammar=note_schema)
        assert bad_err is not None and bad_err.startswith("error: reply violates response grammar:") and bad_reply.calls == []
        unclosed_reply, unclosed_err = model([{"role": "user", "content": "hi"}], [], response_grammar=note_schema)
        assert unclosed_err == "error: reply cut off. think less" and unclosed_reply.calls == []
        engine.finish = "length"
        cut_reply, cut_err = model([{"role": "user", "content": "hi"}], [], response_grammar=note_schema)
        assert cut_err == "error: reply cut off. think less" and cut_reply.calls == []
        model.closed = True
        with pytest.raises(AssertionError, match="vllm engine is closed"):
            model([{"role": "user", "content": "hi"}], [], response_grammar=note_schema)


def test_vllm_grammar_engine_args_sampling_params_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TINY_HARNESS_GPU_POOL", raising=False)
    seen_args: list[SimpleNamespace] = []
    monkeypatch.setattr(vllm, "AsyncEngineArgs", SimpleNamespace)
    monkeypatch.setattr(vllm.AsyncLLM, "from_engine_args", lambda args: _make_dummy_engine(args, seen_args.append))
    monkeypatch.setattr(vllm.atexit, "register", lambda _cb: None)
    monkeypatch.setattr(vllm.atexit, "unregister", lambda _cb: None)
    with Qwen9B() as default_model:
        assert default_model.enable_thinking is True and default_model.reasoning_effort == "on" and default_model.model == Qwen9B.repo
    assert seen_args[0].reasoning_parser == "qwen3"
    note_schema: dict[str, Any] = {"type": "object", "properties": {"note": {"type": "string"}}, "required": ["note"], "additionalProperties": False}
    good = json.dumps({"note": "keep <tool_call> literal"})
    _assert_vllm_grammar_replies(note_schema, good)
    with _qwen([], room=1) as (small, _):
        over_reply, over_err = small([{"role": "user", "content": "hi"}], [], response_grammar=note_schema)
        assert over_err == "error: context full. your last reply was dropped. call compact alone" and over_reply.usage["prompt_tokens"] > 1


def _assert_cli_reply_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, msg: list[dict[str, Any]], pair: tuple[str, str]) -> None:
    good, bad = pair
    claude_streams = ["\n".join(map(json.dumps, [{"type": "assistant", "message": {"model": "claude-haiku-5-5-20260101", "content": []}}, {"type": "result", "is_error": False, "result": "", "structured_output": json.loads(raw), "usage": {"output_tokens": 5}}])) for raw in (good, bad)]
    claude, _ = fake_cli(tmp_path, monkeypatch, Claude, claude_streams, raw=True)
    reply, err = claude(msg, [], response_grammar=_C.VERDICT_SCHEMA)
    assert err is None and reply.model == "claude-haiku-5-5-20260101"
    bad_reply, bad_err = claude(msg, [], response_grammar=_C.VERDICT_SCHEMA)
    assert bad_err is not None and bad_err.startswith("error: reply violates response grammar:") and bad_reply.model == "claude-haiku-5-5-20260101"
    over_reply, over_err = claude([{"role": "user", "content": "x" * 3 * claude.max_prompt_tokens}], [], response_grammar=_C.VERDICT_SCHEMA)
    assert over_err is not None and over_err.startswith("error: context full") and over_reply.model is None
    pi_streams = [json.dumps({"type": "message_end", "message": {"role": "assistant", "stopReason": "stop", "model": "gpt-6.3-astra", "responseModel": "gpt-5.4-2026-03-05", "content": [{"type": "text", "text": raw}], "usage": {"input": 10, "output": 5}}}) for raw in (good, bad)]
    pi, _ = fake_cli(tmp_path, monkeypatch, Pi, pi_streams, raw=True)
    reply, err = pi(msg, [], response_grammar=_C.VERDICT_SCHEMA)
    assert err is None and reply.model == "gpt-5.4-2026-03-05"
    bad_reply, bad_err = pi(msg, [], response_grammar=_C.VERDICT_SCHEMA)
    assert bad_err is not None and bad_err.startswith("error: reply violates response grammar:") and bad_reply.model == "gpt-5.4-2026-03-05"
    for cls in (Codex, Antigravity):
        cli_model, _ = fake_cli(tmp_path, monkeypatch, cls, [good, bad])
        reply, err = cli_model(msg, [], response_grammar=_C.VERDICT_SCHEMA)
        assert err is None and reply.model is None
        bad_reply, bad_err = cli_model(msg, [], response_grammar=_C.VERDICT_SCHEMA)
        assert bad_err is not None and bad_err.startswith("error: reply violates response grammar:") and bad_reply.model is None


def _assert_vllm_reply_models(msg: list[dict[str, Any]], good: str, bad: str) -> None:
    expected_vllm = f"{_C.QWEN9B_REPO}@{_C.QWEN9B_REV}"
    with _qwen([f"t</think>{good}", f"t</think>{bad}", "unclosed", f"t</think>{good}"]) as (vllm_model, engine):
        setattr(engine, "model_config", SimpleNamespace(model=_C.QWEN9B_REPO, revision=_C.QWEN9B_REV))
        reply, err = vllm_model(msg, [], response_grammar=_C.VERDICT_SCHEMA)
        assert err is None and reply.model == expected_vllm
        bad_reply, bad_err = vllm_model(msg, [], response_grammar=_C.VERDICT_SCHEMA)
        assert bad_err is not None and bad_err.startswith("error: reply violates response grammar:") and bad_reply.model == expected_vllm
        unclosed_reply, unclosed_err = vllm_model(msg, [], response_grammar=_C.VERDICT_SCHEMA)
        assert unclosed_err == "error: reply cut off. think less" and unclosed_reply.model == expected_vllm
        engine.finish = "length"
        cut_reply, cut_err = vllm_model(msg, [], response_grammar=_C.VERDICT_SCHEMA)
        assert cut_err == "error: reply cut off. think less" and cut_reply.model == expected_vllm
    with _qwen([], room=1) as (small, small_engine):
        setattr(small_engine, "model_config", SimpleNamespace(model=_C.QWEN9B_REPO, revision=_C.QWEN9B_REV))
        over_reply, over_err = small(msg, [], response_grammar=_C.VERDICT_SCHEMA)
        assert over_err is not None and over_err.startswith("error: context full") and over_reply.model is None


def test_response_grammar_preserves_reply_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good, bad = json.dumps({"verdict": "confirmed", "score": 7}), json.dumps({"verdict": "maybe", "score": 7})
    msg: list[dict[str, Any]] = [{"role": "user", "content": "check"}]
    _assert_cli_reply_models(tmp_path, monkeypatch, msg, (good, bad))
    cut = openai_payload(text='{"verdict": "con', status="incomplete", incomplete_reason="max_output_tokens") | {"model": "gpt-5.4-2026-03-05"}
    overflow = (400, {"error": {"message": "too long", "type": "invalid_request_error", "code": "context_length_exceeded"}})
    oa, _ = mock_openai(monkeypatch, [openai_payload(text=good) | {"model": "gpt-5.4-2026-03-05"}, openai_payload(text=bad) | {"model": "gpt-5.4-2026-03-05"}, cut, overflow], model="gpt-5.4")
    reply, err = oa(msg, [], response_grammar=_C.VERDICT_SCHEMA)
    assert err is None and reply.model == "gpt-5.4-2026-03-05"
    bad_reply, bad_err = oa(msg, [], response_grammar=_C.VERDICT_SCHEMA)
    assert bad_err is not None and bad_err.startswith("error: reply violates response grammar:") and bad_reply.model == "gpt-5.4-2026-03-05"
    cut_reply, cut_err = oa(msg, [], response_grammar=_C.VERDICT_SCHEMA)
    assert cut_err == "error: reply cut off. think less" and cut_reply.model == "gpt-5.4-2026-03-05"
    over_reply, over_err = oa(msg, [], response_grammar=_C.VERDICT_SCHEMA)
    assert over_err is not None and over_err.startswith("error: context full") and over_reply.model is None
    _assert_vllm_reply_models(msg, good, bad)


def _codex_raw(text: str, model: Any = ..., *, include_model: bool = True) -> str:
    done: dict[str, Any] = {"type": "turn.completed", "usage": {"output_tokens": 5}}
    if include_model:
        done["model"] = model
    return "\n".join(map(json.dumps, [{"type": "item.completed", "item": {"type": "agent_message", "text": text}}, done]))


def _antigravity_raw(text: str, model: Any = ..., *, include_model: bool = True) -> str:
    result: dict[str, Any] = {"status": "SUCCESS", "response": text, "usage": {"output_tokens": 5}}
    if include_model:
        result["model"] = model
    return json.dumps({"event": "result", "result": result})


def test_codex_and_antigravity_grammar_report_actual_absent_and_changed_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good, bad = json.dumps({"verdict": "confirmed", "score": 7}), json.dumps({"verdict": "maybe", "score": 7})
    msg: list[dict[str, Any]] = [{"role": "user", "content": "check"}]
    for cls, make_raw, expected_model, changed in ((Codex, _codex_raw, "gpt-6-luna", "gpt-6-other"), (Antigravity, _antigravity_raw, "gemini-4-neon-low", "gemini-4-other")):
        streams = [make_raw(good, expected_model), make_raw(bad, expected_model), make_raw(good, include_model=False), make_raw(good, None), make_raw(good, "   "), make_raw(good, 123), make_raw(good, changed), make_raw(bad, changed)]
        cli, _ = fake_cli(tmp_path, monkeypatch, cls, streams, raw=True)
        reply, err = cli(msg, [], response_grammar=_C.VERDICT_SCHEMA)
        assert err is None and reply.model == expected_model
        bad_reply, bad_err = cli(msg, [], response_grammar=_C.VERDICT_SCHEMA)
        assert bad_err is not None and bad_err.startswith("error: reply violates response grammar:") and bad_reply.model == expected_model
        for _ in range(4):
            absent_reply, absent_err = cli(msg, [], response_grammar=_C.VERDICT_SCHEMA)
            assert absent_err is None and absent_reply.model is None
        changed_reply, changed_err = cli(msg, [], response_grammar=_C.VERDICT_SCHEMA)
        assert changed_err is None and changed_reply.model == changed
        changed_bad, changed_bad_err = cli(msg, [], response_grammar=_C.VERDICT_SCHEMA)
        assert changed_bad_err is not None and changed_bad_err.startswith("error: reply violates response grammar:") and changed_bad.model == changed


@pytest.mark.parametrize(("text", "cut", "kind"), [("{", False, "malformed"), ("{}", False, "schema"), ("{", True, "length")])
def test_grammar_error_kinds_across_backends(monkeypatch: pytest.MonkeyPatch, text: str, cut: bool, kind: Reply.Error) -> None:
    payload = openai_payload(text=text, status="incomplete", incomplete_reason="max_output_tokens") if cut else openai_payload(text=text)
    oa, _ = mock_openai(monkeypatch, [payload])
    with _qwen([f"t</think>{text}"]) as (local, engine):
        if cut:
            engine.finish = "length"
        for model in (local, oa):
            reply, error = model([{"role": "user", "content": "hi"}], [], response_grammar=_C.VERDICT_SCHEMA)
            assert error and reply.error == kind


def _record_template_call(orig_template: Callable[..., Any], sink: Callable[[dict[str, Any]], None], *args: Any, **kwargs: Any) -> Any:
    sink(kwargs)
    return orig_template(*args, **kwargs)


def _assert_disable_thinking_calls(model: Qwen9B, set_finish: Callable[[str], None], note_schema: dict[str, Any], ctx: tuple[list[SamplingParams], str]) -> None:
    params_seen, good = ctx
    plain_reply, plain_err = model([{"role": "user", "content": "hi"}], [])
    assert plain_err is None and plain_reply.reasoning == "" and plain_reply.content == "plain answer" and plain_reply.calls == []
    assert params_seen[0].structured_outputs is None
    reply, err = model([{"role": "user", "content": "hi"}], [], response_grammar=note_schema)
    assert err is None and reply.reasoning == "" and reply.content == good and reply.calls == []
    assert params_seen[1].structured_outputs == StructuredOutputsParams(json=note_schema)
    bad_reply, bad_err = model([{"role": "user", "content": "hi"}], [], response_grammar=note_schema)
    assert bad_err is not None and bad_err.startswith("error: reply violates response grammar:") and bad_reply.error == "schema" and bad_reply.calls == []
    set_finish("length")
    cut_plain, cut_plain_err = model([{"role": "user", "content": "hi"}], [])
    assert cut_plain_err == "error: reply cut off. think less" and cut_plain.error == "length"
    cut_reply, cut_err = model([{"role": "user", "content": "hi"}], [], response_grammar=note_schema)
    assert cut_err == "error: reply cut off. think less" and cut_reply.error == "length" and cut_reply.calls == []
    set_finish("stop")
    assert model(requests=[("hi", 41)]) == [("sampled answer", "stop", 1)]
    set_finish("length")
    assert model(requests=[("hi", 42)]) == [(None, "length", 1)]


def test_vllm_disable_thinking_plain_text_structured_outputs_and_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TINY_HARNESS_GPU_POOL", raising=False)
    note_schema: dict[str, Any] = {"type": "object", "properties": {"note": {"type": "string"}}, "required": ["note"], "additionalProperties": False}
    good = json.dumps({"note": "keep <tool_call> literal"})
    seen_args, template_calls = [], []
    engine = _recording_engine(["plain answer", good, '{"note": 1}', "cut plain", good, "sampled answer", "cut sample"])
    setattr(engine, "shutdown", lambda: None)
    orig_template = engine.tokenizer.apply_chat_template
    monkeypatch.setattr(engine.tokenizer, "apply_chat_template", lambda *args, **kwargs: _record_template_call(orig_template, template_calls.append, *args, **kwargs))
    monkeypatch.setattr(vllm, "AsyncEngineArgs", SimpleNamespace)
    monkeypatch.setattr(vllm.AsyncLLM, "from_engine_args", lambda args: (seen_args.append(args), engine)[1])
    monkeypatch.setattr(vllm.atexit, "register", lambda _cb: None)
    monkeypatch.setattr(vllm.atexit, "unregister", lambda _cb: None)
    monkeypatch.setattr(vllm.ReasoningParserManager, "get_reasoning_parser", lambda *_a, **_kw: pytest.fail("reasoning parser called"))
    bad_ctor: Any = Qwen9B
    with pytest.raises(TypeError):
        bad_ctor.__init__(object.__new__(Qwen9B), False)
    with pytest.raises(AssertionError):
        bad_ctor(enable_thinking=1)
    assert seen_args == []
    with Qwen9B(reasoning_effort="off") as model:
        assert not hasattr(seen_args[0], "reasoning_parser") and model.enable_thinking is False and model.reasoning_effort == "off"
        _assert_disable_thinking_calls(model, lambda value: setattr(engine, "finish", value), note_schema, (engine.params, good))
    assert template_calls and all(call.get("enable_thinking") is False and "reasoning_effort" not in call for call in template_calls)
