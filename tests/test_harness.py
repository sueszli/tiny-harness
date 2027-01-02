import ast
import asyncio
import io
import json
import os
import re
import runpy
import stat
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import cache, partial
from inspect import cleandoc, isfunction
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self, cast
from unittest.mock import AsyncMock, Mock

import click
import httpx2
import openai as openai_sdk
import pytest
from anyio.from_thread import BlockingPortal, start_blocking_portal
from openai.resources.responses import Responses
from PIL import Image
from pytest_mock import MockerFixture
from transformers import AutoTokenizer
from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams

import tiny_harness.llms.antigravity as antigravity_mod
import tiny_harness.llms.claude as claude_mod
import tiny_harness.llms.codex as codex_mod
import tiny_harness.llms.model as model_mod
import tiny_harness.llms.openai as openai_mod
import tiny_harness.llms.pi as pi_mod
import tiny_harness.llms.vllm as vllm_mod
from tests.cli_guard import register_stub, stub_only_popen
from tests.vllm_prompt import prompt_tokens
from tiny_harness.llms.antigravity import Antigravity
from tiny_harness.llms.claude import Claude
from tiny_harness.llms.codex import Codex
from tiny_harness.llms.model import HarnessWrapper, Model, Reply
from tiny_harness.llms.openai import Openai
from tiny_harness.llms.pi import Pi
from tiny_harness.llms.vllm import Goedel8B, Qwen9B, Qwen27B
from tiny_harness.main import ExecutionLoop
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.bash import Bash
from tiny_harness.tools.compact import Compact
from tiny_harness.tools.read import Read
from tiny_harness.tools.tool import Tool, discover_tools
from tiny_harness.tools.write import Write


def _fake_model_respond(hooks: tuple[Callable[[list[dict[str, Any]]], None], Callable[[list[dict[str, object]]], None], Callable[[], str | Reply | tuple[Reply, str | None]]], messages: list[dict[str, Any]], tools: list[dict[str, object]], *, response_grammar: dict[str, Any] | None = None) -> tuple[Reply, str | None]:
    _ = response_grammar
    seen_sink, tools_sink, pop_reply = hooks
    seen_sink(messages)
    tools_sink(tools)
    reply = pop_reply()
    if isinstance(reply, tuple):
        return reply
    if isinstance(reply, Reply):
        return reply, None
    return Reply("thinking", reply, [], {"prompt_tokens": 0, "completion_tokens": 1}), None


class FakeModel(Model, abstract=True):
    max_prompt_tokens = 90000
    replies: list[str | Reply | tuple[Reply, str | None]]
    seen: list[list[dict[str, Any]]]
    tools: list[list[dict[str, object]]]

    def __new__(cls, replies: list[str | Reply | tuple[Reply, str | None]]) -> Self:
        seen: list[list[dict[str, Any]]] = []
        tools_seen: list[list[dict[str, object]]] = []
        queue = list(replies)
        model = object.__new__(cls)
        model.replies = queue
        model.seen = seen
        model.tools = tools_seen
        model.__dict__["_respond"] = partial(_fake_model_respond, (seen.append, tools_seen.append, lambda: queue.pop(0)))
        return model


def scripted(*calls: tuple[str, dict[str, object]], content: str = "") -> Reply:
    return Reply("thinking", content, list(calls), {"prompt_tokens": 0, "completion_tokens": 1})


@cache
def load_tokenizer(repo: str, *, revision: str) -> Any:
    return AutoTokenizer.from_pretrained(repo, revision=revision)


async def _fake_engine_generate(state: SimpleNamespace, hooks: tuple[Callable[[list[int]], None], Callable[[], str]], prompt: dict[str, list[int]]) -> AsyncIterator[SimpleNamespace]:
    on_seen, pop_reply = hooks
    on_seen(prompt["prompt_token_ids"])
    yield SimpleNamespace(prompt_token_ids=prompt["prompt_token_ids"], outputs=[SimpleNamespace(text=pop_reply(), token_ids=[0], finish_reason=state.finish)])


def FakeEngine(replies: list[str]) -> SimpleNamespace:
    seen: list[list[int]] = []
    queue = list(replies)
    engine = SimpleNamespace(replies=queue, tokenizer=load_tokenizer("Qwen/Qwen3.8-27B", revision="37561816e66b5b9153b1b64c10968c18c1e6f4a0"), seen=seen, finish="stop")
    engine.get_tokenizer = lambda: engine.tokenizer
    engine.generate = lambda prompt, _params, _request_id: _fake_engine_generate(engine, (seen.append, lambda: queue.pop(0)), prompt)
    return engine


class _UnknownVLLM(Qwen9B, abstract=True):
    _strip_think = None

    def __new__(cls) -> Self:
        return object.__new__(cls)


@pytest.fixture
def portal() -> Iterator[BlockingPortal]:
    with start_blocking_portal() as worker:
        yield worker


def qwen(portal: BlockingPortal, replies: list[str], room: int) -> Qwen9B:
    model = Qwen9B.__new__(Qwen9B)
    model.engine, model.token_budget, model.max_prompt_tokens, model.enable_thinking = FakeEngine(replies), 100, room, True
    model.portal = portal
    return model


@pytest.mark.parametrize("settings", [dict(max_tokens=0), dict(max_model_len=0), dict(max_num_seqs=0), dict(max_tokens=8192, max_model_len=8192), dict(reasoning_effort="high")])
def test_vllm_rejects_invalid_settings(monkeypatch: pytest.MonkeyPatch, settings: dict[str, Any]) -> None:
    monkeypatch.delenv("TINY_HARNESS_GPU_POOL", raising=False)
    monkeypatch.setattr(vllm_mod, "start_blocking_portal", lambda: pytest.fail("started engine setup"))
    bad_cls: Any = Qwen9B
    with pytest.raises(AssertionError):
        bad_cls(**settings)


def _undo_and_tokenizer(preflight: pytest.MonkeyPatch, tokenizer: object) -> object:
    preflight.undo()
    return tokenizer


def test_vllm_sample_rejects_unknown_model(portal: BlockingPortal) -> None:
    unknown = object.__new__(_UnknownVLLM)
    with pytest.raises(AssertionError, match="sample does not support _UnknownVLLM"):
        unknown(requests=[])
    with pytest.raises(AssertionError, match="sample does not support _UnknownVLLM"):
        unknown(requests=[("must not generate", 41)])
    unknown.portal, unknown.token_budget, unknown.max_prompt_tokens, unknown.enable_thinking = portal, 16, 100, True
    unknown.engine = FakeEngine(["leaked"])
    with pytest.MonkeyPatch.context() as preflight:
        preflight.setattr(unknown, "_strip_think", True)
        unknown.engine.get_tokenizer = lambda: _undo_and_tokenizer(preflight, unknown.engine.tokenizer)
        with pytest.raises(AssertionError, match="sample does not support _UnknownVLLM"):
            unknown(requests=[("hi", 41)])
    assert len(unknown.engine.seen) == 1


async def _sample_generate(state: SimpleNamespace, prompt: dict[str, list[int]], params: SamplingParams, request_id: str) -> AsyncIterator[SimpleNamespace]:
    index = params.seed - 41
    assert prompt["prompt_token_ids"] == [index] and (params.max_tokens, params.temperature, params.top_p, params.top_k) == (state.budget, 1.0, 0.95, 20)
    assert request_id not in state.seen
    state.on_seen(request_id)
    if index == 0:
        await asyncio.sleep(0)
        assert len(state.seen) == len(state.replies)
    if index == 1 and state.failing[0]:
        await state.fail()
    if index == 2 and state.failing[0]:
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0.01)
            state.on_cancel(index)
    text, finish = state.replies[index]
    yield SimpleNamespace(outputs=[SimpleNamespace(text=text, finish_reason=finish, token_ids=[0] * (index + 1))])


def _make_sample_engine(args: Any, spec: tuple[int, int | None, Callable[..., AsyncIterator[SimpleNamespace]], Callable[..., list[int]]]) -> SimpleNamespace:
    context, slots, generate, tokenize = spec
    assert (args.max_model_len, args.max_num_seqs, args.data_parallel_size) == (context, slots, 1)
    return SimpleNamespace(generate=generate, get_tokenizer=lambda: SimpleNamespace(apply_chat_template=tokenize), shutdown=lambda: None)


def _patch_vllm_sample(monkeypatch: pytest.MonkeyPatch, context: int, slots: int | None, hooks: tuple[Callable[..., AsyncIterator[SimpleNamespace]], Callable[..., list[int]]]) -> None:
    generate, tokenize = hooks
    monkeypatch.delenv("TINY_HARNESS_GPU_POOL", raising=False)
    monkeypatch.setattr(vllm_mod, "AsyncEngineArgs", SimpleNamespace)
    monkeypatch.setattr(vllm_mod.AsyncLLM, "from_engine_args", lambda args: _make_sample_engine(args, (context, slots, generate, tokenize)))
    monkeypatch.setattr(vllm_mod.atexit, "register", lambda _callback: None)


@pytest.mark.parametrize("model_cls, defaults", [(Qwen9B, (8192, 32768, 8)), (Qwen27B, (32768, 262144, None))])
@pytest.mark.parametrize("overrides", [False, True])
def test_vllm_sample(monkeypatch: pytest.MonkeyPatch, overrides: bool, model_cls: type[Qwen9B | Qwen27B], defaults: tuple[int, int, int | None]) -> None:
    settings: dict[str, Any] = dict(max_tokens=32768, max_model_len=36864, max_num_seqs=48) if overrides else {}
    budget, context, slots = (32768, 36864, 48) if overrides else defaults
    seen, failure, cancelled, failing = set(), RuntimeError("generation failed"), [], [False]
    replies = [("secret</think>\nanswer", "stop"), ("secret", "stop"), ("secret</think>partial", "length"), ("secret</think><think>more", "stop"), ("secret</think>", "stop"), ("secret</think><think>more</think>answer", "stop"), ("<think>outer<think>inner</think>secret", "stop"), ("outer<think>inner</think>secret", "stop")]
    state = SimpleNamespace(budget=budget, seen=seen, on_seen=seen.add, replies=replies, failing=failing, fail=AsyncMock(side_effect=failure), on_cancel=cancelled.append)
    tokenize = lambda messages, **_: [0] * (context - budget + 1) if messages[0]["content"] == "long" else [int(messages[0]["content"])]
    _patch_vllm_sample(monkeypatch, context, slots, (partial(_sample_generate, state), tokenize))
    with model_cls(**settings) as model:
        assert model.max_prompt_tokens == context - budget
        with pytest.raises(AssertionError, match=f"prompt too long: {context - budget + 1} > {context - budget}"):
            model(requests=[("long", 41)])
        assert not seen
        samples = model(requests=[(str(index), 41 + index) for index in range(len(replies))])
        assert [(text, finish, tokens, finish == "length") for text, finish, tokens in samples] == [("\nanswer", "stop", 1, False), (None, "stop", 2, False), (None, "length", 3, True), (None, "stop", 4, False), ("", "stop", 5, False), ("answer", "stop", 6, False), (None, "stop", 7, False), (None, "stop", 8, False)]
        replies[1] = ("secret</think>answer", "abort")
        with pytest.raises(AssertionError):
            model(requests=[("1", 42)])
        failing[0] = True
        with pytest.raises(RuntimeError) as caught:
            model(requests=[("2", 43), ("1", 42)])
        assert caught.value is failure and cancelled == [2]


def _goedel_template(tokenizer: Any, on_text: Callable[[str], None], messages: list[dict[str, Any]], **kwargs: Any) -> list[int]:
    on_text(messages[0]["content"])
    return tokenizer.apply_chat_template(messages, **kwargs)


async def _goedel_generate(state: SimpleNamespace, prompt: dict[str, list[int]], params: SamplingParams, request_id: str) -> AsyncIterator[SimpleNamespace]:
    index = params.seed - 41
    expected_text = state.requests[index][0]
    assert prompt["prompt_token_ids"] == state.expected_tokens[expected_text]
    assert state.tokenizer.decode(prompt["prompt_token_ids"]) == f"<|im_start|>user\n{expected_text}<|im_end|>\n<|im_start|>assistant\n"
    assert (params.max_tokens, params.temperature, params.top_p, params.top_k) == (state.budget, 1.0, 0.95, 20) and request_id not in state.seen
    state.on_seen(request_id)
    if index == 1 and state.failing[0]:
        await state.fail()
    if index == 2 and state.failing[0]:
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0.01)
            state.on_cancel(index)
    text, finish = state.replies[index]
    yield SimpleNamespace(outputs=[SimpleNamespace(text=text, finish_reason=finish, token_ids=[0] * (index + 1))])


@pytest.mark.parametrize("overrides", [False, True])
def test_vllm_sample_goedel(monkeypatch: pytest.MonkeyPatch, overrides: bool) -> None:
    settings = dict(max_tokens=2048, max_model_len=4096, max_num_seqs=2) if overrides else {}
    budget, context, slots = (2048, 4096, 2) if overrides else (4096, 8192, 1)
    tokenizer = load_tokenizer("Goedel-LM/Goedel-Code-Prover-8B", revision="858f3b5e04bf24aca3a1a113ea1889a4de9ed4ef")
    tokenized, seen, failure, failing, cancelled = [], set(), RuntimeError("generation failed"), [False], []
    requests = [("prove a", 41), ("prove a", 42), ("prove b", 43), ("prove c", 44)]
    expected_tokens = {text: tokenizer.apply_chat_template([{"role": "user", "content": text}], tools=[], add_generation_prompt=True, tokenize=True, return_dict=False, enable_thinking=True, reasoning_effort="xhigh") for text in dict.fromkeys(text for text, _ in requests)}
    replies = [("theorem a : True := by trivial", "stop"), ("", "stop"), ("partial proof", "length"), ("<think>note</think>proof", "stop")]
    state = SimpleNamespace(budget=budget, tokenizer=tokenizer, requests=requests, expected_tokens=expected_tokens, seen=seen, on_seen=seen.add, replies=replies, failing=failing, fail=AsyncMock(side_effect=failure), on_cancel=cancelled.append)
    _patch_vllm_sample(monkeypatch, context, slots, (partial(_goedel_generate, state), lambda messages, **kw: _goedel_template(tokenizer, tokenized.append, messages, **kw)))
    with Goedel8B(**settings) as model:
        assert model.max_prompt_tokens == context - budget
        with pytest.raises(AssertionError, match="prompt too long:"):
            model(requests=[("x " * (context - budget), 41)])
        assert not seen
        tokenized.clear()
        samples = model(requests=requests)
        assert tokenized == ["prove a", "prove b", "prove c"] and [(text, finish, tokens, finish == "length") for text, finish, tokens in samples] == [("theorem a : True := by trivial", "stop", 1, False), ("", "stop", 2, False), (None, "length", 3, True), ("<think>note</think>proof", "stop", 4, False)]
        replies[1] = ("theorem a : True := by trivial", "abort")
        with pytest.raises(AssertionError):
            model(requests=[("prove a", 42)])
        failing[0] = True
        with pytest.raises(RuntimeError) as caught:
            model(requests=[("prove b", 43), ("prove a", 42)])
        assert caught.value is failure and cancelled == [2]


def meter(text: str, used: int, room: int = 90000) -> str:
    return f"{text}\n\ncontext: {used} of {room} tokens"


@pytest.mark.parametrize("tools", [discover_tools(), [Write]])
def test_loop_runs_tools_feeds_results_back_and_stops(tmp_path: Path, tools: list[type[Tool]]) -> None:
    model = FakeModel([scripted(("write", {"path": "hi.txt", "content": "hello"}), content="writing"), "Done."])
    steps = list(ExecutionLoop(model, "write hi.txt", Sandbox(tmp_path), tools=tools))
    assert [len(step.reply.calls) for step in steps] == [1, 0]
    assert steps[0].outputs == ["wrote 5 characters to hi.txt"]
    assert str(steps[0]) == "\n--- thinking\nthinking\n--- answer\nwriting\n--- write({'path': 'hi.txt', 'content': 'hello'})\nwrote 5 characters to hi.txt"
    assert (tmp_path / "hi.txt").read_text() == "hello"
    assert model.seen[1][-2] == {"role": "assistant", "content": "writing", "reasoning": "thinking", "tokens": 1}
    assert model.seen[1][-1]["content"] == meter("wrote 5 characters to hi.txt", 1)


@pytest.mark.parametrize("content", ["Done. I used a <tool_call> block.", "<tool_call><tool_call>"])
def test_unparsed_tool_markup_is_rejected(portal: BlockingPortal, tmp_path: Path, content: str) -> None:
    denied, _ = ExecutionLoop(qwen(portal, [f"thinking</think>{content}", "thinking</think>Giving up."], 100000), "write hi.txt", Sandbox(tmp_path))
    assert denied.reply.calls == []
    assert len(denied.outputs) == 1 and denied.outputs[0].startswith("error: bad tool call")
    assert str(denied).endswith(f"--- harness\n{denied.outputs[0]}")


def test_parsed_calls_are_typed_by_schema_and_a_tag_in_a_value_is_kept(portal: BlockingPortal) -> None:
    read = "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
    model = qwen(portal, ["t</think>Reading.\n" + read + "\n" + read.replace("<function=read>", "<function=read>\n<parameter=limit>\n1\n</parameter>") + "\n<tool_call>\n<function=write>\n<parameter=path>\nt.txt\n</parameter>\n<parameter=content>\n<tool_call>\n</parameter>\n</function>\n</tool_call>"], 100000)
    response, error = model([{"role": "user", "content": "hi"}], [tool.spec for tool in discover_tools()])
    assert response.calls == [("read", {"path": "a.py"}), ("read", {"limit": 1, "path": "a.py"}), ("write", {"path": "t.txt", "content": "<tool_call>"})]
    assert response.reasoning == "t" and response.content.startswith("Reading.\n<tool_call>") and error is None


@pytest.mark.parametrize("value", ['x = "</parameter>"', "a<parameter=path>\nz"])
def test_parameter_tags_inside_a_value_are_rejected(portal: BlockingPortal, value: str) -> None:
    reply = f"t</think><tool_call>\n<function=write>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\n{value}\n</parameter>\n</function>\n</tool_call>"
    _, error = qwen(portal, [reply], 100000)([{"role": "user", "content": "hi"}], [tool.spec for tool in discover_tools()])
    assert error is not None and error.startswith("error: bad tool call")


def test_a_duplicate_parameter_or_a_broken_block_after_a_call_is_rejected(portal: BlockingPortal) -> None:
    twice = "<tool_call>\n<function=write>\n<parameter=path>\nhi.txt\n</parameter>\n<parameter=content>\nhello\n</parameter>\n<parameter=path>\nb.py\n</parameter>\n</function>\n</tool_call>"
    for reply in (twice, "<tool_call>\n<function=write>\n<parameter=path>\nhi.txt\n</parameter>\n<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n</tool_call>", "<tool_call>\n<function=write>\n<parameter=path>\nhi.txt\n</parameter>\n<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>\n<tool_call>"):
        _, error = qwen(portal, ["t</think>" + reply], 100000)([{"role": "user", "content": "hi"}], [tool.spec for tool in discover_tools()])
        assert error is not None and error.startswith("error: bad tool call")


def test_tag_inside_a_value_runs(portal: BlockingPortal, tmp_path: Path) -> None:
    steps = list(ExecutionLoop(qwen(portal, ["thinking</think><tool_call>\n<function=write>\n<parameter=path>\nt.txt\n</parameter>\n<parameter=content>\n<tool_call>\n</parameter>\n</function>\n</tool_call>", "thinking</think>Done."], 100000), "write t.txt", Sandbox(tmp_path)))
    assert steps[0].outputs == ["wrote 11 characters to t.txt"]
    assert (tmp_path / "t.txt").read_text() == "<tool_call>"


def test_cut_off_reply_is_dropped_and_gets_an_error(tmp_path: Path) -> None:
    cut = Reply("long thinking", "<tool_call>\n<function=write>\n<parameter=path>\nhi.txt\n</parameter>\n<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=wri", [("write", {"path": "hi.txt", "content": "hello"})], {"prompt_tokens": 85000, "completion_tokens": 8000})
    model = FakeModel([(cut, "error: reply cut off. think less"), "Giving up."])
    steps = list(ExecutionLoop(model, "write hi.txt", Sandbox(tmp_path)))
    assert len(steps[0].outputs) == 1 and steps[0].outputs[0].startswith("error: reply cut off")
    assert str(steps[0]).endswith(f"--- harness\n{steps[0].outputs[0]}")
    assert not (tmp_path / "hi.txt").exists()
    assert model.seen[1][-2] == {"role": "assistant", "content": "", "reasoning": "", "tokens": 85000}
    assert model.seen[1][-1]["content"] == meter(steps[0].outputs[0], 85000)
    assert len(steps) == 2


def test_fatal_driver_error_preserves_the_original_message(tmp_path: Path) -> None:
    error = "error: backend unavailable"
    with pytest.raises(AssertionError) as exc:
        next(ExecutionLoop(FakeModel([(scripted(), error)]), "hi", Sandbox(tmp_path)))
    assert str(exc.value) == error


def test_step_limit_stops_a_model_that_never_stops(tmp_path: Path) -> None:
    model = FakeModel([scripted(("write", {"path": "hi.txt", "content": "hello"}))] * 4)
    steps = list(ExecutionLoop(model, "write hi.txt forever", Sandbox(tmp_path), max_steps=3))
    assert len(steps) == 4
    assert len(model.replies) == 1
    assert steps[-1].error == "stopped after 3 steps"
    assert str(steps[-1]).endswith("--- stopped: stopped after 3 steps")


def test_denied_batch_runs_none_of_its_calls(tmp_path: Path) -> None:
    model = FakeModel([scripted(("write", {"path": "hi.txt", "content": "hello"}), ("unknown", {"path": "hi.txt", "content": "hello"})), "Done."])
    denied, _ = ExecutionLoop(model, "write hi.txt", Sandbox(tmp_path))
    assert len(denied.outputs) == 2 and denied.outputs[0].startswith("error: skipped") and denied.outputs[1].startswith("error: tool 'unknown'")
    assert model.seen[1][-2:] == [{"role": "tool", "content": denied.outputs[0]}, {"role": "tool", "content": meter(denied.outputs[1], 1)}]
    assert not (tmp_path / "hi.txt").exists()


def test_compact_replaces_the_history_with_the_task_and_the_note(tmp_path: Path) -> None:
    model = FakeModel([scripted(("write", {"path": "hi.txt", "content": "hello"})), scripted(("compact", {"summary": "wrote hi.txt, next verify it"})), "Done."])
    steps = list(ExecutionLoop(model, "write hi.txt", Sandbox(tmp_path)))
    assert [step.compacted for step in steps] == [False, True, False]
    assert steps[1].outputs == ["Handoff note. Earlier context was compacted. Files are unchanged.\n\nwrote hi.txt, next verify it"]
    assert str(steps[1]).endswith("--- compacted")
    assert [message["role"] for message in model.seen[2]] == ["system", "user", "user"]
    assert model.seen[2][:2] == model.seen[0][:2]
    assert len(model.seen[2]) == 3 and model.seen[2][2]["role"] == "user"
    assert model.seen[2][2]["content"] == "Handoff note. Earlier context was compacted. Files are unchanged.\n\nwrote hi.txt, next verify it"
    assert (tmp_path / "hi.txt").read_text() == "hello"


def test_context_meter_resets_after_a_compaction(tmp_path: Path) -> None:
    usage = {"prompt_tokens": 80000, "completion_tokens": 100}
    model = FakeModel([Reply("", "<tool_call>\n<function=write>\n<parameter=path>\nhi.txt\n</parameter>\n<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>", [("write", {"path": "hi.txt", "content": "hello"})], usage), Reply("", "<tool_call>\n<function=compact>\n<parameter=summary>\nwrote hi.txt, next verify it\n</parameter>\n</function>\n</tool_call>", [("compact", {"summary": "wrote hi.txt, next verify it"})], usage), "Done."])
    list(ExecutionLoop(model, "write hi.txt", Sandbox(tmp_path)))
    assert [prompt[-1]["content"] for prompt in model.seen] == ["write hi.txt", meter("wrote 5 characters to hi.txt", 80100), "Handoff note. Earlier context was compacted. Files are unchanged.\n\nwrote hi.txt, next verify it"]


def test_blank_compact_summary_keeps_the_earlier_turns(tmp_path: Path) -> None:
    model = FakeModel([scripted(("write", {"path": "hi.txt", "content": "hello"})), scripted(("compact", {"summary": " \t\n \n"})), "Done."])
    steps = list(ExecutionLoop(model, "write hi.txt", Sandbox(tmp_path)))
    assert len(steps[1].outputs) == 1 and steps[1].outputs[0].startswith("error: summary:")
    assert model.seen[2][: len(model.seen[1]) - 1] == model.seen[1][:-1]
    assert model.seen[2][-1] == {"role": "tool", "content": meter(steps[1].outputs[0], 1)}


def test_compact_with_other_tools_denies_the_batch(tmp_path: Path) -> None:
    write_hi = ("write", {"path": "hi.txt", "content": "hello"})
    model = FakeModel([scripted(write_hi, ("compact", {"summary": "wrote hi.txt, next verify it"}), write_hi), "Done."])
    denied, _ = ExecutionLoop(model, "write hi.txt", Sandbox(tmp_path))
    assert len(denied.outputs) == 3 and denied.outputs[0].startswith("error: skipped") and denied.outputs[1].startswith("error: call compact alone") and denied.outputs[2].startswith("error: skipped")
    assert not denied.compacted
    assert not (tmp_path / "hi.txt").exists()


def test_tokenize_includes_the_replayed_reasoning(portal: BlockingPortal) -> None:
    model = qwen(portal, [], 100000)
    messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok", "reasoning": "1" * 500}, {"role": "tool", "content": "done"}]
    assert len(prompt_tokens(model, messages, [])) - len(prompt_tokens(model, [{**message, "reasoning": ""} for message in messages], [])) >= 500


def test_the_context_meter_counts_the_real_prompt_and_the_run_ends_exactly_past_the_prompt_limit(portal: BlockingPortal, tmp_path: Path) -> None:
    model = qwen(portal, ["</think><tool_call>\n<function=write>\n<parameter=path>\nhi.txt\n</parameter>\n<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>", "</think>Done."], 9999)
    steps = list(ExecutionLoop(model, "write hi.txt", Sandbox(tmp_path)))
    prompt = model.engine.seen[1]
    found = re.search(r"context: (\d+) of \d+ tokens", model.engine.tokenizer.decode(prompt))
    assert not re.search(r"context: \d+ of", model.engine.tokenizer.decode(model.engine.seen[0]))
    assert found and int(found[1]) == steps[0].reply.usage["prompt_tokens"] + steps[0].reply.usage["completion_tokens"]

    assert [step.reply.content for step in ExecutionLoop(qwen(portal, ["</think><tool_call>\n<function=write>\n<parameter=path>\nhi.txt\n</parameter>\n<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>", "</think>Done."], len(prompt)), "write hi.txt", Sandbox(tmp_path))][-1] == "Done."
    first = len(model.engine.seen[0])
    steps = list(ExecutionLoop(qwen(portal, [], first - 1), "write hi.txt", Sandbox(tmp_path)))
    assert len(steps) == 1 and len(steps[0].outputs) == 1 and steps[0].outputs[0].startswith("error: context full")
    assert steps[0].error == f"context full at {first} tokens"
    assert str(steps[0]).endswith(f"--- harness\n{steps[0].outputs[0]}\n--- stopped: context full at {first} tokens")


def test_a_full_prompt_is_retried_without_the_last_reply_and_results(portal: BlockingPortal, tmp_path: Path) -> None:
    large = "1" * 3000
    (tmp_path / "large.txt").write_text(large)
    read = "<tool_call>\n<function=read>\n<parameter=path>\nlarge.txt\n</parameter>\n</function>\n</tool_call>"
    model = qwen(portal, ["</think>" + read + "\n" + read, "</think><tool_call>\n<function=compact>\n<parameter=summary>\nwrote hi.txt, next verify it\n</parameter>\n</function>\n</tool_call>", "</think>Done."], 4000)
    steps = list(ExecutionLoop(model, "read large.txt twice", Sandbox(tmp_path), tools=[Read, Compact]))

    assert steps[-1].reply.content == "Done."
    assert [step.compacted for step in steps] == [False, False, True, False]
    assert len(steps[1].outputs) == 1 and steps[1].outputs[0].startswith("error: context full") and steps[1].error is None
    assert steps[0].outputs == [large] * 2
    retried = model.engine.tokenizer.decode(model.engine.seen[1])
    assert "large.txt\n</parameter>" not in retried and large not in retried and retried.count(steps[1].outputs[0]) == 1


def test_failed_recovery_stops_the_run(tmp_path: Path) -> None:
    for tools in ([Write], [Write, Compact]):
        replies: list[str | Reply | tuple[Reply, str | None]] = [scripted(("write", {"path": "hi.txt", "content": "hello"})), (Reply(usage={"prompt_tokens": 90001, "completion_tokens": 0}), "error: context full. your last reply was dropped. call compact alone")]
        if Compact in tools:
            replies.append((Reply(usage={"prompt_tokens": 90001, "completion_tokens": 0}), "error: context full. your last reply was dropped. call compact alone"))
        count = len(replies)
        model = FakeModel(replies)
        steps = list(ExecutionLoop(model, "write hi.txt", Sandbox(tmp_path), tools=tools))
        assert steps[0].outputs == ["wrote 5 characters to hi.txt"]
        assert len(steps[-1].outputs) == 1 and steps[-1].outputs[0].startswith("error: context full") and steps[-1].error == "context full at 90001 tokens"
        assert [step.error for step in steps[:-1]] == [None] * (count - 1)
        assert len(model.seen) == count
        assert (Compact in tools) == model.seen[-1][-1]["content"].startswith("error: context full")


def test_the_guard_counts_the_prompt_after_compaction(portal: BlockingPortal, tmp_path: Path) -> None:
    model = qwen(portal, ["</think><tool_call>\n<function=write>\n<parameter=path>\nhi.txt\n</parameter>\n<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>", "1" * 5000 + "</think><tool_call>\n<function=compact>\n<parameter=summary>\nwrote hi.txt, next verify it\n</parameter>\n</function>\n</tool_call>", "</think>Done."], 4000)
    steps = list(ExecutionLoop(model, "write hi.txt", Sandbox(tmp_path), tools=[Write, Compact]))
    assert [step.compacted for step in steps] == [False, True, False]
    assert steps[2].reply.content == "Done."


def test_a_stop_at_max_tokens_is_a_cut_off(portal: BlockingPortal) -> None:
    model = qwen(portal, ["</think>"], 100000)
    model.engine.finish = "length"
    _, error = model([{"role": "user", "content": "hi"}], [])
    assert error is not None and error.startswith("error: reply cut off")


def test_a_stop_inside_the_thinking_is_a_cut_off(portal: BlockingPortal) -> None:
    model = qwen(portal, ["First, let me understand the task", "</think>\n\nDone.", "I will write it.\n\n<tool_call>\n<function=write>\n<parameter=path>\nhi.txt\n</parameter>\n<parameter=content>\nhello\n</parameter>\n</function>\n</tool_call>"], 100000)
    response, error = model([{"role": "user", "content": "hi"}], [])
    assert error is not None and error.startswith("error: reply cut off") and response.reasoning == "First, let me understand the task" and response.content == ""
    assert model([{"role": "user", "content": "hi"}], [])[1] is None
    response, error = model([{"role": "user", "content": "hi"}], [])
    assert error is None and [name for name, _ in response.calls] == ["write"]


def test_only_the_offered_tools_are_described_and_run(tmp_path: Path) -> None:
    model = FakeModel([scripted(("compact", {"summary": "wrote hi.txt, next verify it"})), "Done."])
    steps = list(ExecutionLoop(model, "write hi.txt", Sandbox(tmp_path), tools=[Bash, Read]))
    assert [spec["function"]["name"] for spec in model.tools[0]] == ["bash", "read"]
    system_prompt = "You are an expert coding assistant. You work in the current directory and help by reading files, running commands, editing code and writing new files.\n\nGuidelines:\n- The last message of each turn ends with context: N of M tokens, counted at the previous turn. Past M, your last reply or its results are dropped\n- Be concise in your responses\n- Text reads and edits are capped at 10 MiB, returned tool output at 30,000 characters, and each file written on disk at 64 MiB\n- Do not install packages. Name missing ones in your final answer\n- No git config or history rewrites. Local commits are fine\n- A rejected batch ran none of its calls. Change your approach, do not work around it, and report it if it blocks the task"
    assert model.seen[0][0] == {"role": "system", "content": system_prompt}
    assert len(steps[0].outputs) == 1 and steps[0].outputs[0].startswith("error: tool 'compact'")
    assert not steps[0].compacted


def test_bash_is_offered_and_runs_by_default(tmp_path: Path) -> None:
    model = FakeModel([scripted(("bash", {"command": "eval 'echo ok'"}))])
    step = next(ExecutionLoop(model, "echo ok", Sandbox(tmp_path)))
    assert "bash" in [spec["function"]["name"] for spec in model.tools[0]]
    assert step.outputs == ["exit code 0\nok\n"]


def test_tool_line_is_printed_only_for_calls_that_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    list(ExecutionLoop(FakeModel([scripted(("write", {"path": "hi.txt", "content": "hello"}), ("nope", {})), "Giving up."]), "write hi.txt", Sandbox(tmp_path)))
    assert "tool " not in capsys.readouterr().out
    list(ExecutionLoop(FakeModel([scripted(("write", {"path": "hi.txt", "content": "hello"})), "Done."]), "write hi.txt", Sandbox(tmp_path)))
    assert "tool write" in capsys.readouterr().out


async def _generate_together(generate: Callable[..., AsyncIterator[SimpleNamespace]], hooks: tuple[Callable[[str], None], Callable[[], list[str]]], prompt: dict[str, list[int]], params_id: tuple[SamplingParams, str]) -> AsyncIterator[SimpleNamespace]:
    on_wait, get_waiting = hooks
    params, request_id = params_id
    on_wait(request_id)
    for _ in range(500):
        if len(get_waiting()) == 2:
            break
        await asyncio.sleep(0.01)
    assert len(get_waiting()) == 2, "the second chat never started"
    assert len(set(get_waiting())) == 2
    async for out in generate(prompt, params, request_id):
        yield out


def test_chats_from_threads_are_in_flight_together(portal: BlockingPortal) -> None:
    model = qwen(portal, ["</think>a", "</think>b"], 100000)
    generate, waiting = model.engine.generate, []
    model.engine.generate = lambda prompt, params, request_id: _generate_together(generate, (waiting.append, lambda: waiting), prompt, (params, request_id))
    with ThreadPoolExecutor(2) as pool:
        assert sorted(reply.content for reply, _ in pool.map(model, [[{"role": "user", "content": "hi"}], [{"role": "user", "content": "hi"}]], [[], []])) == ["a", "b"]


def test_model_helpers_are_private() -> None:
    assert not any(hasattr(Qwen9B, name) for name in ("cleanup", "ready", "sleep", "wake", "use"))
    assert not hasattr(Model, "use")
    assert not hasattr(HarnessWrapper, "is_ready")


def cli_stdout(cls: type[HarnessWrapper], text: str, structured: bool) -> str:
    events = [{"type": "thread.started"}, {"type": "item.completed", "item": {"type": "reasoning", "text": "thinking"}}, {"type": "item.completed", "item": {"type": "agent_message", "text": text}}, {"type": "turn.completed", "usage": {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 5}}]
    claude = {"type": "result", "is_error": False, "result": text, "usage": {"input_tokens": 2, "cache_creation_input_tokens": 3, "cache_read_input_tokens": 5, "output_tokens": 5}} | ({"result": "", "structured_output": json.loads(text)} if structured and text.startswith("{") else {})
    antigravity = [{"event": "step_update", "step_update": {"step_type": "user_input"}}, {"event": "step_update", "step_update": {"step_type": "agent_response"}}, {"event": "result", "result": {"status": "SUCCESS", "response": text, "usage": {"input_tokens": 10, "output_tokens": 5}}}]
    pi = [{"type": "message_end", "message": {"role": "assistant", "stopReason": "error", "errorMessage": "retrying"}}, {"type": "message_end", "message": {"role": "assistant", "stopReason": "stop", "content": [{"type": "thinking", "thinking": "thinking"}, {"type": "text", "text": text}], "usage": {"input": 10, "output": 5}}}]
    return "\n".join(map(json.dumps, next(out for base, out in {Codex: events, Claude: [{"type": "system"}, claude], Antigravity: antigravity, Pi: pi}.items() if issubclass(cls, base))))


def _cli_stub_source(cls: type[HarnessWrapper], log_file: Path, queue_file: Path, code: int) -> str:
    return cleandoc(f"""
        import json, os, stat, sys
        from pathlib import Path
        argv, cwd = [{cls.binary!r}, *sys.argv[1:]], os.getcwd()
        flag = "--output-schema" if {issubclass(cls, Codex)!r} else "--json-schema"
        schema = None
        if flag in argv:
            arg = argv[argv.index(flag) + 1]
            schema = json.loads(arg if {issubclass(cls, Claude)!r} else Path(cwd, arg).read_text())
        stdin_devnull = stat.S_ISCHR(os.fstat(0).st_mode)
        stdin_text = None if stdin_devnull else sys.stdin.read()
        file = Path(cwd, "instructions.md")
        instructions = json.loads(stdin_text)["message"]["content"] if {issubclass(cls, Antigravity)!r} else (file.read_text() if file.exists() else (stdin_text or ""))
        with open({str(log_file)!r}, "a") as log:
            log.write(json.dumps({{"command": argv, "instructions": instructions, "options": {{"cwd": cwd, "session_leader": os.getsid(0) == os.getpid(), "stdin_devnull": stdin_devnull, "input": stdin_text, "schema": schema}}}}) + "\\n")
        pending = json.loads(Path({str(queue_file)!r}).read_text())
        pair = pending.pop(0)
        Path({str(queue_file)!r}).write_text(json.dumps(pending))
        sys.stdout.write(pair[1 if schema is not None else 0])
        sys.stderr.write("boom")
        sys.exit({code!r})
    """)


@contextmanager
def _traced_popen(log_file: Path, on_lines: Callable[[list[str], threading.Thread], None], command: list[str], **kwargs: Any) -> Iterator[Any]:
    caller = threading.current_thread()
    try:
        with stub_only_popen(command, **kwargs) as process:
            yield process
    finally:
        on_lines(log_file.read_text().splitlines(), caller)


def fake_cli[T: HarnessWrapper](tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[T], replies: list[str], code: int = 0, *, raw: bool = False, **kwargs: Any) -> tuple[T, list[tuple[list[str], str, dict[str, Any]]]]:
    state = Path(tempfile.mkdtemp(dir=tmp_path))
    bin_dir, host_home, queue_file, log_file = state / "bin", state / "host_home", state / "replies.json", state / "runs.jsonl"
    bin_dir.mkdir()
    host_home.mkdir()
    queue_file.write_text(json.dumps([[text, text] if raw else [cli_stdout(cls, text, False), cli_stdout(cls, text, True)] for text in replies]))
    log_file.write_text("")
    script = bin_dir / cls.binary
    script.write_text(f"#!{sys.executable}\n{_cli_stub_source(cls, log_file, queue_file, code)}\n")
    script.chmod(0o755)
    register_stub(script)
    monkeypatch.setenv("HOME", str(host_home))
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', os.defpath)}")
    for var in (*Antigravity.auth_env, *Claude.auth_env, *Codex.auth_env, *Pi.auth_env, "CODEX_HOME", "PI_CODING_AGENT_DIR", "CLAUDE_CONFIG_DIR", "ANTIGRAVITY_APP_DATA_DIR", "JETSKI_APP_DATA_DIR", "CLOUDSDK_CONFIG"):
        monkeypatch.delenv(var, raising=False)
    model, runs, seen = cls(**kwargs), [], []
    on_lines = lambda lines, caller: [runs.append((item["command"], item["instructions"], item["options"] | {"thread": caller})) or seen.append(1) for item in map(json.loads, lines[len(seen) :])]
    monkeypatch.setattr("tiny_harness.llms.model.Popen", lambda command, **kwargs: _traced_popen(log_file, on_lines, command, **kwargs))
    return model, runs


def _cli_models() -> dict[str, tuple[type[HarnessWrapper], dict[str, Any], str, int]]:
    return {"antigravity-carbon-high": (Antigravity, {"model": "gemini-4-carbon", "reasoning_effort": "high"}, "gemini-4-carbon-high", 65536), "antigravity-carbon-low": (Antigravity, {"model": "gemini-4-carbon", "reasoning_effort": "low"}, "gemini-4-carbon-low", 65536), "antigravity-carbon-medium": (Antigravity, {"model": "gemini-4-carbon", "reasoning_effort": "medium"}, "gemini-4-carbon-medium", 65536), "antigravity-hydrogen-high": (Antigravity, {"model": "gemini-4-hydrogen", "reasoning_effort": "high"}, "gemini-4-hydrogen-high", 65536), "antigravity-hydrogen-low": (Antigravity, {"model": "gemini-4-hydrogen", "reasoning_effort": "low"}, "gemini-4-hydrogen-low", 65536), "antigravity-hydrogen-medium": (Antigravity, {"model": "gemini-4-hydrogen", "reasoning_effort": "medium"}, "gemini-4-hydrogen-medium", 65536), "antigravity-hydrogen-xhigh": (Antigravity, {"model": "gemini-4-hydrogen", "reasoning_effort": "xhigh"}, "gemini-4-hydrogen-xhigh", 65536), "antigravity-neon-high": (Antigravity, {"model": "gemini-4-neon", "reasoning_effort": "high"}, "gemini-4-neon-high", 65536), "antigravity-neon-low": (Antigravity, {"model": "gemini-4-neon", "reasoning_effort": "low"}, "gemini-4-neon-low", 65536), "antigravity-neon-medium": (Antigravity, {"model": "gemini-4-neon", "reasoning_effort": "medium"}, "gemini-4-neon-medium", 65536), "antigravity-neon-xhigh": (Antigravity, {"model": "gemini-4-neon", "reasoning_effort": "xhigh"}, "gemini-4-neon-xhigh", 65536), "claude-fable": (Claude, {"model": "claude-fable-5-2"}, "claude-fable-5-2", 1000000), "claude-haiku": (Claude, {"model": "claude-haiku-5-5"}, "claude-haiku-5-5", 1000000), "claude-opus": (Claude, {"model": "claude-opus-5-5"}, "claude-opus-5-5", 1000000), "claude-sonnet": (Claude, {"model": "claude-sonnet-5-5"}, "claude-sonnet-5-5", 1000000), "codex-astra": (Codex, {"model": "gpt-6.2-astra"}, "gpt-6.2-astra", 272000), "codex-luna": (Codex, {"model": "gpt-6-luna"}, "gpt-6-luna", 272000), "codex-sol": (Codex, {"model": "gpt-6.2-sol"}, "gpt-6.2-sol", 500000), "codex-terra": (Codex, {"model": "gpt-6.1-terra"}, "gpt-6.1-terra", 500000), "pi-astra-low": (Pi, {"model": "gpt-6.3-astra", "reasoning_effort": "low"}, "gpt-6.3-astra", 1_050_000)}


def _assert_cli_launch(cls: type[HarnessWrapper], name: str, slug: str, command: list[str], instructions: str, options: dict[str, Any]) -> None:
    assert command[0] == ("agy" if issubclass(cls, Antigravity) else name.partition("-")[0]) and options["session_leader"] and not Path(options["cwd"]).exists() and "-C" not in command
    instruction_file = f"{options['cwd']}/instructions.md"
    assert instructions not in command
    assert options["stdin_devnull"] == (not issubclass(cls, (Antigravity, Pi)))
    assert (options["input"] is not None) == issubclass(cls, (Antigravity, Pi))
    args = set(zip(command, command[1:]))
    if issubclass(cls, Codex):
        disabled = {value for flag, value in args if flag == "--disable"}
        assert disabled == {"apps", "browser_use", "browser_use_external", "code_mode", "code_mode_host", "code_mode_only", "computer_use", "goals", "hooks", "image_generation", "multi_agent", "multi_agent_v2", "plugins", "shell_tool", "sleep_tool", "tool_suggest", "unified_exec", "view_image"}
        assert {"exec", "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check", "--no-subagents"} <= set(command)
        catalog_file = str(Path(options["cwd"]).parent / "tmp" / "model_catalog.json")
        assert {("-m", slug), ("-c", f"model_catalog_json={json.dumps(catalog_file)}"), ("-c", f"model_instructions_file={json.dumps(instruction_file)}"), ("-s", "read-only"), ("-c", 'web_search="disabled"'), ("-c", 'approval_policy="never"'), ("-c", "include_permissions_instructions=false"), ("-c", "include_environment_context=false"), ("-c", 'model_reasoning_effort="xhigh"')} <= args
    elif issubclass(cls, Claude):
        assert {"-p", "--verbose", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"} <= set(command)
        assert {("--model", slug), ("--output-format", "stream-json"), ("--system-prompt-file", instruction_file), ("--tools", ""), ("--setting-sources", "")} <= args
    elif issubclass(cls, Pi):
        assert {"-p", "--no-tools", "--no-extensions", "--no-mcp", "--no-session", "--no-skills", "--no-context-files", "--no-prompt-templates"} <= set(command)
        assert {("--provider", "openai"), ("--model", slug), ("--thinking", "low"), ("--mode", "json")} <= args
    else:
        assert issubclass(cls, Antigravity)
        assert {"-p=", "--sandbox", "--disable-slash-commands"} <= set(command)
        assert {("--model", slug), ("--input-format", "stream-json"), ("--output-format", "stream-json")} <= args
        assert json.loads(command[command.index("--settings") + 1]) == {"toolPermission": "strict", "permissions": {"deny": ["command(*)", "read_file(*)", "write_file(*)", "read_url(*)", "execute_url(*)", "mcp(*)"]}}


@pytest.mark.parametrize("name", _cli_models())
def test_a_cli_proposes_calls_that_the_harness_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    write = json.dumps({"content": "writing", "calls": [{"name": "write", "arguments": json.dumps({"path": "hi.txt", "content": "hello"})}]})
    cls, kwargs, slug, context = _cli_models()[name]
    work = tmp_path / "work"
    work.mkdir()
    model, runs = fake_cli(tmp_path, monkeypatch, cls, [write, json.dumps({"content": "Done.", "calls": []})], **kwargs)
    assert model.context_window == context and model.max_prompt_tokens == context - (128_000 if cls is Pi else 32768)
    steps = list(ExecutionLoop(model, "write hi.txt", Sandbox(work), tools=[Write]))
    assert (work / "hi.txt").read_text() == "hello"
    assert [step.reply.calls for step in steps] == [[("write", {"path": "hi.txt", "content": "hello"})], []]
    assert json.loads(steps[0].reply.content) == json.loads(write) and steps[1].error is None
    reasoning = "thinking" if issubclass(cls, (Codex, Pi)) else ""
    assert steps[0].reply == Reply(reasoning, steps[0].reply.content, steps[0].reply.calls, {"prompt_tokens": len(runs[0][1].encode()) // 3, "completion_tokens": 5})
    for command, instructions, options in runs:
        _assert_cli_launch(cls, name, slug, command, instructions, options)
    _, instructions, _ = runs[1]
    sent = json.loads(instructions.partition("\n\n")[2])
    call_schema = {"type": "object", "properties": {"name": {"type": "string"}, "arguments": {"type": "string"}}, "required": ["name", "arguments"], "additionalProperties": False}
    expected_schema = {"type": "object", "properties": {"content": {"type": "string"}, "calls": {"type": "array", "items": call_schema}}, "required": ["content", "calls"], "additionalProperties": False}
    assert all(json.dumps(expected_schema) in prompt if issubclass(cls, Pi) else options["schema"] == expected_schema for _, prompt, options in runs)
    assert Write.spec in sent["tools"] and all(message.keys() == {"role", "content"} for message in sent["messages"])
    assert sent["messages"][-1]["content"] == meter("wrote 5 characters to hi.txt", steps[0].reply.usage["prompt_tokens"] + 5, model.max_prompt_tokens)


@pytest.mark.parametrize("cls", [Codex, Claude, Antigravity, Pi])
@pytest.mark.parametrize("text", ['{"content": "", "calls": [{"name": "write", "arguments": "{bad"}]}', '{"content": "", "calls": [{"name": "write", "arguments": "[1]"}]}', '{"content": ""}', '{"content": "", "calls": [{"name": 1, "arguments": "{}"}]}', '{"content": "", "calls": [{"name": "write", "arguments": 1}]}', '{"content": "", "calls": "write"}', "[]", ""])
def test_cli_calls_that_do_not_parse_run_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[HarnessWrapper], text: str) -> None:
    reply, error = fake_cli(tmp_path, monkeypatch, cls, [text])[0]([{"role": "user", "content": "hi"}], [Write.spec])
    assert error == "error: bad tool call format. none ran" and reply.calls == []


@pytest.mark.parametrize("cls", [Codex, Claude, Antigravity, Pi])
def test_a_cli_prompt_over_its_context_is_never_sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[HarnessWrapper]) -> None:
    model, runs = fake_cli(tmp_path, monkeypatch, cls, [])
    reply, error = model([{"role": "user", "content": "x" * 3 * model.max_prompt_tokens}], [])
    assert error == "error: context full. your last reply was dropped. call compact alone" and reply.usage["prompt_tokens"] > model.max_prompt_tokens and runs == []
    assert model.max_prompt_tokens == model.context_window - model.reserve
    with pytest.raises(AssertionError, match="prompt too long"):
        model([{"role": "user", "content": "x" * 3 * model.max_prompt_tokens}])


@pytest.mark.parametrize("name", _cli_models())
def test_a_cli_completes_plain_text_and_turns_failures_into_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    cls, kwargs, slug, _ = _cli_models()[name]
    model, runs = fake_cli(tmp_path, monkeypatch, cls, ["proof"], **kwargs)
    assert model([{"role": "user", "content": "prove it"}]) == "proof"
    command, instructions, options = runs[0]
    _assert_cli_launch(cls, name, slug, command, instructions, options)
    assert "--output-schema" not in command and "--json-schema" not in command and "prove it" in instructions and options["schema"] is None and "JSON schema:" not in instructions
    with pytest.raises(AssertionError, match=f"(?s){cls.binary} failed: .*boom"):
        fake_cli(tmp_path, monkeypatch, cls, ["x"], code=1, **kwargs)[0]([])
    reply, error = fake_cli(tmp_path, monkeypatch, cls, ["x"], code=1, **kwargs)[0]([], [])
    assert reply.calls == [] and re.fullmatch(f"(?s)error: {cls.binary} failed: .*boom", error or "")


def test_cli_backends_map_reasoning_effort_validate_and_isolate_instances(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    codex_m, codex_runs = fake_cli(tmp_path, monkeypatch, Codex, ["ok"], model="gpt-6.2-sol", reasoning_effort="medium")
    assert codex_m([{"role": "user", "content": "hi"}]) == "ok" and codex_m.context_window == 500000
    assert ("-c", 'model_reasoning_effort="medium"') in set(zip(codex_runs[0][0], codex_runs[0][0][1:]))
    claude_m, claude_runs = fake_cli(tmp_path, monkeypatch, Claude, ["ok"], model="claude-opus-5-5", reasoning_effort="max")
    assert claude_m([{"role": "user", "content": "hi"}]) == "ok" and ("--effort", "max") in set(zip(claude_runs[0][0], claude_runs[0][0][1:]))
    pi_off, pi_off_runs = fake_cli(tmp_path, monkeypatch, Pi, ["ok"], model="gpt-5.4", reasoning_effort="off")
    assert pi_off([{"role": "user", "content": "hi"}]) == "ok" and pi_off.context_window == 272000 and pi_off.reserve == 32768
    assert ("--thinking", "off") in set(zip(pi_off_runs[0][0], pi_off_runs[0][0][1:]))
    pi_min, pi_min_runs = fake_cli(tmp_path, monkeypatch, Pi, ["ok"], model="gpt-5.4", reasoning_effort="minimal")
    assert pi_min([{"role": "user", "content": "hi"}]) == "ok" and ("--thinking", "minimal") in set(zip(pi_min_runs[0][0], pi_min_runs[0][0][1:]))
    agy_m, agy_runs = fake_cli(tmp_path, monkeypatch, Antigravity, ["ok"], model="gemini-4-neon-medium")
    assert agy_m([{"role": "user", "content": "hi"}]) == "ok" and agy_m.reasoning_effort == "medium"
    assert ("--model", "gemini-4-neon-medium") in set(zip(agy_runs[0][0], agy_runs[0][0][1:]))
    assert pi_off.reasoning_effort == "off" and pi_min.reasoning_effort == "minimal"
    for cls, bad in ((Codex, {"model": ""}), (Codex, {"model": "--bad"}), (Claude, {"reasoning_effort": "a b"}), (Pi, {"model": "   "}), (Antigravity, {"model": "gemini-4-neon-medium", "reasoning_effort": "high"})):
        with pytest.raises(AssertionError):
            cls(**cast(Any, bad))


def _parse_cli(monkeypatch: pytest.MonkeyPatch, cls: type[HarnessWrapper], stdout: str) -> str:
    with monkeypatch.context() as mp, tempfile.TemporaryDirectory() as root:
        if cls is Pi:
            mp.setattr(Pi, "_stdout_bounds", lambda self, _instructions, _images: (self.max_output, bytes))
        model, _ = fake_cli(Path(root), mp, cls, [stdout], raw=True)
        return model([])


def test_pi_preserves_unicode_line_separators(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = cli_stdout(Pi, "a\u2028b", False).replace("\\u2028", "\u2028")
    assert _parse_cli(monkeypatch, Pi, reply) == "a\u2028b"


@pytest.mark.parametrize("event", [{"type": "tool_execution_start"}, {"type": "message_end", "message": {"role": "assistant", "stopReason": "stop", "content": [{"type": "toolCall"}]}}])
def test_pi_rejects_tools_before_a_successful_retry(monkeypatch: pytest.MonkeyPatch, event: dict[str, Any]) -> None:
    with pytest.raises(AssertionError, match="it used its own tools"):
        _parse_cli(monkeypatch, Pi, f"  {json.dumps(event)}\n{cli_stdout(Pi, 'ok', False)}")


@pytest.mark.parametrize(("event", "error"), [({"type": "message_end", "message": {"role": "assistant", "stopReason": "error", "errorMessage": "quota"}}, "pi failed: .*quota"), ({"type": "message_end", "message": {"role": "assistant", "stopReason": "length"}}, "pi failed: .*length"), ({"type": "message_end", "message": {"role": "assistant", "stopReason": "toolUse", "content": [{"type": "toolCall", "name": "bash"}]}}, "pi failed: it used its own tools"), ({"type": "tool_execution_start", "toolName": "bash"}, "pi failed: it used its own tools"), ({"type": "agent_end", "messages": []}, "pi failed:")])
def test_pi_fails_on_an_incomplete_response_or_its_own_tools(monkeypatch: pytest.MonkeyPatch, event: dict[str, Any], error: str) -> None:
    with pytest.raises(AssertionError, match=error):
        _parse_cli(monkeypatch, Pi, json.dumps(event))


@pytest.mark.parametrize(("stdout", "error"), [('{"type": "turn.failed", "error": {"message": "quota"}}', "codex failed: .*quota"), ('{"type": "item.completed", "item": {"type": "command_execution"}}\n{"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}}', "codex failed: it used its own tools")])
def test_codex_fails_on_a_failed_turn_or_its_own_tools(monkeypatch: pytest.MonkeyPatch, stdout: str, error: str) -> None:
    with pytest.raises(AssertionError, match=f"(?s){error}"):
        _parse_cli(monkeypatch, Codex, stdout)


def test_codex_may_plan_with_a_todo_list(monkeypatch: pytest.MonkeyPatch) -> None:
    stdout = '{"type": "item.completed", "item": {"type": "todo_list", "items": []}}\n{"type": "item.completed", "item": {"type": "agent_message", "text": "hi"}}\n{"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}}'
    assert _parse_cli(monkeypatch, Codex, stdout) == "hi"


@pytest.mark.parametrize(("stdout", "error"), [('{"type": "result", "is_error": true, "result": "rate limited"}', "claude failed: .*rate limited"), ('{"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "bash"}]}}\n{"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "StructuredOutput"}]}}\n{"type": "result", "is_error": false, "structured_output": {"content": "", "calls": []}}', r"claude failed: it called \['bash'\] itself")])
def test_claude_fails_on_an_error_result_or_a_tool_it_called_itself(monkeypatch: pytest.MonkeyPatch, stdout: str, error: str) -> None:
    with pytest.raises(AssertionError, match=error):
        _parse_cli(monkeypatch, Claude, stdout)


@pytest.mark.parametrize(("stdout", "error"), [('{"event": "result", "result": {"status": "ERROR", "response": "", "error": "empty prompt"}}', "antigravity failed: .*empty prompt"), ('{"event": "step_update", "step_update": {"step_type": "run_command"}}\n{"event": "result", "result": {"status": "SUCCESS", "response": "", "usage": {"input_tokens": 1, "output_tokens": 1}}}', "antigravity failed: it used its own tools")])
def test_antigravity_fails_on_an_error_result_or_its_own_tools(monkeypatch: pytest.MonkeyPatch, stdout: str, error: str) -> None:
    with pytest.raises(AssertionError, match=error):
        _parse_cli(monkeypatch, Antigravity, stdout)


def stuck_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: bool) -> Path:
    script = tmp_path / "codex"
    notify = 'sleep 0.1\nkill -INT "$PPID"' if interrupt else ""
    script.write_text(f'#!/bin/sh\nsleep 60 &\necho "$! $PWD" >> "$0.cwd"\n{notify}\nwait\n')
    script.chmod(0o700)
    register_stub(script)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ.get('PATH', os.defpath)}")
    return tmp_path / "codex.cwd"


def _pid_exited(cmdline: Path) -> bool:
    try:
        return not cmdline.read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return True


def assert_cli_cleanup(log: Path) -> None:
    (launch,) = log.read_text().splitlines()
    pid, cwd = launch.split(" ", 1)
    assert not Path(cwd).exists()
    cmdline = Path(f"/proc/{pid}/cmdline")
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if _pid_exited(cmdline):
            return
        time.sleep(0.02)
    assert False, f"child {pid} still alive"


@pytest.mark.parametrize("interrupt", [False, True])
def test_a_stuck_or_interrupted_cli_is_killed_with_its_children(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: bool) -> None:
    log = stuck_cli(tmp_path, monkeypatch, interrupt)
    model, start = Codex(timeout=1 + 60 * interrupt), time.monotonic()
    with pytest.raises(KeyboardInterrupt if interrupt else AssertionError, match="" if interrupt else "codex failed: timed out after 1 seconds"):
        model([])
    assert time.monotonic() - start < 4
    assert_cli_cleanup(log)


def openai_payload(*, text: str = "", refusal: str = "", status: str = "completed", incomplete_reason: str | None = None, error: dict[str, Any] | None = None, output: tuple[dict[str, Any], ...] | None = None, input_tokens: int = 100, output_tokens: int = 20) -> dict[str, Any]:
    if output is None:
        content: list[dict[str, Any]] = []
        if text:
            content.append({"type": "output_text", "text": text, "annotations": []})
        if refusal:
            content.append({"type": "refusal", "refusal": refusal})
        items: list[dict[str, Any]] = [{"id": "rs_1", "type": "reasoning", "summary": []}]
        if content:
            items.append({"id": "msg_1", "type": "message", "role": "assistant", "status": "completed", "content": content})
    else:
        items = list(output)
    payload: dict[str, Any] = {"id": "resp_1", "created_at": 0.0, "model": "gpt-5.4", "object": "response", "parallel_tool_calls": True, "tool_choice": "auto", "tools": [], "output": items, "status": status, "usage": {"input_tokens": input_tokens, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0}, "output_tokens": output_tokens, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": input_tokens + output_tokens}}
    if incomplete_reason is not None:
        payload["incomplete_details"] = {"reason": incomplete_reason}
    if error is not None:
        payload["error"] = error
    return payload


def _mock_openai_handler(on_req: Callable[[tuple[str, dict[str, str], dict[str, Any]]], None], pop_reply: Callable[[], dict[str, Any] | tuple[int, dict[str, Any]] | httpx2.Response], request: httpx2.Request) -> httpx2.Response:
    on_req((str(request.url), dict(request.headers), json.loads(request.content.decode())))
    reply = pop_reply()
    if isinstance(reply, httpx2.Response):
        return reply
    status, body = reply if isinstance(reply, tuple) else (200, reply)
    return httpx2.Response(status, json=body)


def _mock_openai_client(handler: Callable[[httpx2.Request], httpx2.Response], clients: list[openai_sdk.OpenAI] | None = None, **kwargs: Any) -> openai_sdk.OpenAI:
    sdk = openai_sdk.OpenAI(**kwargs, http_client=httpx2.Client(transport=httpx2.MockTransport(handler)))
    assert sdk.max_retries > 0
    if clients is not None:
        list.append(clients, sdk)
    return sdk


def _patch_openai(monkeypatch: pytest.MonkeyPatch, replies: list[dict[str, Any] | tuple[int, dict[str, Any]] | httpx2.Response], *, token: str = "sk-test-token", clear_env: bool = True, clients: list[openai_sdk.OpenAI] | None = None) -> list[tuple[str, dict[str, str], dict[str, Any]]]:
    if clear_env:
        for var in ("OPENAI_MODEL", "OPENAI_REASONING_EFFORT", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_BASE_URL", "OPENAI_ADMIN_KEY", "OPENAI_WEBHOOK_SECRET", "OPENAI_CUSTOM_HEADERS"):
            monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", token)
    requests: list[tuple[str, dict[str, str], dict[str, Any]]] = []
    queue = list(replies)
    handler = lambda request: _mock_openai_handler(requests.append, lambda: queue.pop(0), request)
    monkeypatch.setattr(openai_mod, "OpenAIClient", lambda **kwargs: _mock_openai_client(handler, clients, **kwargs))
    return requests


def mock_openai(monkeypatch: pytest.MonkeyPatch, replies: list[dict[str, Any] | tuple[int, dict[str, Any]] | httpx2.Response], *, token: str = "sk-test-token", clear_env: bool = True, model: str | None = None) -> tuple[Openai, list[tuple[str, dict[str, str], dict[str, Any]]]]:
    requests = _patch_openai(monkeypatch, replies, token=token, clear_env=clear_env)
    if model is not None:
        monkeypatch.setenv("OPENAI_MODEL", model)
    return Openai(), requests


@pytest.mark.parametrize(("provider", "config"), [(Codex, {"timeout": 30}), (Qwen9B, {"max_tokens": 64})])
def test_prompt_constructor_configuration(monkeypatch: pytest.MonkeyPatch, provider: type[Model], config: dict[str, int]) -> None:
    events = []
    monkeypatch.setattr(provider, "__init__", lambda self, **kwargs: events.append(kwargs))
    monkeypatch.setattr(provider, "__exit__", lambda self, *_: events.append("closed"))
    monkeypatch.setattr(provider, "__call__", lambda self, messages, tools, *, response_grammar: (Reply(content=messages[0]["content"]), None))
    reply, error = provider("hello", **config)
    assert error is None and isinstance(reply, Reply) and reply.content == "hello"
    assert events == [config, "closed"]


def test_custom_model_positional_setup(monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[tuple[Any, ...]] = []
    monkeypatch.setattr(Codex, "__init__", lambda self, *, prompt: received.append((prompt,)))
    kw = Codex(prompt="setup")
    assert isinstance(kw, Codex) and received[-1] == ("setup",)
    monkeypatch.setattr(Codex, "__init__", lambda self, label, *values: received.append((label, values)))
    model = Codex("setup", 1, 2)
    assert isinstance(model, Codex) and received[-1] == ("setup", (1, 2))


def test_none_is_not_a_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Codex, "__init__", lambda self: None)
    with pytest.raises(TypeError):
        Codex(None)


def test_prompt_constructor_prompt(monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture) -> None:
    initial, requests = mock_openai(monkeypatch, [openai_payload(text=json.dumps({"content": "ok", "calls": []})) | {"model": "gpt-6.3-astra"}])
    initial.__exit__()
    close_spy = mocker.spy(Openai, "__exit__")
    reply, error = Openai("hi", model="gpt-6.3-astra", reasoning_effort="low")
    assert error is None and json.loads(reply.content) == {"content": "ok", "calls": []}
    assert len(requests) == 1 and '{"role": "user", "content": "hi"}' in requests[0][2]["input"]
    assert close_spy.call_count == 1 and close_spy.call_args.args[0].closed

    def fail(*args: Any, **kwargs: Any) -> None:
        assert False, "generation failed"

    monkeypatch.setattr(Openai, "__call__", fail)
    with pytest.raises(AssertionError, match="generation failed"):
        Openai("hi", model="gpt-6.3-astra", reasoning_effort="low")
    assert close_spy.call_count == 2 and close_spy.call_args.args[0].closed

    monkeypatch.setattr(Openai, "__call__", Mock(side_effect=RuntimeError("generation failed")))
    with pytest.raises(RuntimeError, match="generation failed"):
        Openai("hi", model="gpt-6.3-astra", reasoning_effort="low")
    assert close_spy.call_count == 3 and close_spy.call_args.args[0].closed


def _assert_openai_redacted_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    err_reply = (401, {"error": {"message": "bad key sk-test-token", "type": "invalid_request_error"}})
    fail_model, fail_requests = mock_openai(monkeypatch, [err_reply])
    with pytest.raises(AssertionError, match=r"openai failed:.*\[redacted\]") as exc:
        fail_model([{"role": "user", "content": "hi"}])
    assert "sk-test-token" not in str(exc.value) and exc.value.__context__ is None and "sk-test-token" not in "".join(traceback.format_exception(exc.value)) and len(fail_requests) == 1
    chat_model, chat_requests = mock_openai(monkeypatch, [err_reply])
    with pytest.raises(AssertionError, match=r"\[redacted\]") as exc:
        next(ExecutionLoop(chat_model, "hi", Sandbox(tmp_path), tools=[Write]))
    assert "sk-test-token" not in str(exc.value) and len(chat_requests) == 1
    prefix_model, _ = mock_openai(monkeypatch, [(401, {"error": {"message": "bad openai key", "type": "invalid_request_error"}})], token="openai")
    with pytest.raises(AssertionError, match=r"^openai failed: .*bad \[redacted\] key") as exc:
        prefix_model([{"role": "user", "content": "hi"}])
    assert exc.value.__context__ is None
    url_err_model, _ = mock_openai(monkeypatch, [])
    monkeypatch.setattr(Responses, "create", Mock(side_effect=httpx2.InvalidURL("bad url sk-test-token")))
    with pytest.raises(AssertionError, match=r"^openai failed: bad url \[redacted\]$") as exc:
        url_err_model([{"role": "user", "content": "hi"}])
    assert "sk-test-token" not in str(exc.value) and exc.value.__context__ is None and "sk-test-token" not in "".join(traceback.format_exception(exc.value))
    with pytest.raises(AssertionError) as exc:
        next(ExecutionLoop(url_err_model, "hi", Sandbox(tmp_path), tools=[Write]))
    assert str(exc.value) == "error: openai failed: bad url [redacted]"


def test_openai_uses_only_api_key_with_official_sdk(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for blank in (None, "", "   "):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False) if blank is None else monkeypatch.setenv("OPENAI_API_KEY", blank)
        with pytest.raises(AssertionError, match="OPENAI_API_KEY is not set"):
            Openai()
    for bad in ("sk-ü", "sk bad\nkey", "sk-test\x01key", "sk-test\x1bkey", "sk-test\x7fkey"):
        monkeypatch.setenv("OPENAI_API_KEY", bad)
        with pytest.raises(AssertionError, match="OPENAI_API_KEY is invalid") as exc:
            Openai()
        assert bad not in str(exc.value)
    model, requests = mock_openai(monkeypatch, [openai_payload(text="proof")], token="  sk-test-token  ")
    assert model.name == "openai" and model.max_prompt_tokens == 272000 - 32768 and model([{"role": "user", "content": "prove it"}]) == "proof"
    url, headers, body = requests[0]
    assert url == "https://api.openai.com/v1/responses" and headers["authorization"] == "Bearer sk-test-token"
    assert "openai-organization" not in headers and "openai-project" not in headers
    assert body["model"] == "gpt-5.4" and body["store"] is False and body["max_output_tokens"] == 32768 and body["reasoning"] == {"effort": "xhigh"} and "text" not in body
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example/v1")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-test")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-test")
    cfg_model, cfg_requests = mock_openai(monkeypatch, [openai_payload(text="ok")], clear_env=False)
    assert cfg_model([{"role": "user", "content": "hi"}]) == "ok"
    cfg_url, cfg_headers, _ = cfg_requests[0]
    assert cfg_url == "https://proxy.example/v1/responses" and cfg_headers["openai-organization"] == "org-test" and cfg_headers["openai-project"] == "proj-test"
    _assert_openai_redacted_errors(monkeypatch, tmp_path)


def test_openai_runs_multi_turn_tools_and_preserves_prose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    turn1 = json.dumps({"content": "writing", "calls": [{"name": "write", "arguments": json.dumps({"path": "hi.txt", "content": "hello"})}]})
    turn2 = json.dumps({"content": "", "calls": [{"name": "write", "arguments": json.dumps({"path": "a.txt", "content": "a"})}, {"name": "write", "arguments": json.dumps({"path": "b.txt", "content": "b"})}]})
    turn3 = json.dumps({"content": "Done.", "calls": []})
    model, requests = mock_openai(monkeypatch, [openai_payload(text=turn1, input_tokens=100, output_tokens=20), openai_payload(text=turn2, input_tokens=150, output_tokens=30), openai_payload(text=turn3, input_tokens=200, output_tokens=10)])
    steps = list(ExecutionLoop(model, "write files", Sandbox(tmp_path), tools=[Write]))
    assert (tmp_path / "hi.txt").read_text() == "hello" and (tmp_path / "a.txt").read_text() == "a" and (tmp_path / "b.txt").read_text() == "b"
    assert [len(step.reply.calls) for step in steps] == [1, 2, 0] and steps[-1].error is None and json.loads(steps[-1].reply.content) == {"content": "Done.", "calls": []}
    assert steps[0].reply.usage == {"prompt_tokens": 100, "completion_tokens": 20}
    fmt = requests[0][2]["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["name"] == "reply" and fmt["strict"] is True
    assert fmt["schema"]["required"] == ["content", "calls"] and fmt["schema"]["additionalProperties"] is False
    sent1 = json.loads(requests[1][2]["input"].partition("\n\n")[2])
    assert sent1["messages"][-1]["content"] == meter("wrote 5 characters to hi.txt", 120, model.max_prompt_tokens)

    phased = ({"id": "msg_1", "type": "message", "role": "assistant", "status": "completed", "phase": "commentary", "content": [{"type": "output_text", "text": "Planning...", "annotations": []}]}, {"id": "msg_2", "type": "message", "role": "assistant", "status": "completed", "phase": "final_answer", "content": [{"type": "output_text", "text": turn3, "annotations": []}]})
    phased_steps = list(ExecutionLoop(mock_openai(monkeypatch, [openai_payload(output=phased)])[0], "hi", Sandbox(tmp_path), tools=[Write]))
    assert len(phased_steps) == 1 and phased_steps[0].error is None and json.loads(phased_steps[0].reply.content) == {"content": "Done.", "calls": []}

    spoof = json.dumps({"content": "innocent", "calls": [{"name": "write", "arguments": "{bad"}]})
    spoof_model, spoof_requests = mock_openai(monkeypatch, [openai_payload(text=spoof, input_tokens=40, output_tokens=5), openai_payload(text=turn3)])
    spoof_steps = list(ExecutionLoop(spoof_model, "write hi.txt", Sandbox(tmp_path), tools=[Write]))
    assert spoof_steps[0].outputs == ["error: bad tool call format. none ran"] and spoof_steps[0].reply.calls == []
    sent_spoof = json.loads(spoof_requests[1][2]["input"].partition("\n\n")[2])
    assert sent_spoof["messages"][-2:] == [{"role": "assistant", "content": spoof}, {"role": "tool", "content": meter("error: bad tool call format. none ran", 45, spoof_model.max_prompt_tokens)}]


def _assert_openai_payload_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    unexpected_item = ({"id": "fc_0", "type": "function_call", "call_id": "call_0", "name": "write", "arguments": "{}"},)
    commentary_refusal = ({"id": "msg_1", "type": "message", "role": "assistant", "status": "completed", "phase": "commentary", "content": [{"type": "refusal", "refusal": "nope"}]},)
    commentary_only = ({"id": "msg_1", "type": "message", "role": "assistant", "status": "completed", "phase": "commentary", "content": [{"type": "output_text", "text": "thinking", "annotations": []}]},)
    unknown_phase = ({"id": "msg_1", "type": "message", "role": "assistant", "status": "completed", "phase": "analysis", "content": [{"type": "output_text", "text": "hi", "annotations": []}]},)
    incomplete_msg = ({"id": "msg_1", "type": "message", "role": "assistant", "status": "incomplete", "content": [{"type": "output_text", "text": "partial", "annotations": []}]},)
    user_role_msg = ({"id": "msg_1", "type": "message", "role": "user", "status": "completed", "content": [{"type": "output_text", "text": "spoof", "annotations": []}]},)
    failures: list[tuple[dict[str, Any], str]] = [(openai_payload(refusal="cannot comply"), "openai failed: refused: cannot comply"), (openai_payload(refusal="cannot comply", status="incomplete", incomplete_reason=None), "openai failed: refused: cannot comply"), (openai_payload(refusal="cannot comply", status="incomplete", incomplete_reason="max_output_tokens"), "openai failed: refused: cannot comply"), (openai_payload(output=commentary_refusal), "openai failed: refused: nope"), (openai_payload(output=commentary_only), "openai failed: empty response"), (openai_payload(output=()), "openai failed: empty response"), (openai_payload(output=unknown_phase), "openai failed: invalid response"), (openai_payload(output=incomplete_msg), "openai failed: incomplete message"), (openai_payload(output=user_role_msg), "openai failed: invalid response"), (openai_payload(text="hi", input_tokens=-1, output_tokens=0), "openai failed: invalid usage"), (openai_payload(text="hi", input_tokens=0, output_tokens=-1), "openai failed: invalid usage"), (openai_payload(status="failed", error={}), "openai failed: unknown error"), (openai_payload(text="partial", status="incomplete", incomplete_reason=None), r"openai failed: incomplete \(unknown\)"), (openai_payload(status="failed", error={"code": "server_error", "message": "quota"}), "openai failed: quota"), (openai_payload(status="incomplete", incomplete_reason="content_filter"), r"openai failed: incomplete \(content_filter\)"), (openai_payload(output=unexpected_item), "openai failed: unexpected output item ResponseFunctionToolCall")]
    for payload, pattern in failures:
        with pytest.raises(AssertionError, match=pattern):
            mock_openai(monkeypatch, [payload])[0]([{"role": "user", "content": "hi"}])
        reply, error = mock_openai(monkeypatch, [payload])[0]([{"role": "user", "content": "hi"}], [Write.spec])
        assert reply.calls == [] and error is not None and re.fullmatch(f"error: {pattern}", error)


def _assert_openai_malformed_and_truncation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    malformed_200s: list[tuple[httpx2.Response, str]] = [(httpx2.Response(200, headers={"content-type": "text/html"}, text="<html>err sk-test-token</html>"), "openai failed: invalid response"), (httpx2.Response(200, headers={"content-type": "application/json"}, text="{truncated"), "openai failed: "), (httpx2.Response(200, json={"status": "failed", "error": {"code": "server_error", "message": "quota"}}), "openai failed: quota"), (httpx2.Response(200, json={"status": "completed", "output": [], "usage": {"input_tokens": None, "output_tokens": None}}), "openai failed: invalid usage"), (httpx2.Response(200, json={"status": "completed", "output": [{"id": "msg_1", "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "unknown_block"}]}]}), "openai failed: unexpected output content")]
    for raw_reply, pattern in malformed_200s:
        with pytest.raises(AssertionError, match=pattern) as exc:
            mock_openai(monkeypatch, [raw_reply])[0]([{"role": "user", "content": "hi"}])
        assert "sk-test-token" not in str(exc.value) and exc.value.__context__ is None and "sk-test-token" not in "".join(traceback.format_exception(exc.value))
        reply, error = mock_openai(monkeypatch, [raw_reply])[0]([{"role": "user", "content": "hi"}], [Write.spec])
        assert reply.calls == [] and error is not None and pattern in error and "sk-test-token" not in error
    cut = openai_payload(text="partial", status="incomplete", incomplete_reason="max_output_tokens", input_tokens=100, output_tokens=50)
    with pytest.raises(AssertionError, match="openai failed: reply cut off"):
        mock_openai(monkeypatch, [cut])[0]([{"role": "user", "content": "hi"}])
    cut_model, _ = mock_openai(monkeypatch, [cut, openai_payload(text=json.dumps({"content": "Recovered.", "calls": []}))])
    cut_steps = list(ExecutionLoop(cut_model, "write hi.txt", Sandbox(tmp_path), tools=[Write]))
    assert cut_steps[0].outputs == ["error: reply cut off. think less"] and json.loads(cut_steps[1].reply.content) == {"content": "Recovered.", "calls": []}
    for bad_text in ("{bad", '{"content": "", "calls": [{"name": "write", "arguments": "[1]"}]}', '{"content": "", "calls": [{"name": "", "arguments": "{}"}]}', '{"content": "", "calls": [{"name": "write", "arguments": "{}", "extra": 1}]}', '{"content": ""}', '{"content": "", "calls": [], "extra": 1}', '{"content": 1, "calls": []}', '{"content": "", "calls": [{"name": 1, "arguments": "{}"}]}', '{"content": "", "calls": [{"name": "write", "arguments": {}}]}'):
        bad_model, _ = mock_openai(monkeypatch, [openai_payload(text=bad_text), openai_payload(text=json.dumps({"content": "Fixed.", "calls": []}))])
        bad_steps = list(ExecutionLoop(bad_model, "write hi.txt", Sandbox(tmp_path), tools=[Write]))
        assert bad_steps[0].outputs == ["error: bad tool call format. none ran"] and bad_steps[0].reply.calls == [] and json.loads(bad_steps[1].reply.content) == {"content": "Fixed.", "calls": []}


def test_openai_handles_errors_refusals_truncation_and_context_limits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    model, requests = mock_openai(monkeypatch, [])
    big = [{"role": "user", "content": "x" * 3 * model.max_prompt_tokens}]
    reply, error = model(big, [])
    assert error == "error: context full. your last reply was dropped. call compact alone" and reply.usage["prompt_tokens"] > model.max_prompt_tokens and requests == []
    with pytest.raises(AssertionError, match="prompt too long"):
        model(big)
    overflow = (400, {"error": {"message": "too long sk-test-token", "type": "invalid_request_error", "code": "context_length_exceeded"}})
    reply, error = mock_openai(monkeypatch, [overflow])[0]([{"role": "user", "content": "hi"}], [])
    assert error == "error: context full. your last reply was dropped. call compact alone" and reply.usage["prompt_tokens"] > model.max_prompt_tokens
    with pytest.raises(AssertionError, match=r"openai failed:.*\[redacted\]") as exc:
        mock_openai(monkeypatch, [overflow])[0]([{"role": "user", "content": "hi"}])
    assert "sk-test-token" not in str(exc.value) and exc.value.__context__ is None and "sk-test-token" not in "".join(traceback.format_exception(exc.value))
    write_call = json.dumps({"content": "writing", "calls": [{"name": "write", "arguments": json.dumps({"path": "c.txt", "content": "ok"})}]})
    compact_call = json.dumps({"content": "compacting", "calls": [{"name": "compact", "arguments": json.dumps({"summary": "wrote c.txt"})}]})
    compact_model, _ = mock_openai(monkeypatch, [openai_payload(text=write_call), overflow, openai_payload(text=compact_call), openai_payload(text=json.dumps({"content": "Done.", "calls": []}))])
    compact_steps = list(ExecutionLoop(compact_model, "work", Sandbox(tmp_path), tools=[Write, Compact]))
    assert compact_steps[1].outputs == ["error: context full. your last reply was dropped. call compact alone"] and compact_steps[2].compacted and compact_steps[-1].error is None
    _assert_openai_payload_failures(monkeypatch)
    _assert_openai_malformed_and_truncation(monkeypatch, tmp_path)


def test_openai_selects_model_from_env_at_init(monkeypatch: pytest.MonkeyPatch) -> None:
    done = json.dumps({"content": "Done.", "calls": []})
    for raw in (None, "", "   ", "  gpt-5.4  "):
        model, requests = mock_openai(monkeypatch, [openai_payload(text="proof"), openai_payload(text=done)], model=raw)
        monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")
        assert model([{"role": "user", "content": "hi"}]) == "proof"
        reply, error = model([{"role": "user", "content": "hi"}], [Write.spec])
        assert reply.calls == [] and error is None
        complete_body, chat_body = requests[0][2], requests[1][2]
        for body in (complete_body, chat_body):
            assert body["model"] == "gpt-5.4" and body["max_output_tokens"] == 32768 and body["reasoning"] == {"effort": "xhigh"} and body["store"] is False
        assert "text" not in complete_body and chat_body["text"]["format"]["schema"]["required"] == ["content", "calls"]

    write_reply = json.dumps({"content": "writing", "calls": [{"name": "write", "arguments": json.dumps({"path": "hi.txt", "content": "hello"})}]})
    custom, custom_requests = mock_openai(monkeypatch, [openai_payload(text="proof"), openai_payload(text=write_reply)], model="  gpt-4.1-mini  ")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-5.4")
    assert custom([{"role": "user", "content": "hi"}]) == "proof"
    reply, error = custom([{"role": "user", "content": "hi"}], [Write.spec])
    assert reply.calls == [("write", {"path": "hi.txt", "content": "hello"})] and error is None
    complete_body, chat_body = custom_requests[0][2], custom_requests[1][2]
    for body in (complete_body, chat_body):
        assert body["model"] == "gpt-4.1-mini" and body["store"] is False and "reasoning" not in body and "max_output_tokens" not in body
    assert "text" not in complete_body and chat_body["text"]["format"]["schema"]["required"] == ["content", "calls"]


@pytest.mark.parametrize("effort", ["none", "minimal", "low", "medium", "high", "xhigh", "max"])
def test_openai_explicit_model_and_efforts(monkeypatch: pytest.MonkeyPatch, effort: Any) -> None:
    done = json.dumps({"content": "Done.", "calls": []})
    requests = _patch_openai(monkeypatch, [openai_payload(text="proof") | {"model": "gpt-test-2026-05-01"}, openai_payload(text=done) | {"model": "gpt-test-2026-05-01"}])
    log: list[dict[str, Any]] = []
    with Openai(model="  gpt-test  ", reasoning_effort=effort, sample_log=log) as model:
        assert model.model == "gpt-test" and model.reasoning_effort == effort
        assert model([{"role": "user", "content": "hi"}]) == "proof"
        reply, err = model([{"role": "user", "content": "hi"}], [Write.spec])
    assert err is None and reply.model == "gpt-test-2026-05-01"
    assert all(url == "https://api.openai.com/v1/responses" for url, _, _ in requests)
    assert all(body["model"] == "gpt-test" and body["reasoning"] == {"effort": effort} and body["max_output_tokens"] == 32768 and body["store"] is False for _, _, body in requests)
    assert [entry["reasoning_effort"] for entry in log] == [effort, effort] and [entry["model"] for entry in log] == ["gpt-test-2026-05-01", "gpt-test-2026-05-01"]


def test_openai_explicit_model_arbitrary_ids_and_service_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    done = json.dumps({"content": "Done.", "calls": []})
    for req_model, resp_model in (("gpt-6.3-astra-2026-05-01", "gpt-6.3-astra-2026-05-01"), ("o3", "o3-2025-04-16"), ("future-model-2029", "future-model-2029-2029-01-01")):
        requests = _patch_openai(monkeypatch, [openai_payload(text=done) | {"model": resp_model}])
        with Openai(model=req_model, reasoning_effort="max") as model:
            reply, err = model([{"role": "user", "content": "hi"}], [])
        assert err is None and reply.model == resp_model and requests[0][2]["model"] == req_model and requests[0][2]["reasoning"] == {"effort": "max"}
    _patch_openai(monkeypatch, [(400, {"error": {"message": "unsupported effort sk-test-token", "type": "invalid_request_error"}})])
    with Openai(model="gpt-6.3-astra", reasoning_effort="none") as model:
        reply, err = model([{"role": "user", "content": "hi"}], [])
    assert err is not None and "[redacted]" in err and "sk-test-token" not in err and reply.model is None


def test_openai_explicit_model_omits_effort_pins_and_validates_response(monkeypatch: pytest.MonkeyPatch) -> None:
    done = json.dumps({"content": "Done.", "calls": []})
    for target in ("gpt-6.3-astra", "gpt-5.4"):
        requests = _patch_openai(monkeypatch, [openai_payload(text="ok") | {"model": f"{target}-2026-05-01"}, openai_payload(text=done) | {"model": f"{target}-2026-05-01"}])
        monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example/v1")
        monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")
        monkeypatch.setenv("OPENAI_REASONING_EFFORT", "bogus")
        log: list[dict[str, Any]] = []
        with Openai(model=target, sample_log=log) as model:
            assert model.reasoning_effort is None and model([{"role": "user", "content": "hi"}]) == "ok"
            reply, err = model([{"role": "user", "content": "hi"}], [Write.spec])
        assert err is None and reply.model == f"{target}-2026-05-01"
        assert all(url == "https://api.openai.com/v1/responses" and body["model"] == target and "reasoning" not in body and body["max_output_tokens"] == 32768 for url, _, body in requests)
        assert [entry["reasoning_effort"] for entry in log] == [None, None]
    for req_model, bad_model in (("gpt-6.3-astra", None), ("gpt-6.3-astra", "gpt-5.4-2026-03-05"), ("gpt-6.3-astra", "gpt-6.3-astra-mini"), ("gpt-6.3-astra-2026-05-01", "gpt-6.3-astra-2026-05-01-2026-05-02")):
        _patch_openai(monkeypatch, [openai_payload(text="ok") | {"model": bad_model}, openai_payload(text=done) | {"model": bad_model}])
        with Openai(model=req_model) as model:
            with pytest.raises(AssertionError, match="missing or unexpected OpenAI response model"):
                model([{"role": "user", "content": "hi"}])
            reply, err = model([{"role": "user", "content": "hi"}], [])
            assert err == "error: openai failed: missing or unexpected OpenAI response model" and reply.model is None


def test_openai_prompt_shorthand_and_validation(monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture) -> None:
    done = json.dumps({"content": "ok", "calls": []})
    schema: dict[str, Any] = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
    clients: list[openai_sdk.OpenAI] = []
    requests = _patch_openai(monkeypatch, [openai_payload(text=done) | {"model": "gpt-6.3-astra"}, openai_payload(text=done) | {"model": "gpt-6.3-astra"}, openai_payload(text='{"ok": true}') | {"model": "gpt-6.3-astra"}], clients=clients)
    close_spy = mocker.spy(Openai, "__exit__")
    log: list[dict[str, Any]] = []
    reply1, err1 = Openai("hi", model="gpt-6.3-astra", reasoning_effort="high", max_output_tokens=1024, max_retries=0, sample_log=log)
    reply2, err2 = Openai(prompt="hi", model="gpt-6.3-astra", sample_log=log)
    reply3, err3 = Openai("hi", [], response_grammar=schema, model="gpt-6.3-astra", reasoning_effort="medium")
    assert err1 is None and err2 is None and err3 is None and reply1.model == "gpt-6.3-astra" and reply2.model == "gpt-6.3-astra" and reply3.content == '{"ok": true}'
    assert close_spy.call_count == 3 and clients[0].max_retries == 0 and requests[0][2]["max_output_tokens"] == 1024 and requests[0][2]["reasoning"] == {"effort": "high"} and "reasoning" not in requests[1][2] and requests[2][2]["reasoning"] == {"effort": "medium"}
    assert [entry["reasoning_effort"] for entry in log] == ["high", None]
    for bad_kwargs in ({"model": ""}, {"model": "   "}, {"model": cast(Any, 123)}, {"reasoning_effort": cast(Any, "ultra")}, {"reasoning_effort": cast(Any, "")}, {"reasoning_effort": cast(Any, "HIGH")}, {"reasoning_effort": cast(Any, " high ")}, {"reasoning_effort": cast(Any, 123)}, {"max_output_tokens": 0}, {"max_output_tokens": -1}, {"max_output_tokens": 32769}, {"max_output_tokens": True}, {"max_retries": -1}, {"max_retries": True}):
        with pytest.raises(AssertionError):
            Openai(**bad_kwargs)
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "ultra")
    with pytest.raises(AssertionError, match="invalid OpenAI reasoning_effort"):
        Openai()


def test_openai_env_reasoning_effort_precedence_and_options(monkeypatch: pytest.MonkeyPatch) -> None:
    done = json.dumps({"content": "Done.", "calls": []})
    clients: list[openai_sdk.OpenAI] = []
    requests = _patch_openai(monkeypatch, [openai_payload(text="ok"), openai_payload(text=done), openai_payload(text=done), openai_payload(text=done)], clients=clients)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example/v1")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "  low  ")
    with Openai() as env_default:
        monkeypatch.setenv("OPENAI_REASONING_EFFORT", "high")
        assert env_default([{"role": "user", "content": "hi"}]) == "ok"
    assert requests[0][0] == "https://proxy.example/v1/responses" and requests[0][2]["model"] == "gpt-5.4" and requests[0][2]["reasoning"] == {"effort": "low"} and requests[0][2]["max_output_tokens"] == 32768
    monkeypatch.setenv("OPENAI_MODEL", "gpt-6.3-astra")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "high")
    log: list[dict[str, Any]] = []
    with Openai(sample_log=log) as env_custom:
        assert env_custom([{"role": "user", "content": "hi"}], [])[1] is None
    assert requests[1][2]["model"] == "gpt-6.3-astra" and requests[1][2]["reasoning"] == {"effort": "high"} and "max_output_tokens" not in requests[1][2] and log[-1]["reasoning_effort"] == "high"
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "   ")
    with Openai(max_output_tokens=1024, max_retries=0, sample_log=log) as capped:
        assert capped.max_prompt_tokens == 272000 - 1024 and capped([{"role": "user", "content": "hi"}], [])[1] is None
    assert requests[2][2]["max_output_tokens"] == 1024 and "reasoning" not in requests[2][2] and clients[2].max_retries == 0 and log[-1]["reasoning_effort"] is None
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "bogus")
    with Openai(reasoning_effort="medium") as explicit_effort:
        assert explicit_effort([{"role": "user", "content": "hi"}], [])[1] is None
    assert requests[3][2]["reasoning"] == {"effort": "medium"}


def test_openai_pinned_env_and_instance_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    done = json.dumps({"content": "Done.", "calls": []})
    requests = _patch_openai(monkeypatch, [openai_payload(text=done) | {"model": "gpt-6.3-astra-2026-05-01"}, openai_payload(text=done) | {"model": "gpt-6.3-astra"}, openai_payload(text=done) | {"model": "gpt-6.3-astra"}, openai_payload(text=done) | {"model": "other-model"}, openai_payload(text=done) | {"model": "gpt-6.3-astra"}])
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example/v1")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")
    monkeypatch.setenv("OPENAI_REASONING_EFFORT", "bogus")
    log: list[dict[str, Any]] = []
    with Openai(model="gpt-6.3-astra", reasoning_effort="low", max_output_tokens=2048, sample_log=log) as low, Openai(model="gpt-6.3-astra", reasoning_effort="high", max_output_tokens=1024, sample_log=log) as high, Openai(model="gpt-6.3-astra", sample_log=log) as default_effort:
        monkeypatch.delenv("OPENAI_MODEL")
        monkeypatch.delenv("OPENAI_REASONING_EFFORT")
        with Openai(sample_log=log) as unpinned:
            assert low([{"role": "user", "content": "hi"}], [])[1] is None and high([{"role": "user", "content": "hi"}], [])[1] is None and default_effort([{"role": "user", "content": "hi"}], [])[1] is None and unpinned([{"role": "user", "content": "hi"}], [])[1] is None and low([{"role": "user", "content": "hi"}], [])[1] is None
    assert [url for url, _, _ in requests] == ["https://api.openai.com/v1/responses", "https://api.openai.com/v1/responses", "https://api.openai.com/v1/responses", "https://proxy.example/v1/responses", "https://api.openai.com/v1/responses"]
    assert [body.get("reasoning") for _, _, body in requests] == [{"effort": "low"}, {"effort": "high"}, None, {"effort": "xhigh"}, {"effort": "low"}]
    assert [body.get("max_output_tokens") for _, _, body in requests] == [2048, 1024, 32768, 32768, 2048]
    assert [entry["reasoning_effort"] for entry in log] == ["low", "high", None, "xhigh", "low"] and Openai.default_model == "gpt-5.4"


def test_main_imports_at_top() -> None:
    path = Path(__file__).parents[1] / "tiny_harness/main.py"
    for node in ast.walk(ast.parse(path.read_bytes())):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert node.col_offset == 0, f"{path}:{node.lineno}: move import to the top of the module"


def _run_cli(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["tiny_harness.main", *args])
    monkeypatch.delitem(sys.modules, "tiny_harness.main", raising=False)
    runpy.run_module("tiny_harness.main", run_name="__main__")


def test_model_choices_are_the_discovered_models(monkeypatch: pytest.MonkeyPatch) -> None:
    chosen: list[tuple[str, dict[str, Any]]] = []
    models = Model.discover_models()
    for model_type in models.values():
        monkeypatch.setattr(model_type, "__init__", lambda self, **kw: setattr(self, "_seen_cfg", kw))
        monkeypatch.setattr(model_type, "__call__", lambda self, *_: (chosen.append((self.name, getattr(self, "_seen_cfg", {}))) or scripted(), None))
    assert list(models) == ["antigravity", "claude", "codex", "goedel8b", "openai", "pi", "qwen27b", "qwen9b"]
    _run_cli(monkeypatch, ["hi"])
    _run_cli(monkeypatch, ["hi", "--model", "goedel8b", "--reasoning-effort", "off"])
    for name in ("antigravity", "claude", "codex", "openai", "pi"):
        _run_cli(monkeypatch, ["hi", "--model", name, "--model-id", f"{name}-m", "--reasoning-effort", "high"])
    assert chosen == [("qwen9b", {}), ("goedel8b", {"reasoning_effort": "off"}), *((n, {"model": f"{n}-m", "reasoning_effort": "high"}) for n in ("antigravity", "claude", "codex", "openai", "pi"))]
    for pinned in ("qwen9b", "qwen27b", "goedel8b"):
        with pytest.raises(AssertionError, match=f"--model-id is not supported for pinned model {pinned}"):
            _run_cli(monkeypatch, ["hi", "--model", pinned, "--model-id", "other"])
    with pytest.raises(click.BadParameter, match=r"'gpt' is not one of"):
        _run_cli(monkeypatch, ["hi", "--model", "gpt"])
    with pytest.raises(click.NoSuchOption, match="--backend"):
        _run_cli(monkeypatch, ["hi", "--backend", "cpu"])


def _checked_write(on_cwd: Callable[[Path], None], sandbox: Sandbox, path: str, content: str) -> None:
    assert stat.S_IMODE(sandbox.cwd.stat().st_mode) == 0o700
    assert sandbox.cwd.parent == Path(tempfile.gettempdir()).resolve() and sandbox.cwd.name.startswith("harness-")
    on_cwd(sandbox.cwd)
    (sandbox.cwd / path).write_text(content)


def _checked_read(fail: bool, sandbox: Sandbox, path: str) -> str:
    assert (sandbox.cwd / path).read_text() == "x"
    if fail:
        Mock(side_effect=RuntimeError("boom"))()
    return "x"


@pytest.mark.parametrize("fail", [False, True])
def test_cli_cleans_workspace(monkeypatch: pytest.MonkeyPatch, fail: bool) -> None:
    seen: list[Path] = []
    monkeypatch.setattr(Qwen9B, "__new__", staticmethod(lambda cls, **_: FakeModel([scripted(("write", {"path": "a.txt", "content": "x"})), scripted(("read", {"path": "a.txt"})), "Done."])))
    monkeypatch.setattr(Sandbox, "_write", lambda sandbox, path, content: _checked_write(seen.append, sandbox, path, content))
    monkeypatch.setattr(Sandbox, "_read", lambda sandbox, path: _checked_read(fail, sandbox, path))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="boom") if fail else nullcontext():
            _run_cli(monkeypatch, ["hi"])
    assert len(seen) == 2 and seen[0] != seen[1] and all(not path.exists() for path in seen)


def test_cli_uses_one_model_snapshot_for_choices_and_lookup(monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture) -> None:
    chosen: list[str] = []
    monkeypatch.setattr(Goedel8B, "__call__", lambda self, *_: (chosen.append(self.name) or scripted(), None))
    monkeypatch.setattr(Goedel8B, "__init__", lambda self, **_: None)

    discover = mocker.spy(Model, "discover_models")
    _run_cli(monkeypatch, ["hi", "--model", "goedel8b"])
    discover.assert_called_once_with()
    assert chosen == ["goedel8b"]


def _make_recorded_fake(name: str, on_model: Callable[[tuple[str, Any]], None]) -> Any:
    model = FakeModel(["Done."])
    on_model((name, model))
    return model


def test_custom_system_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    default_model = FakeModel(["Done."])
    list(ExecutionLoop(default_model, "hi", Sandbox(tmp_path)))
    default = default_model.seen[0][0]["content"]
    assert default.startswith("You are an expert coding assistant.")
    none_model = FakeModel(["Done."])
    list(ExecutionLoop(none_model, "hi", Sandbox(tmp_path), system_prompt=None))
    assert none_model.seen[0][0] == {"role": "system", "content": default}
    for custom in ("Custom prompt.", ""):
        model = FakeModel([scripted(("write", {"path": "hi.txt", "content": "hello"})), (Reply(usage={"prompt_tokens": 90001, "completion_tokens": 0}), "error: context full. your last reply was dropped. call compact alone"), scripted(("compact", {"summary": "wrote hi.txt"})), scripted(("write", {"path": "hi2.txt", "content": "world"})), "Done."])
        steps = list(ExecutionLoop(model, "write hi.txt", Sandbox(tmp_path), tools=[Write, Compact], system_prompt=custom))
        assert steps[2].compacted and steps[-1].error is None and len(model.seen) == 5
        assert all(seen[0] == {"role": "system", "content": custom} for seen in model.seen)
        assert model.seen[3][:2] == [{"role": "system", "content": custom}, {"role": "user", "content": "write hi.txt"}]
    seen_cli: list[tuple[str, Any]] = []
    for cls in (Qwen9B, Goedel8B):
        monkeypatch.setattr(cls, "__new__", staticmethod(lambda model_cls, **_: _make_recorded_fake(model_cls.name, seen_cli.append)))
    cases = [(["hi"], "qwen9b", default), (["hi", "--system-prompt", "Custom CLI."], "qwen9b", "Custom CLI."), (["hi", "--system-prompt", ""], "qwen9b", ""), (["hi", "--system-prompt", "None"], "qwen9b", "None"), (["hi", "--model", "goedel8b", "--system-prompt", "Goedel."], "goedel8b", "Goedel.")]
    for argv, _, _ in cases:
        _run_cli(monkeypatch, argv)
    assert [(name, model.seen[0][0]["content"]) for name, model in seen_cli] == [(name, expected) for _, name, expected in cases]


@pytest.mark.parametrize("provider", [Reply, Model, HarnessWrapper, Openai, Qwen9B, Qwen27B, Goedel8B, Codex, Claude, Pi, Antigravity])
def test_model_methods_are_private(provider: type[object]) -> None:
    expected = {"discover_models"} if provider is Model else set()
    assert {name for name, value in vars(provider).items() if not name.startswith("_") and (isfunction(value) or isinstance(value, (staticmethod, classmethod)))} == expected


def test_llm_modules_have_no_public_functions_or_wrapper_classes() -> None:
    assert {name for name, value in vars(model_mod).items() if not name.startswith("_") and getattr(value, "__module__", None) == model_mod.__name__} == {"Reply", "Model", "HarnessWrapper"}
    assert {name for name, value in vars(openai_mod).items() if not name.startswith("_") and getattr(value, "__module__", None) == openai_mod.__name__} == {"Openai"}
    assert {name for name, value in vars(vllm_mod).items() if not name.startswith("_") and getattr(value, "__module__", None) == vllm_mod.__name__} == {"Qwen9B", "Qwen27B", "Goedel8B"}
    assert {name for name, value in vars(codex_mod).items() if not name.startswith("_") and getattr(value, "__module__", None) == codex_mod.__name__} == {"Codex"}
    assert {name for name, value in vars(claude_mod).items() if not name.startswith("_") and getattr(value, "__module__", None) == claude_mod.__name__} == {"Claude"}
    assert {name for name, value in vars(pi_mod).items() if not name.startswith("_") and getattr(value, "__module__", None) == pi_mod.__name__} == {"Pi"}
    assert {name for name, value in vars(antigravity_mod).items() if not name.startswith("_") and getattr(value, "__module__", None) == antigravity_mod.__name__} == {"Antigravity"}
    llm_files = sorted((Path(__file__).parents[1] / "tiny_harness/llms").glob("*.py"))
    assert llm_files
    for path in llm_files:
        body = ast.parse(path.read_bytes(), str(path)).body
        defs = [f"{path}:{node.lineno}: {node.name}" for node in body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        assert not defs, f"unexpected standalone defs: {defs}"
        assigns = [f"{path}:{node.lineno}: {ast.unparse(node)}" for node in body if isinstance(node, (ast.Assign, ast.AnnAssign))]
        assert not assigns, f"unexpected module-level assignments: {assigns}"


def test_model_call_modes_are_exclusive() -> None:
    model = Model()
    with pytest.raises(AssertionError, match="requests must be used alone"):
        model([], requests=[])
    with pytest.raises(AssertionError, match="response_grammar requires a tools list"):
        model([], response_grammar={})


def _remote_complete(caller: threading.Thread, boom: RuntimeError, sinks: tuple[Callable[[list[dict[str, Any]]], None], Callable[[dict[str, Any]], None]], messages: list[dict[str, Any]]) -> str:
    on_seen, on_msg = sinks
    assert threading.current_thread() is caller
    prompt = str(messages[0]["content"])
    on_seen([dict(m) for m in messages])
    on_msg(messages[0])
    if prompt == "boom":
        Mock(side_effect=boom)()
    return f"reply:{prompt}"


def test_model_context_manager_and_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    base = Model()
    with base as entered:
        assert entered is base
    base.__exit__()
    caller, closed, seen, received, boom = threading.current_thread(), [], [], [], RuntimeError("boom")
    monkeypatch.setattr(Model, "__exit__", lambda self, *_: closed.append(1))
    monkeypatch.setattr(Model, "_complete_text", lambda self, messages: _remote_complete(caller, boom, (seen.append, received.append), messages))
    with Model() as model:
        assert model(requests=[]) == [] and seen == []
        assert model(requests=[("one", 41)]) == [("reply:one", "stop", None)]
        assert model(requests=[("dup", 1), ("two", 2), ("dup", 3)]) == [(f"reply:{p}", "stop", None) for p in ("dup", "two", "dup")]
        with pytest.raises(RuntimeError) as caught_sample:
            model(requests=[("before", 4), ("boom", 5), ("after", 6)])
        assert caught_sample.value is boom
    assert len(closed) == 1 and [m[0]["content"] for m in seen] == ["one", "dup", "two", "dup", "before", "boom"] and len({id(m) for m in received}) == len(received)
    with pytest.raises(RuntimeError) as caught_exit, Model():
        Mock(side_effect=boom)()
    assert caught_exit.value is boom and len(closed) == 2


@pytest.mark.parametrize("name", _cli_models())
def test_cli_models_context_manager_and_sample(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    cls, kwargs, slug, _ = _cli_models()[name]
    caller = threading.current_thread()
    model, runs = fake_cli(tmp_path, monkeypatch, cls, ["ans:first", "ans:second", "ans:first"], **kwargs)
    with model as entered:
        assert entered is model and model(requests=[]) == [] and runs == []
        assert model(requests=[("first", 41), ("second", 42), ("first", 43)]) == [("ans:first", "stop", 5), ("ans:second", "stop", 5), ("ans:first", "stop", 5)]
    model.__exit__()
    assert [json.loads(instructions.partition("\n\n")[2])[0]["content"] for _, instructions, _ in runs] == ["first", "second", "first"]
    assert all(options["thread"] is caller for _, _, options in runs)
    for command, instructions, options in runs:
        _assert_cli_launch(cls, name, slug, command, instructions, options)
        assert "--output-schema" not in command and "--json-schema" not in command and "JSON schema:" not in instructions


@pytest.mark.parametrize("cls", [Codex, Claude, Antigravity, Pi])
def test_cli_sample_errors_and_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[HarnessWrapper]) -> None:
    model, runs = fake_cli(tmp_path, monkeypatch, cls, [cli_stdout(cls, "zero", False).replace(": 5", ": 0")], raw=True)
    with pytest.raises(AssertionError, match="prompt too long"):
        model(requests=[("ok", 41), ("x" * 3 * model.max_prompt_tokens, 42)])
    assert runs == [] and model(requests=[("zero", 41)]) == [("zero", "stop", 0)]
    fail_model, fail_runs = fake_cli(tmp_path, monkeypatch, cls, ["first"], code=1)
    with pytest.raises(AssertionError, match=f"(?s){cls.binary} failed: .*boom"):
        fail_model(requests=[("first", 41), ("second", 42)])
    assert len(fail_runs) == 1
    for bad in ("-1", "true"):
        with pytest.raises(AssertionError, match=f"{cls.binary} failed: invalid usage"):
            fake_cli(tmp_path, monkeypatch, cls, [cli_stdout(cls, "ok", False).replace(": 5", f": {bad}")], raw=True)[0](requests=[("ok", 41)])
    tool_stdout = {Codex: '{"type": "item.completed", "item": {"type": "command_execution"}}\n{"type": "turn.completed", "usage": {"input_tokens": 1, "output_tokens": 1}}', Claude: '{"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "bash"}]}}\n{"type": "result", "is_error": false, "result": "ok", "usage": {"output_tokens": 1}}', Antigravity: '{"event": "step_update", "step_update": {"step_type": "run_command"}}\n{"event": "result", "result": {"status": "SUCCESS", "response": "ok", "usage": {"input_tokens": 1, "output_tokens": 1}}}', Pi: '{"type": "tool_execution_start", "toolName": "bash"}'}[cls]
    with pytest.raises(AssertionError, match="it used its own tools|it called"):
        fake_cli(tmp_path, monkeypatch, cls, [tool_stdout], raw=True)[0](requests=[("ok", 41)])
    if cls is Pi:
        with pytest.raises(AssertionError, match="pi failed: .*length"):
            fake_cli(tmp_path, monkeypatch, cls, [json.dumps({"type": "message_end", "message": {"role": "assistant", "stopReason": "length"}})], raw=True)[0](requests=[("ok", 41)])


def test_cli_sample_interrupt_kills_active_child_and_skips_rest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = stuck_cli(tmp_path, monkeypatch, interrupt=True)
    model, start = Codex(timeout=60), time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        model(requests=[("first", 41), ("second", 42)])
    assert time.monotonic() - start < 4
    assert_cli_cleanup(log)


def _assert_openai_sample_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    done = json.dumps({"content": "Done.", "calls": []})
    reply, error = mock_openai(monkeypatch, [openai_payload(text=done) | {"usage": None}])[0]([{"role": "user", "content": "hi"}], [])
    assert error is None and reply.usage["prompt_tokens"] > 0 and reply.usage["completion_tokens"] == 0
    over_model, over_reqs = mock_openai(monkeypatch, [openai_payload(text="ok")])
    with over_model, pytest.raises(AssertionError, match="prompt too long"):
        over_model(requests=[("ok", 1), ("x" * 3 * over_model.max_prompt_tokens, 2)])
    assert over_reqs == []
    err_model, err_reqs = mock_openai(monkeypatch, [openai_payload(text="ok"), (401, {"error": {"message": "bad key sk-test-token", "type": "invalid_request_error"}})])
    with err_model, pytest.raises(AssertionError, match=r"openai failed:.*\[redacted\]") as exc:
        err_model(requests=[("first", 41), ("second", 42), ("third", 43)])
    assert len(err_reqs) == 2 and "sk-test-token" not in str(exc.value) and exc.value.__context__ is None
    for payload, pattern in ((openai_payload(refusal="cannot comply"), "openai failed: refused: cannot comply"), (openai_payload(status="incomplete", incomplete_reason="content_filter"), r"openai failed: incomplete \(content_filter\)")):
        with mock_openai(monkeypatch, [payload])[0] as bad_model, pytest.raises(AssertionError, match=pattern):
            bad_model(requests=[("hi", 41)])


def test_openai_context_manager_cleanup_and_sample(monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture) -> None:
    model, requests = mock_openai(monkeypatch, [openai_payload(text="ok", output_tokens=7)])
    close_spy = mocker.spy(openai_sdk.OpenAI, "close")
    with model as entered:
        assert entered is model and not model.closed and model(requests=[]) == [] and requests == []
    assert model.closed and close_spy.call_count == 1
    model.__exit__()
    assert close_spy.call_count == 1
    big = "x" * 3 * model.max_prompt_tokens
    for call in (lambda: model([{"role": "user", "content": "hi"}]), lambda: model([{"role": "user", "content": big}]), lambda: model([{"role": "user", "content": "hi"}], []), lambda: model([{"role": "user", "content": big}], []), lambda: model(requests=[]), lambda: model(requests=[("hi", 41)]), lambda: model(requests=[("ok", 41), (big, 42)])):
        with pytest.raises(AssertionError, match="openai client is closed"):
            call()
    assert requests == []
    payloads = [openai_payload(text="ans1", output_tokens=17), openai_payload(text="ans0", output_tokens=0), openai_payload(text="ans_none") | {"usage": None}, openai_payload(text="partial", status="incomplete", incomplete_reason="max_output_tokens", output_tokens=50), openai_payload(text="partial", status="incomplete", incomplete_reason="max_output_tokens") | {"usage": None}]
    sample_model, sample_reqs = mock_openai(monkeypatch, payloads)
    with sample_model:
        samples = sample_model(requests=[("p_usage", 1), ("p_zero", 2), ("p_none", 3), ("p_trunc", 4), ("p_trunc_none", 5)])
        assert samples == [("ans1", "stop", 17), ("ans0", "stop", 0), ("ans_none", "stop", None), (None, "length", 50), (None, "length", None)]
        assert [finish == "length" for _, finish, _ in samples] == [False, False, False, True, True]
    bodies = [body for _, _, body in sample_reqs]
    assert [json.loads(b["input"].partition("\n\n")[2])[0]["content"] for b in bodies] == ["p_usage", "p_zero", "p_none", "p_trunc", "p_trunc_none"]
    assert all("seed" not in b and "text" not in b for b in bodies)
    _assert_openai_sample_errors(monkeypatch)


def _make_png(size: tuple[int, int] = (50, 50)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (0, 0, 255)).save(buf, format="PNG")
    return buf.getvalue()


class _ImageTool(Tool):
    _description = "Return text with a rendered image"

    def __new__(cls, label: str, text: str = "First page") -> tuple[str, tuple[tuple[str, bytes], ...]]:
        return text, ((label, _make_png()),)


async def _capture_mm_generate(on_prompt: Callable[[dict[str, Any]], None], pop_reply: Callable[[], str], prompt: dict[str, Any]) -> AsyncIterator[SimpleNamespace]:
    on_prompt(prompt)
    yield SimpleNamespace(prompt_token_ids=prompt["prompt_token_ids"], outputs=[SimpleNamespace(text=pop_reply(), token_ids=[0], finish_reason="stop")])


async def _reject_mm_generate(message: str, prompt: dict[str, Any]) -> AsyncIterator[SimpleNamespace]:
    if prompt:
        Mock(side_effect=ValueError(message))()
    yield SimpleNamespace()


async def _capture_grammar_generate(on_item: Callable[[tuple[dict[str, Any], SamplingParams]], None], prompt: dict[str, Any], params: SamplingParams) -> AsyncIterator[SimpleNamespace]:
    on_item((prompt, params))
    yield SimpleNamespace(prompt_token_ids=[0] * (len(prompt["prompt_token_ids"]) + 63), outputs=[SimpleNamespace(text='t</think>{"ok": true}', token_ids=[0], finish_reason="stop")])


def _assert_openai_mm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, done: str) -> None:
    img_call = json.dumps({"content": "reading", "calls": [{"name": _ImageTool.name, "arguments": json.dumps({"label": "fig page 1", "text": "First page"})}]})
    compact_call = json.dumps({"content": "compacting", "calls": [{"name": "compact", "arguments": json.dumps({"summary": "read image"})}]})
    oai, reqs = mock_openai(monkeypatch, [openai_payload(text=img_call), openai_payload(text=compact_call) | {"model": "gpt-5.4-2026-03-05"}, openai_payload(text=done)])
    steps = list(ExecutionLoop(oai, "inspect image", Sandbox(tmp_path), tools=[_ImageTool, Compact]))
    assert steps[-1].error is None and steps[1].reply.model == "gpt-5.4-2026-03-05" and isinstance(reqs[0][2]["input"], str) and isinstance(reqs[2][2]["input"], str)
    assert steps[0].outputs == ["First page"]
    mm_input = reqs[1][2]["input"]
    assert isinstance(mm_input, list) and len(mm_input) == 1 and mm_input[0]["role"] == "user"
    content = mm_input[0]["content"]
    assert [part["type"] for part in content] == ["input_text", "input_text", "input_image"] and content[1]["text"] == "Rendered image: fig page 1"
    assert content[2]["image_url"].startswith("data:image/png;base64,") and content[2]["detail"] == "auto"
    assert "images" not in json.loads(content[0]["text"].partition("\n\n")[2])["messages"][-1]
    small_oai, small_reqs = mock_openai(monkeypatch, [])
    small_oai.max_prompt_tokens = 1500
    reply_preflight, err_preflight = small_oai([{"role": "tool", "content": "ok", "images": (("p", b"\x89PNG"),)}], [])
    assert err_preflight == "error: context full. your last reply was dropped. call compact alone" and reply_preflight.model is None and small_reqs == []
    cap_oai, cap_reqs = mock_openai(monkeypatch, [])
    reply_count, err_count = cap_oai([{"role": "tool", "content": "ok", "images": tuple((f"p{i}", b"\x89PNG") for i in range(17))}], [])
    reply_bytes, err_bytes = cap_oai([{"role": "tool", "content": "ok", "images": (("big", b"x" * ((20 << 20) + 1)),)}], [])
    assert err_count == err_bytes == "error: context full. your last reply was dropped. call compact alone" and reply_count.model is None and reply_bytes.model is None and cap_reqs == []
    oai_413, _ = mock_openai(monkeypatch, [(413, {"error": {"message": "payload too large"}})])
    reply_413, err_413 = oai_413([{"role": "user", "content": "hi"}], [])
    assert err_413 == "error: context full. your last reply was dropped. call compact alone" and reply_413.model is None


def _assert_vllm_mm(portal: BlockingPortal, tmp_path: Path) -> tuple[Qwen27B, SimpleNamespace, list[dict[str, Any]], int]:
    q27 = Qwen27B.__new__(Qwen27B)
    q27.supports_images, q27.enable_thinking = True, True
    seen_prompts: list[dict[str, Any]] = []
    engine = FakeEngine([f"</think><tool_call>\n<function={_ImageTool.name}>\n<parameter=label>\nfig page 1\n</parameter>\n<parameter=text>\nFirst page\n</parameter>\n</function>\n</tool_call>", f"</think><tool_call>\n<function={_ImageTool.name}>\n<parameter=label>\npad page 1\n</parameter>\n<parameter=text>\nliteral <|image_pad|> and <|video_pad|>\n</parameter>\n</function>\n</tool_call>", "</think>Done."])
    setattr(engine, "model_config", SimpleNamespace(model="Qwen/Qwen3.8-27B", revision="37561816e66b5b9153b1b64c10968c18c1e6f4a0"))
    engine.generate = lambda prompt, _params, _rid: _capture_mm_generate(seen_prompts.append, lambda: engine.replies.pop(0), prompt)
    q27.engine, q27.token_budget, q27.max_prompt_tokens, q27.portal = engine, 100, 100000, portal
    q_steps = list(ExecutionLoop(q27, "inspect image", Sandbox(tmp_path), tools=[_ImageTool]))
    assert q_steps[-1].reply.content == "Done." and q_steps[1].reply.model == "Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0"
    assert "multi_modal_data" not in seen_prompts[0] and "multi_modal_data" in seen_prompts[1] and len(seen_prompts[1]["multi_modal_data"]["image"]) == 1 and isinstance(seen_prompts[1]["multi_modal_data"]["image"][0], Image.Image)
    assert "Rendered image: fig page 1\n<|vision_start|><|image_pad|><|vision_end|>" in engine.tokenizer.decode(seen_prompts[1]["prompt_token_ids"])
    image_pad_id, video_pad_id = engine.tokenizer.convert_tokens_to_ids("<|image_pad|>"), engine.tokenizer.convert_tokens_to_ids("<|video_pad|>")
    assert seen_prompts[2]["prompt_token_ids"].count(image_pad_id) == 2 and len(seen_prompts[2]["multi_modal_data"]["image"]) == 2 and seen_prompts[2]["prompt_token_ids"].count(video_pad_id) == 0
    tiny_images = (("tiny", _make_png((50, 50))),)
    tiny_msgs = [{"role": "user", "content": "hi"}, {"role": "tool", "content": "Tiny", "images": tiny_images}]
    base_len = len(prompt_tokens(q27, tiny_msgs, []))
    q27.max_prompt_tokens = base_len + 60
    reply_over, err_over = q27(tiny_msgs, [])
    assert err_over == "error: context full. your last reply was dropped. call compact alone" and reply_over.usage["prompt_tokens"] == base_len + 63 and reply_over.model is None
    q27.max_prompt_tokens = 100000
    reply_too_many, err_too_many = q27([{"role": "user", "content": "hi"}, {"role": "tool", "content": "ok", "images": tiny_images * 9}], [])
    assert err_too_many == "error: context full. your last reply was dropped. call compact alone" and reply_too_many.model is None
    return q27, engine, tiny_msgs, base_len


def _assert_vllm_mm_limits_and_grammar(portal: BlockingPortal, monkeypatch: pytest.MonkeyPatch, q27: Qwen27B, ctx: tuple[SimpleNamespace, list[dict[str, Any]], int, dict[str, Any]]) -> None:
    engine, tiny_msgs, base_len, schema = ctx
    tiny_images = tiny_msgs[1]["images"]
    monkeypatch.setattr(engine, "generate", lambda prompt, _params, _rid: _reject_mm_generate("At most 8 image(s) may be provided", prompt))
    reply_val, err_val = q27(tiny_msgs, [])
    assert err_val == "error: context full. your last reply was dropped. call compact alone" and reply_val.model is None
    monkeypatch.setattr(engine, "generate", lambda prompt, _params, _rid: _reject_mm_generate("unexpected processor error", prompt))
    with pytest.raises(AssertionError, match="unexpected processor error"):
        q27(tiny_msgs, [])
    q9 = Qwen9B.__new__(Qwen9B)
    q9.supports_images, q9.enable_thinking = True, True
    q9.portal, q9.token_budget, q9.max_prompt_tokens = portal, 100, 100000
    q9.engine = SimpleNamespace(generate=Mock(), get_tokenizer=lambda: load_tokenizer("RedHatAI/Qwen3.5-9B-quantized.w8a8", revision="4257ccf0e5c6f87246fd96ea2e4fb16817101558"))
    assert prompt_tokens(q9, [{"role": "user", "content": "hi"}, {"role": "tool", "content": "literal <|image_pad|>", "images": tiny_images}], []).count(q9.engine.get_tokenizer().convert_tokens_to_ids("<|image_pad|>")) == 1
    assert q9([{"role": "tool", "content": "ok", "images": tiny_images * 5}], [])[1] == "error: context full. your last reply was dropped. call compact alone"
    q9.closed = True
    with pytest.raises(AssertionError, match="vllm engine is closed"):
        q9([{"role": "tool", "content": "ok", "images": (("p", b""),) * 5}], [])
    gram_seen: list[tuple[dict[str, Any], SamplingParams]] = []
    monkeypatch.setattr(engine, "generate", lambda prompt, params, _rid: _capture_grammar_generate(gram_seen.append, prompt, params))
    q_gram_reply, q_gram_err = q27(tiny_msgs, [], response_grammar=schema)
    assert q_gram_err is None and q_gram_reply.content == '{"ok": true}' and q_gram_reply.model == "Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0" and q_gram_reply.usage["prompt_tokens"] == base_len + 63
    assert "multi_modal_data" in gram_seen[0][0] and len(gram_seen[0][0]["multi_modal_data"]["image"]) == 1 and gram_seen[0][1].structured_outputs == StructuredOutputsParams(json=schema)


def _assert_mm_engine_args_and_cli_grammar(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny_msgs: list[dict[str, Any]], ctx: tuple[dict[str, Any], str]) -> None:
    schema, done = ctx
    seen_args: list[Any] = []
    monkeypatch.delenv("TINY_HARNESS_GPU_POOL", raising=False)
    monkeypatch.setattr(vllm_mod, "AsyncEngineArgs", SimpleNamespace)
    monkeypatch.setattr(vllm_mod.AsyncLLM, "from_engine_args", lambda args: seen_args.append(args) or SimpleNamespace(shutdown=lambda: None))
    monkeypatch.setattr(vllm_mod.atexit, "register", lambda _cb: None)
    monkeypatch.setattr(vllm_mod.current_platform, "is_cpu", lambda: False)
    with Qwen9B() as m9, Qwen27B() as m27, Goedel8B() as mg:
        assert m9.supports_images is True and m27.supports_images is True and mg.supports_images is False
    assert seen_args[0].limit_mm_per_prompt == {"image": 4, "video": 0} and seen_args[1].limit_mm_per_prompt == {"image": 8, "video": 0} and not hasattr(seen_args[2], "limit_mm_per_prompt") and seen_args[0].reasoning_parser == "qwen3" and seen_args[2].reasoning_parser == "qwen3"
    oai_gram, oai_gram_reqs = mock_openai(monkeypatch, [openai_payload(text='{"ok": true}') | {"model": "gpt-5.4-2026-03-05"}, (413, {"error": {"message": "payload too large"}})])
    oai_gram_reply, oai_gram_err = oai_gram(tiny_msgs, [], response_grammar=schema)
    assert oai_gram_err is None and oai_gram_reply.content == '{"ok": true}' and oai_gram_reply.model == "gpt-5.4-2026-03-05"
    assert oai_gram_reqs[0][2]["text"]["format"]["schema"] == schema and isinstance(oai_gram_reqs[0][2]["input"], list) and [part["type"] for part in oai_gram_reqs[0][2]["input"][0]["content"]] == ["input_text", "input_text", "input_image"]
    assert "images" not in json.loads(oai_gram_reqs[0][2]["input"][0]["content"][0]["text"].partition("\n\n")[2])[-1]
    oai_gram_413, oai_gram_413_err = oai_gram(tiny_msgs, [], response_grammar=schema)
    assert oai_gram_413_err == "error: context full. your last reply was dropped. call compact alone" and oai_gram_413.model is None
    codex, codex_runs = fake_cli(tmp_path, monkeypatch, Codex, [done, '{"ok": true}'])
    assert codex(tiny_msgs, [])[1] is None
    cli_gram_reply, cli_gram_err = codex(tiny_msgs, [], response_grammar=schema)
    assert cli_gram_err is None and cli_gram_reply.content == '{"ok": true}'
    assert all("--image" in cmd and cmd[-2:] == ["--", "Reply as your instructions say."] and "Attached images (in order):\n1. tiny" in inst for cmd, inst, _ in codex_runs)
    claude, claude_runs = fake_cli(tmp_path, monkeypatch, Claude, ['{"ok": true}'])
    assert claude(tiny_msgs, [], response_grammar=schema)[1] is None and "--image" not in claude_runs[0][0]


def _assert_antigravity_mm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny_msgs: list[dict[str, Any]], ctx: tuple[dict[str, Any], str]) -> None:
    schema, done = ctx
    record = tmp_path / "agy_mm.jsonl"
    replies = [done, done, '{"ok": true}']
    stub = f"import json, os, sys\nfrom pathlib import Path\nrec = Path({str(record)!r})\nq = Path({str(tmp_path / 'agy_q.json')!r})\nitems = json.loads(q.read_text())\nreply = items.pop(0)\nq.write_text(json.dumps(items))\nif sys.argv[1:2] == ['acp']:\n    reqs = []\n    for line in sys.stdin:\n        msg = json.loads(line)\n        reqs.append(msg)\n        m, i = msg['method'], msg['id']\n        if m == 'initialize':\n            print(json.dumps({{'jsonrpc': '2.0', 'id': i, 'result': {{'agentCapabilities': {{'promptCapabilities': {{'image': True}}}}}}}}), flush=True)\n        elif m == 'session/new':\n            print(json.dumps({{'jsonrpc': '2.0', 'id': i, 'result': {{'sessionId': 's1'}}}}), flush=True)\n        elif m == 'session/set_model':\n            print(json.dumps({{'jsonrpc': '2.0', 'id': i, 'result': {{}}}}), flush=True)\n        elif m == 'session/prompt':\n            print(json.dumps({{'jsonrpc': '2.0', 'method': 'session/update', 'params': {{'sessionId': 's1', 'update': {{'sessionUpdate': 'agent_message_chunk', 'content': {{'type': 'text', 'text': reply}}}}}}}}), flush=True)\n            print(json.dumps({{'jsonrpc': '2.0', 'id': i, 'result': {{'stopReason': 'end_turn', 'usage': {{'outputTokens': 5}}}}}}), flush=True)\n    with rec.open('a') as h:\n        h.write(json.dumps({{'argv': sys.argv[1:], 'reqs': reqs}}) + '\\n')\nelse:\n    with rec.open('a') as h:\n        h.write(json.dumps({{'argv': sys.argv[1:], 'stdin': sys.stdin.read()}}) + '\\n')\n    print(json.dumps({{'event': 'result', 'result': {{'status': 'SUCCESS', 'response': reply, 'usage': {{'output_tokens': 5}}}}}}))\n"
    (tmp_path / "agy_q.json").write_text(json.dumps(replies))
    bin_dir = tmp_path / "agy_bin"
    bin_dir.mkdir()
    script = bin_dir / "agy"
    script.write_text(f"#!{sys.executable}\n{stub}\n")
    script.chmod(0o755)
    register_stub(script)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', os.defpath)}")
    agy = Antigravity(model="gemini-4-neon", reasoning_effort="low")
    assert agy([{"role": "user", "content": "text only"}], [])[1] is None
    assert agy(tiny_msgs, [])[1] is None
    g_reply, g_err = agy(tiny_msgs, [], response_grammar=schema)
    assert g_err is None and g_reply.content == '{"ok": true}'
    entries = [json.loads(line) for line in record.read_text().splitlines()]
    assert entries[0]["argv"][:3] == ["-p=", "--input-format", "stream-json"] and "--json-schema" in entries[0]["argv"]
    for entry in entries[1:]:
        assert entry["argv"] == ["acp", "--stdio", "--sandbox", "--include-default-customizations=false"]
        blocks = entry["reqs"][-1]["params"]["prompt"]
        assert [b["type"] for b in blocks] == ["text", "text", "image"] and blocks[1]["text"] == "Rendered image: tiny" and blocks[2]["mimeType"] == "image/png"


def test_multimodal_compatibility_and_openai_vllm_cli_image_flow(portal: BlockingPortal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert Openai.supports_images is True and Codex.supports_images is True and Antigravity.supports_images is True and Model.supports_images is False and HarnessWrapper.supports_images is False
    assert Pi.supports_images is True and Claude.supports_images is False
    done = json.dumps({"content": "Done.", "calls": []})
    _assert_openai_mm(tmp_path, monkeypatch, done)
    q27, engine, tiny_msgs, base_len = _assert_vllm_mm(portal, tmp_path)
    schema: dict[str, Any] = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
    _assert_vllm_mm_limits_and_grammar(portal, monkeypatch, q27, (engine, tiny_msgs, base_len, schema))
    _assert_mm_engine_args_and_cli_grammar(tmp_path, monkeypatch, tiny_msgs, (schema, done))
    _assert_antigravity_mm(tmp_path, monkeypatch, tiny_msgs, (schema, done))
