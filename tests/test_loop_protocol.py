import json
from collections.abc import Callable
from itertools import zip_longest
from pathlib import Path
from typing import Any, ClassVar, Self

import pytest

from tiny_harness.llms.model import Model, Reply
from tiny_harness.main import ExecutionLoop
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.compact import Compact
from tiny_harness.tools.read import Read
from tiny_harness.tools.tool import Tool
from tiny_harness.tools.write import Write


class State:
    CONTEXT_FULL = "error: context full. your last reply was dropped. call compact alone"
    HANDOFF = "Handoff note. Earlier context was compacted. Files are unchanged.\n\n"
    RAN: ClassVar[list[str]] = []

    def __new__(cls) -> None:
        pass


class Scripted(Model, abstract=True):
    @staticmethod
    def _decode_reply(reply: Reply | tuple[Reply, str | None] | str) -> tuple[Reply, str | None]:
        if isinstance(reply, tuple):
            return reply
        if isinstance(reply, str):
            return Reply(content=reply, usage={"prompt_tokens": 0, "completion_tokens": 1}), None
        return reply, None

    @staticmethod
    def _dispatch(messages: list[dict[str, Any]], tools: list[dict[str, object]], response_grammar: dict[str, Any] | None, step: Callable[[list[dict[str, Any]], list[dict[str, object]]], Reply | tuple[Reply, str | None] | str]) -> tuple[Reply, str | None]:
        assert response_grammar is None
        return Scripted._decode_reply(step(messages, tools))

    def __new__(cls, replies: list[Reply | tuple[Reply, str | None] | str]) -> Self:
        instance = object.__new__(cls)
        queue = list(replies)
        seen: list[list[dict[str, Any]]] = []
        offered: list[list[dict[str, object]]] = []
        step = lambda messages, tools: (seen.append(messages), offered.append(tools), queue.pop(0))[2]
        respond = lambda messages, tools, *, response_grammar=None: Scripted._dispatch(messages, tools, response_grammar, step)
        instance.__dict__.update({"replies": queue, "seen": seen, "offered": offered, "max_prompt_tokens": 90000, "_respond": respond})
        return instance


class Echo(Tool):
    _description = "echoes its text"

    def __new__(cls, text: str = "x") -> str:
        State.RAN.append(text)
        return f"echo:{text}"


@pytest.fixture(autouse=True)
def reset() -> None:
    State.RAN.clear()


def call(prompt: int, *calls: tuple[str, dict[str, object]]) -> Reply:
    return Reply(calls=list(calls), usage={"prompt_tokens": prompt, "completion_tokens": 1})


def full(prompt: int) -> tuple[Reply, str]:
    return Reply(usage={"prompt_tokens": prompt, "completion_tokens": 0}), State.CONTEXT_FULL


def meter(text: str, used: int) -> str:
    return f"{text}\n\ncontext: {used} of 90000 tokens"


@pytest.mark.parametrize("final_turn", range(1, 6))
@pytest.mark.parametrize("max_steps", range(1, 5))
def test_step_budget_boundary(tmp_path: Path, max_steps: int, final_turn: int) -> None:
    model = Scripted([call(1, ("echo", {"text": str(index)})) for index in range(final_turn - 1)] + ["Done."])
    steps = list(ExecutionLoop(model, "task", Sandbox(tmp_path), max_steps=max_steps, tools=[Echo]))
    assert len(model.seen) == min(final_turn, max_steps)
    assert State.RAN == [str(index) for index in range(min(final_turn - 1, max_steps))]
    if final_turn <= max_steps:
        assert len(steps) == final_turn and all(step.error is None for step in steps)
        assert steps[-1].reply.content == "Done." and steps[-1].outputs == [] and model.replies == []
        return
    assert len(steps) == max_steps + 1 and all(step.error is None for step in steps[:-1])
    assert steps[-1].error == f"stopped after {max_steps} steps" and steps[-1].outputs == [] and steps[-1].reply.calls == []
    assert len(model.replies) == final_turn - max_steps


@pytest.mark.parametrize("max_steps", [0, -1, -5])
@pytest.mark.parametrize("has_model", [True, False], ids=["model", "no-model"])
def test_non_positive_budget_never_asks_the_model(tmp_path: Path, max_steps: int, has_model: bool) -> None:
    model = Scripted(["never"])
    (step,) = ExecutionLoop(model if has_model else None, "task", Sandbox(tmp_path), max_steps=max_steps, tools=[Echo])
    assert step.error == f"stopped after {max_steps} steps" and step.outputs == [] and model.seen == []


def test_a_text_task_without_a_model_fails_on_first_use_only(tmp_path: Path) -> None:
    steps = ExecutionLoop(None, "task", Sandbox(tmp_path), tools=[Echo])
    with pytest.raises(AssertionError, match="text tasks require a model"):
        next(steps)


@pytest.mark.parametrize(("error", "tokens", "blanked"), [pytest.param("error: bad tool call format. none ran", 10, False, id="bad-tool-call"), pytest.param("error: reply cut off. think less", 7, True, id="cut-off")])
def test_recoverable_errors_run_no_tools_and_shape_the_replayed_reply(tmp_path: Path, error: str, tokens: int, blanked: bool) -> None:
    reply = Reply(reasoning="why", content="said", calls=[("echo", {"text": "x"})], usage={"prompt_tokens": 7, "completion_tokens": 3})
    model = Scripted([(reply, error), "Done."])
    steps = list(ExecutionLoop(model, "task", Sandbox(tmp_path), tools=[Echo]))
    assert State.RAN == [] and len(steps) == 2
    assert steps[0].outputs == [error] and steps[0].harness_error and steps[0].error is None and not steps[0].compacted
    assert model.seen[1][-2] == {"role": "assistant", "content": "" if blanked else "said", "reasoning": "" if blanked else "why", "tokens": tokens}
    assert model.seen[1][-1] == {"role": "tool", "content": meter(error, tokens)}


@pytest.mark.parametrize("error", ["error: backend down", "boom", "error: contextually wrong"])
def test_other_driver_errors_abort_with_the_original_message(tmp_path: Path, error: str) -> None:
    model = Scripted([(call(1, ("echo", {})), error)])
    with pytest.raises(AssertionError) as raised:
        next(ExecutionLoop(model, "task", Sandbox(tmp_path), tools=[Echo]))
    assert str(raised.value) == error and State.RAN == []


def test_context_full_without_compact_stops_the_run(tmp_path: Path) -> None:
    model = Scripted([call(10, ("echo", {"text": "a"})), full(500)])
    steps = list(ExecutionLoop(model, "task", Sandbox(tmp_path), tools=[Echo]))
    assert len(steps) == 2 and steps[1].error == "context full at 500 tokens" and steps[1].outputs == [State.CONTEXT_FULL] and steps[1].harness_error


def test_context_full_on_the_first_turn_stops_even_with_compact(tmp_path: Path) -> None:
    steps = list(ExecutionLoop(Scripted([full(500)]), "task", Sandbox(tmp_path), tools=[Echo, Compact]))
    assert len(steps) == 1 and steps[0].error == "context full at 500 tokens"


def test_context_full_drops_the_last_turn_and_asks_for_a_compaction(tmp_path: Path) -> None:
    model = Scripted([call(10, ("echo", {"text": "a"})), full(500), "Done."])
    steps = list(ExecutionLoop(model, "task", Sandbox(tmp_path), tools=[Echo, Compact]))
    assert [step.error for step in steps] == [None, None, None] and steps[1].outputs == [State.CONTEXT_FULL] and steps[1].harness_error
    assert model.seen[2] == [*model.seen[0][:2], {"role": "user", "content": State.CONTEXT_FULL}]


def test_context_full_meters_the_turn_that_survives(tmp_path: Path) -> None:
    model = Scripted([call(10, ("echo", {"text": "a"})), call(20, ("echo", {"text": "b"})), full(500), "Done."])
    list(ExecutionLoop(model, "task", Sandbox(tmp_path), tools=[Echo, Compact]))
    prompt = model.seen[3]
    assert len(prompt) == 5 and prompt[2]["role"] == "assistant" and prompt[2]["tokens"] == 11
    assert prompt[3] == {"role": "tool", "content": "echo:a"}
    assert prompt[4] == {"role": "user", "content": meter(State.CONTEXT_FULL, 11)}


@pytest.mark.parametrize("turns", [1, 2])
def test_a_repeated_context_full_stops_instead_of_looping(tmp_path: Path, turns: int) -> None:
    model = Scripted([call(10 * (index + 1), ("echo", {"text": chr(97 + index)})) for index in range(turns)] + [full(500), full(600)])
    steps = list(ExecutionLoop(model, "task", Sandbox(tmp_path), tools=[Echo, Compact]))
    assert len(steps) == turns + 2 and len(model.seen) == turns + 2
    assert steps[-2].error is None and steps[-2].outputs == [State.CONTEXT_FULL]
    assert steps[-1].error == "context full at 600 tokens" and steps[-1].outputs == [State.CONTEXT_FULL]


def test_only_the_last_message_is_metered_and_with_the_previous_turn_size(tmp_path: Path) -> None:
    model = Scripted([call(5, ("echo", {"text": "a"})), call(8, ("echo", {"text": "b"})), call(12, ("echo", {"text": "c"})), "Done."])
    list(ExecutionLoop(model, "task", Sandbox(tmp_path), tools=[Echo]))
    assert model.seen[0][-1]["content"] == "task"
    for index, (text, used) in enumerate([("a", 6), ("b", 9), ("c", 13)], 1):
        prompt = model.seen[index]
        assert prompt[-1]["content"] == meter(f"echo:{text}", used)
        assert all("\n\ncontext: " not in str(message["content"]) for message in prompt[:-1])
        assert prompt[1]["content"] == "task"


def note(summary: str) -> str:
    return State.HANDOFF + summary


def _write_logs(tmp_path: Path) -> dict[int, str]:
    texts = {index: "\n".join(f"log {index} line {line}" for line in range(1, 4)) for index in range(1, 5)}
    for index, text in texts.items():
        (tmp_path / f"log-{index}.txt").write_text(text + "\n")
    return texts


def test_repeated_compactions_keep_only_the_latest_note(tmp_path: Path) -> None:
    texts = _write_logs(tmp_path)
    read = lambda index, prompt: call(prompt, ("read", {"path": f"log-{index}.txt"}))
    model = Scripted([read(1, 10), read(2, 20), call(30, ("compact", {"summary": "note1"})), read(3, 40), call(50, ("compact", {"summary": "note2"})), call(60, ("compact", {"summary": "note3"})), read(4, 70), "answer 42"])
    steps = list(ExecutionLoop(model, "task", Sandbox(tmp_path), max_steps=20, tools=[Read, Compact]))
    assert [step.compacted for step in steps] == [False, False, True, False, True, True, False, False]
    assert steps[-1].reply.content == "answer 42" and steps[-1].outputs == [] and steps[-1].error is None
    assert [steps[0].outputs, steps[1].outputs, steps[3].outputs, steps[6].outputs] == [[texts[1]], [texts[2]], [texts[3]], [texts[4]]]
    assert [steps[2].outputs, steps[4].outputs, steps[5].outputs] == [[note("note1")], [note("note2")], [note("note3")]]
    system_and_task = model.seen[0][:2]
    for index, summary in ((3, "note1"), (5, "note2"), (6, "note3")):
        assert model.seen[index] == [*system_and_task, {"role": "user", "content": note(summary)}]
    assert model.seen[4][:3] == [*system_and_task, {"role": "user", "content": note("note1")}] and len(model.seen[4]) == 5
    assert model.seen[4][-1]["content"] == meter(texts[3], 41)
    assert model.seen[7][2] == {"role": "user", "content": note("note3")} and len(model.seen[7]) == 5
    assert model.seen[7][-1]["content"] == meter(texts[4], 71)
    assert "note1" not in json.dumps(model.seen[7]) and "note2" not in json.dumps(model.seen[7])


def _assert_interleaved_prompts(model: Scripted) -> None:
    assert [prompt[1]["content"] for prompt in model.seen] == ["task-alpha", "task-beta", "task-alpha", "task-beta", "task-beta"]
    for index in (0, 2):
        assert "beta" not in json.dumps(model.seen[index])
    for index in (1, 3, 4):
        assert "alpha" not in json.dumps(model.seen[index])
    assert "wrote 5 characters to a.txt" in model.seen[2][-1]["content"]
    assert "wrote 4 characters to b.txt" in json.dumps(model.seen[4]) and "wrote 5 characters to c.txt" in model.seen[4][-1]["content"]


@pytest.mark.parametrize("shared", [True, False], ids=["shared-sandbox", "separate-sandboxes"])
def test_two_loops_interleave_on_one_model(tmp_path: Path, shared: bool) -> None:
    root_a = tmp_path / "a"
    root_a.mkdir()
    root_b = root_a if shared else tmp_path / "b"
    root_b.mkdir(exist_ok=True)
    model = Scripted([call(0, ("write", {"path": "a.txt", "content": "alpha"})), call(0, ("write", {"path": "b.txt", "content": "beta"})), "A done", call(0, ("write", {"path": "c.txt", "content": "gamma"})), "B done"])
    loop_a = ExecutionLoop(model, "task-alpha", Sandbox(root_a), tools=[Write])
    loop_b = ExecutionLoop(model, "task-beta", Sandbox(root_b), tools=[Write])
    turns = list(zip_longest(loop_a, loop_b))
    assert len(turns) == 3 and turns[2][0] is None
    assert all(step is None or step.error is None for turn in turns for step in turn)
    assert turns[0][0].outputs == ["wrote 5 characters to a.txt"] and turns[0][1].outputs == ["wrote 4 characters to b.txt"]
    assert turns[1][0].reply.content == "A done" and turns[1][1].outputs == ["wrote 5 characters to c.txt"] and turns[2][1].reply.content == "B done"
    _assert_interleaved_prompts(model)
    if shared:
        assert sorted(path.name for path in root_a.iterdir()) == ["a.txt", "b.txt", "c.txt"]
    else:
        assert [path.name for path in root_a.iterdir()] == ["a.txt"] and sorted(path.name for path in root_b.iterdir()) == ["b.txt", "c.txt"]
    assert (root_a / "a.txt").read_text() == "alpha" and (root_b / "b.txt").read_text() == "beta" and (root_b / "c.txt").read_text() == "gamma"
