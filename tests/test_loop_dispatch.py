import itertools
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import Mock

import pytest

from tiny_harness.agents.agent import Agent
from tiny_harness.main import ExecutionLoop
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.compact import Compact
from tiny_harness.tools.tool import Tool


class State:
    RAN: ClassVar[list[str]] = []
    SEEN: ClassVar[list[object]] = []
    STATE: ClassVar[dict[str, Any]] = {}
    IMAGES = (("label", b"png"),)

    def __new__(cls) -> None:
        pass


class Ok(Tool):
    _description = "records its label"

    def __new__(cls, label: str = "x") -> str:
        State.RAN.append(label)
        return f"ok:{label}"


class Plain(Tool):
    _description = "takes nothing from the harness"

    def __new__(cls) -> str:
        return "plain"


class Needs(Tool):
    _description = "needs the sandbox"

    def __new__(cls, *, sandbox: Sandbox) -> str:
        State.SEEN.append(sandbox)
        return "needs"


class Ctx(Tool):
    _description = "lists the injected context"

    def __new__(cls, value: str, **context: object) -> str:
        return json.dumps(sorted(context))


class ReqModel(Tool):
    _description = "needs the loop model"

    def __new__(cls, *, model: object) -> str:
        State.RAN.append("req_model")
        return f"model:{model is not None}"


class OptModel(Tool):
    _description = "takes the loop model when there is one"

    def __new__(cls, *, model: object = None) -> str:
        return "model:none" if model is None else "model:set"


class Limits(Tool):
    _description = "reports the output limits"
    _excluded_parameters = ("_max_chars", "_split_output")

    def __new__(cls, *, _max_chars: int = -1, _split_output: Callable[[str], object] | None = None) -> str:
        return json.dumps([_max_chars, None if _split_output is None else _split_output("x" * 100001) is not None])


class Emit(Tool):
    _description = "returns a configured value"

    def __new__(cls) -> object:
        return State.STATE["value"]


class EmitAgent(Agent):
    _description = "returns a configured value"

    def __new__(cls) -> object:
        return State.STATE["value"]


class EmitReport(Agent):
    _description = "returns a configured value"
    report_key = "report"

    def __new__(cls) -> object:
        return State.STATE["value"]


class EmitLimited(Agent):
    _description = "returns a configured value"
    complete_report_limit = 10

    def __new__(cls) -> object:
        return State.STATE["value"]


class BoomTool(Tool):
    _description = "raises a configured exception"

    def __new__(cls) -> str:
        return Mock(side_effect=State.STATE["exception"])()


class BoomAgent(Agent):
    _description = "raises a configured exception"

    def __new__(cls) -> str:
        return Mock(side_effect=State.STATE["exception"])()


class Seq(Tool):
    _description = "sums integers"

    def __new__(cls, xs: list[int]) -> str:
        return str(sum(xs))


class Cases:
    ALL_TOOLS: ClassVar[list[type[Tool]]] = [Ok, Plain, Needs, Ctx, ReqModel, OptModel, Limits, Emit, EmitAgent, EmitReport, EmitLimited, BoomTool, BoomAgent, Seq, Compact]
    SHAPES = tuple(kinds for size in (1, 2, 3) for kinds in itertools.product(("ok", "unknown", "bad_args", "compact", "needs_model"), repeat=size))
    INJECTION = (pytest.param(("plain", {}), False, "plain", id="plain-no-model"), pytest.param(("plain", {}), True, "plain", id="plain-model"), pytest.param(("needs", {}), False, "needs", id="sandbox-no-model"), pytest.param(("needs", {}), True, "needs", id="sandbox-model"), pytest.param(("ctx", {"value": "v"}), False, '["sandbox"]', id="kwargs-no-model"), pytest.param(("ctx", {"value": "v"}), True, '["sandbox"]', id="kwargs-model"), pytest.param(("req_model", {}), False, "error: req_model needs a model", id="required-model-missing"), pytest.param(("req_model", {}), True, "model:True", id="required-model-given"), pytest.param(("opt_model", {}), False, "model:none", id="optional-model-missing"), pytest.param(("opt_model", {}), True, "model:set", id="optional-model-given"), pytest.param(("limits", {}), False, "[30000, true]", id="limits-no-model"), pytest.param(("limits", {}), True, "[30000, true]", id="limits-model"))
    FORMATS = (pytest.param("emit", "short", "short", id="tool-str"), pytest.param("emit", "", "", id="tool-empty-str"), pytest.param("emit", ("text", ()), "text", id="tool-text-without-images"), pytest.param("emit", ("text", State.IMAGES), ("text", State.IMAGES), id="tool-text-with-images"), pytest.param("emit", ("text", []), '["text", []]', id="tool-list-is-not-images"), pytest.param("emit", ("ok", ""), '["ok", ""]', id="tool-status-pair"), pytest.param("emit", ("a", "b", "c"), '["a", "b", "c"]', id="tool-triple"), pytest.param("emit", {"a": "≥"}, '{"a": "≥"}', id="tool-dict-keeps-unicode"), pytest.param("emit", ["x", 1], '["x", 1]', id="tool-list"), pytest.param("emit", 5, "5", id="tool-int"), pytest.param("emit", None, "null", id="tool-none"), pytest.param("emit_agent", "short", "short", id="agent-str"), pytest.param("emit_agent", ("text", ()), '["text", []]', id="agent-tuple-is-json"), pytest.param("emit_agent", {"a": 1}, '{"a": 1}', id="agent-dict"), pytest.param("emit_report", {"report": "R", "other": 1}, "R", id="report-key-selects"), pytest.param("emit_report", {"report": ["x"]}, '["x"]', id="report-key-non-str-is-json"), pytest.param("emit_report", {"other": 1}, "error: emit_report failed: KeyError('report')", id="report-key-missing"), pytest.param("emit_report", "plain", "plain", id="report-key-ignored-for-str"), pytest.param("emit_report", 5, "5", id="report-key-ignored-for-int"), pytest.param("emit_limited", "x" * 10, "x" * 10, id="limit-exact"), pytest.param("emit_limited", "x" * 11, "error: report exceeds 10 characters, narrow the target", id="limit-over"), pytest.param("emit_limited", {"a": 1}, '{"a": 1}', id="limit-ignored-for-dict"))
    FAILURES = (pytest.param((lambda: AssertionError("x"), "error: x", "error: x"), id="assertion"), pytest.param((lambda: AssertionError("error: x"), "error: error: x", "error: boom_agent failed: x"), id="prefixed-assertion"), pytest.param((lambda: AssertionError(""), "error: ", "error: "), id="empty-assertion"), pytest.param((lambda: RuntimeError("x"), RuntimeError, "error: boom_agent failed: RuntimeError('x')"), id="runtime-error"), pytest.param((lambda: KeyError("k"), KeyError, "error: boom_agent failed: KeyError('k')"), id="key-error"), pytest.param((lambda: KeyboardInterrupt(), KeyboardInterrupt, KeyboardInterrupt), id="interrupt"))

    def __new__(cls) -> None:
        pass


@pytest.fixture(autouse=True)
def reset() -> None:
    State.RAN.clear()
    State.SEEN.clear()
    State.STATE.clear()


def run(calls: list[tuple[str, dict[str, object]]], tools: list[type[Tool]], sandbox: Sandbox, model: object = None) -> list[Any]:
    (step,) = ExecutionLoop(model, calls, sandbox, tools=tools)
    return step.batch_outputs


def emit(name: str, value: object, sandbox: Sandbox) -> Any:
    State.STATE["value"] = value
    (output,) = run([(name, {})], Cases.ALL_TOOLS, sandbox)
    return output


def make_call(kind: str, index: int) -> tuple[str, dict[str, object]]:
    return {"ok": ("ok", {"label": str(index)}), "unknown": ("ghost", {}), "bad_args": ("ok", {"nope": index}), "compact": ("compact", {"summary": "s"}), "needs_model": ("req_model", {})}[kind]


def denial(kind: str, size: int, model_given: bool) -> str | None:
    match kind:
        case "unknown":
            return "error: tool 'ghost' was not offered"
        case "bad_args":
            return "error: nope: "
        case "compact" if size > 1:
            return "error: call compact alone"
        case "needs_model" if not model_given:
            return "error: req_model needs a model"
    return None


@pytest.mark.parametrize("model_given", [False, True], ids=["no-model", "model"])
@pytest.mark.parametrize("kinds", Cases.SHAPES, ids="-".join)
def test_one_denied_call_denies_the_whole_batch(tmp_path: Path, kinds: tuple[str, ...], model_given: bool) -> None:
    calls = [make_call(kind, index) for index, kind in enumerate(kinds)]
    outputs = run(calls, [Ok, ReqModel, Compact], Sandbox(tmp_path), object() if model_given else None)
    assert len(outputs) == len(kinds)
    reasons = [denial(kind, len(kinds), model_given) for kind in kinds]
    if any(reasons):
        first = next(index for index, reason in enumerate(reasons) if reason)
        assert State.RAN == []
        for index, output in enumerate(outputs):
            if index == first:
                assert output.startswith(reasons[first])
            else:
                assert output == f"error: skipped because call {first + 1} was denied"
        return
    assert State.RAN == [str(index) if kind == "ok" else "req_model" for index, kind in enumerate(kinds) if kind in ("ok", "needs_model")]
    for index, (kind, output) in enumerate(zip(kinds, outputs)):
        if kind == "ok":
            assert output == f"ok:{index}"
        elif kind == "compact":
            assert output.startswith("Handoff note.")
        else:
            assert output == "model:True"


@pytest.mark.parametrize(("call", "model_given", "expected"), Cases.INJECTION)
def test_only_declared_context_is_injected(tmp_path: Path, call: tuple[str, dict[str, object]], model_given: bool, expected: str) -> None:
    sandbox = Sandbox(tmp_path)
    assert run([call], Cases.ALL_TOOLS, sandbox, object() if model_given else None) == [expected]
    assert State.SEEN == ([sandbox] if call[0] == "needs" else [])


@pytest.mark.parametrize("argument", ["sandbox", "model", "_max_chars", "_split_output", "context"])
def test_context_names_cannot_be_passed_by_the_model(tmp_path: Path, argument: str) -> None:
    calls: list[tuple[str, dict[str, object]]] = [("ok", {"label": "a"}), ("limits", {argument: 1})]
    skipped, rejected = run(calls, Cases.ALL_TOOLS, Sandbox(tmp_path))
    assert skipped == "error: skipped because call 2 was denied" and rejected.startswith(f"error: {argument}: ")
    assert State.RAN == []


@pytest.mark.parametrize(("name", "value", "expected"), Cases.FORMATS)
def test_results_are_formatted_by_kind(tmp_path: Path, name: str, value: object, expected: object) -> None:
    assert emit(name, value, Sandbox(tmp_path)) == expected


def test_agent_given_images_fails_to_serialize(tmp_path: Path) -> None:
    assert emit("emit_agent", ("text", State.IMAGES), Sandbox(tmp_path)).startswith("error: emit_agent failed: TypeError(")


def test_a_complete_report_is_never_clipped_but_other_text_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ExecutionLoop, "_max_chars", 5)
    monkeypatch.setattr(EmitLimited, "complete_report_limit", 300)
    sandbox = Sandbox(tmp_path)
    assert emit("emit_limited", "y" * 300, sandbox) == "y" * 300
    assert emit("emit_limited", "y" * 301, sandbox) == "error: report exceeds 300 characters, narrow the target"
    clipped = emit("emit_agent", "y" * 300, sandbox)
    assert "characters cut" in clipped and clipped.startswith("yy") and len(clipped) < 300
    assert "characters cut" in emit("emit", "y" * 300, sandbox)


@pytest.mark.parametrize("kind", ["tool", "agent"])
@pytest.mark.parametrize("case", Cases.FAILURES)
def test_failures_become_text_only_where_they_should(tmp_path: Path, case: tuple[Callable[[], BaseException], object, object], kind: str) -> None:
    make, tool_expected, agent_expected = case
    State.STATE["exception"] = make()
    name, expected = ("boom_tool", tool_expected) if kind == "tool" else ("boom_agent", agent_expected)
    if isinstance(expected, type):
        with pytest.raises(expected):
            run([(name, {})], Cases.ALL_TOOLS, Sandbox(tmp_path))
        return
    assert run([(name, {})], Cases.ALL_TOOLS, Sandbox(tmp_path)) == [expected]


def test_a_failure_in_the_middle_does_not_stop_the_batch(tmp_path: Path) -> None:
    State.STATE["exception"] = AssertionError("error: x")
    calls: list[tuple[str, dict[str, object]]] = [("ok", {"label": "a"}), ("boom_agent", {}), ("boom_tool", {}), ("ok", {"label": "b"})]
    assert run(calls, Cases.ALL_TOOLS, Sandbox(tmp_path)) == ["ok:a", "error: boom_agent failed: x", "error: error: x", "ok:b"]
    assert State.RAN == ["a", "b"]


def test_a_tool_crash_propagates_after_earlier_calls_ran(tmp_path: Path) -> None:
    State.STATE["exception"] = RuntimeError("x")
    calls: list[tuple[str, dict[str, object]]] = [("ok", {"label": "a"}), ("boom_tool", {}), ("ok", {"label": "b"})]
    with pytest.raises(RuntimeError, match="x"):
        run(calls, Cases.ALL_TOOLS, Sandbox(tmp_path))
    assert State.RAN == ["a"]


def marker(cut: int) -> str:
    return f"\n[{cut} characters cut, read files in parts with offset and limit, filter long command output]\n"


@pytest.mark.parametrize("limit", [0, 1, 2, 3, 100, 101])
def test_clipping_keeps_both_ends_exactly_when_the_cut_outweighs_the_marker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int) -> None:
    monkeypatch.setattr(ExecutionLoop, "_max_chars", limit)
    sandbox = Sandbox(tmp_path)
    clipped_lengths = []
    for length in range(limit + 201):
        text = "".join(chr(97 + index % 26) for index in range(length))
        output = emit("emit", text, sandbox)
        cut = length - limit
        if cut <= len(marker(cut)):
            assert output == text, length
            continue
        clipped_lengths.append(length)
        assert output == text[: limit // 2] + marker(cut) + text[length - (limit + 1) // 2 :], length
        assert len(output) == limit + len(marker(cut)), length
    assert clipped_lengths and clipped_lengths[-1] == limit + 200


def test_clipping_applies_to_errors_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ExecutionLoop, "_max_chars", 200)
    (output,) = run([("x" * 1000, {})], Cases.ALL_TOOLS, Sandbox(tmp_path))
    assert output.startswith("error: tool 'x") and output.endswith("' was not offered") and "characters cut" in output and len(output) < 320


@pytest.mark.parametrize(("arguments", "expected"), [pytest.param({"xs": [1, 2, 3]}, "6", id="valid"), pytest.param({"xs": []}, "0", id="empty-list"), pytest.param({"xs": [1, "a"]}, "error: xs.1: ", id="bad-element-names-its-index"), pytest.param({"xs": [1, "a", "b"]}, "error: xs.1: ", id="only-the-first-error"), pytest.param({"xs": "12"}, "error: xs: ", id="wrong-container"), pytest.param({}, "error: xs: Missing required argument", id="missing"), pytest.param({"xs": [1], "ys": [2]}, "error: ys: ", id="unknown-name")])
def test_validation_errors_name_the_first_bad_argument(tmp_path: Path, arguments: dict[str, object], expected: str) -> None:
    (output,) = run([("seq", arguments)], Cases.ALL_TOOLS, Sandbox(tmp_path))
    if not expected.startswith("error:"):
        assert output == expected
        return
    assert output.startswith(expected)
    assert "xs.2" not in output
