from collections.abc import Callable
from typing import Any, ClassVar

import pytest

from tests.report_checks import assert_consecutive, assert_in_order
from tiny_harness.llms.model import Reply
from tiny_harness.main import ExecutionLoop
from tiny_harness.sandbox import Sandbox


class _C:
    USAGE: ClassVar[dict[str, int]] = {"prompt_tokens": 10, "completion_tokens": 5}
    VELVET_AUTHOR_SIGNATURE = "method maxOf (a b : Int) returns (r : Int)"
    VELVET_AUTHOR_BODY = f"import Velvet\n\n{VELVET_AUTHOR_SIGNATURE}\n  ensures r = max a b\ndo\n  return max a b\n"
    VELVET_AUTHOR_PROOF = "\nprove_correct maxOf by\n  velvet_vcgen [maxOf] with finish\n"
    VELVET_AUTHOR_EXPECTED = VELVET_AUTHOR_BODY + VELVET_AUTHOR_PROOF
    LEAN_AUTHOR_TEXT = "Define clampNonNeg (x : Int) : Int returning 0 when x < 0 and x otherwise."
    LEAN_AUTHOR_BAD = "```lean\ndef clampNonNeg (x : Int) : Int := true\n```"
    LEAN_AUTHOR_GOOD = "```lean\ndef clampNonNeg (x : Int) : Int := if x < 0 then 0 else x\n```"
    PROVER_STATEMENT = "theorem max_ge_left (a b : Int) (h : a ≥ b) : max a b = a := by sorry"
    PROVER_BAD = "```lean\nimport Mathlib\n\nlemma helper {a b : Int} (h : a ≥ b) : max a b = a := by\n  simpa [max_eq_left_iff] using h\n\ntheorem max_ge_left (a b : Int) (h : a ≥ b) : max a b = a := by\n  exact helper h\n```"
    PROVER_GOOD = "```lean\nimport Mathlib\n\nlemma helper {a b : Int} (h : a ≥ b) : max a b = a := by\n  omega\n\ntheorem max_ge_left (a b : Int) (h : a ≥ b) : max a b = a := by\n  exact helper h\n```"

    def __new__(cls) -> None:
        return None


def _record_and_step[T](messages: list[dict[str, Any]], sink: Callable[[list[dict[str, Any]]], None], step: Callable[[], T]) -> T:
    sink(messages)
    return step()


def _velvet_author_step(messages: list[dict[str, Any]], response_grammar: dict[str, Any] | None, turn: int, next_reply: Callable[[], Reply]) -> tuple[Reply, str | None]:
    assert response_grammar is None
    if turn == 2:
        assert messages[-1]["content"] == '["fail", "no verified theorem maxOf.spec"]'
    elif turn == 3:
        assert messages[-1]["content"] == '["ok", ""]'
    return next_reply(), None


def _make_velvet_author_model(*turns: Reply) -> tuple[Callable[..., tuple[Reply, str | None]], list[list[dict[str, Any]]]]:
    queue, seen = iter(turns), []

    def call(messages: list[dict[str, Any]], _tools: list[dict[str, object]], *, response_grammar: dict[str, Any] | None = None) -> tuple[Reply, str | None]:
        return _record_and_step(messages, seen.append, lambda: _velvet_author_step(messages, response_grammar, len(seen), lambda: next(queue)))

    return call, seen


@pytest.mark.usefixtures("tmp_cwd")
def test_velvet_author(capsys: pytest.CaptureFixture[str]) -> None:
    model, seen = _make_velvet_author_model(Reply(calls=[("write", {"path": "Program.lean", "content": _C.VELVET_AUTHOR_BODY}), ("verify_velvet", {"source": _C.VELVET_AUTHOR_BODY, "method": "maxOf"})], usage=dict(_C.USAGE)), Reply(calls=[("edit", {"path": "Program.lean", "old_text": "  return max a b\n", "new_text": "  return max a b\n" + _C.VELVET_AUTHOR_PROOF}), ("verify_velvet", {"source": _C.VELVET_AUTHOR_EXPECTED, "method": "maxOf"})], usage=dict(_C.USAGE)), Reply(content="Verified Program.lean.", usage=dict(_C.USAGE)))
    calls = [("velvet_author", {"prompt": "Return the larger of two integers a and b.", "signature": _C.VELVET_AUTHOR_SIGNATURE})]
    with Sandbox(temporary=True) as sandbox:
        (step,) = ExecutionLoop(model, calls, sandbox)
        assert list(sandbox.cwd.iterdir()) == []
    assert len(seen) == 3
    assert step.outputs == [_C.VELVET_AUTHOR_EXPECTED]
    assert_in_order(capsys.readouterr().out, "tool velvet_author\n", "tool write\n", "tool verify_velvet\n", "tool edit\n", "tool verify_velvet\n")


def _lean_author_step(tools: list[dict[str, object]], response_grammar: dict[str, Any] | None, tools_sink: Callable[[list[dict[str, object]]], None], next_turn: Callable[[], str]) -> tuple[Reply, str | None]:
    assert response_grammar is None
    tools_sink(tools)
    return Reply(content=next_turn(), usage=dict(_C.USAGE)), None


def _make_lean_author_model(*turns: str) -> tuple[Callable[..., tuple[Reply, str | None]], list[list[dict[str, Any]]], list[list[dict[str, object]]]]:
    queue, seen, tools_seen = iter(turns), [], []

    def call(messages: list[dict[str, Any]], tools: list[dict[str, object]], *, response_grammar: dict[str, Any] | None = None) -> tuple[Reply, str | None]:
        return _record_and_step(messages, seen.append, lambda: _lean_author_step(tools, response_grammar, tools_seen.append, lambda: next(queue)))

    return call, seen, tools_seen


@pytest.mark.usefixtures("tmp_cwd")
def test_lean_author(capsys: pytest.CaptureFixture[str]) -> None:
    model, seen, tools_seen = _make_lean_author_model(_C.LEAN_AUTHOR_BAD, _C.LEAN_AUTHOR_GOOD)
    with Sandbox(temporary=True) as sandbox:
        (step,) = ExecutionLoop(model, [("lean_author", {"text": _C.LEAN_AUTHOR_TEXT})], sandbox)
        assert list(sandbox.cwd.iterdir()) == []
    assert len(seen) == 2
    assert tools_seen == [[], []]
    assert [m["role"] for m in seen[0]] == ["system", "user"]
    assert _C.LEAN_AUTHOR_TEXT in seen[0][1]["content"]
    assert [m["role"] for m in seen[1]] == ["system", "user", "assistant", "user"]
    assert "def clampNonNeg (x : Int) : Int := true" in seen[1][2]["content"]
    assert seen[1][3]["content"].startswith("Lean rejected it:\n")
    assert "Type mismatch" in seen[1][3]["content"]
    assert step.outputs == ["definitions compiled:\ndef clampNonNeg (x : Int) : Int := if x < 0 then 0 else x"]
    assert_in_order(capsys.readouterr().out, "tool lean_author\n")


def _make_prover_model(*replies: str) -> tuple[Callable[[list[dict[str, Any]]], str], list[list[dict[str, Any]]]]:
    queue, seen = iter(replies), []

    def call(messages: list[dict[str, Any]]) -> str:
        return _record_and_step(messages, seen.append, lambda: next(queue))

    return call, seen


@pytest.mark.usefixtures("tmp_cwd")
def test_lean_prover(capsys: pytest.CaptureFixture[str]) -> None:
    model, seen = _make_prover_model(_C.PROVER_BAD, _C.PROVER_GOOD)
    with Sandbox(temporary=True) as sandbox:
        (step,) = ExecutionLoop(model, [("lean_prover", {"statement": _C.PROVER_STATEMENT})], sandbox)
        assert list(sandbox.cwd.iterdir()) == []
    assert len(seen) == 2
    assert [m["role"] for m in seen[0]] == ["system", "user"]
    assert [m["role"] for m in seen[1]] == ["system", "user", "assistant", "user"]
    assert seen[1][3]["content"].startswith("Lean rejected it:\n")
    assert "max_eq_left_iff" in seen[1][3]["content"]
    output = step.outputs[0]
    assert output.startswith("proof verified:\n")
    assert "Mathlib" not in output
    assert "theorem helper" in output
    assert_consecutive(output, "proof verified:", "theorem helper {a b : Int} (h : a ≥ b) : max a b = a := by", "omega")
    assert_consecutive(output, "theorem max_ge_left (a b : Int) (h : a ≥ b) : max a b = a := by", "exact helper h")
    assert_in_order(output, "proof verified:", "theorem helper", "theorem max_ge_left")
    assert_in_order(capsys.readouterr().out, "tool lean_prover\n")
