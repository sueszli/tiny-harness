import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.test_tools import dispatch
from tiny_harness.agents.python_author import PythonAuthor
from tiny_harness.llms.model import Reply
from tiny_harness.sandbox import Sandbox


class _Const:
    def __new__(cls) -> None:
        assert False, cls

    text = "Write a function that doubles an integer and assert it works on 3."
    bad = '```python\ndef double(x: int) -> int:\n    return x + "bad"\n\nassert double(3) == 6\n```'
    good = "```python\ndef double(x: int) -> int:\n    return 2 * x\n\nassert double(3) == 6\n```"
    expected = "def double(x: int) -> int:\n    return 2 * x\n\nassert double(3) == 6"


def _step_scripted(queue: Iterator[str | tuple[Reply, str | None]], record: Callable[[list[dict[str, Any]]], None], messages: list[dict[str, Any]], tools: list[dict[str, object]]) -> tuple[Reply, str | None]:
    assert tools == []
    record(messages)
    turn = next(queue)
    return (Reply(content=turn), None) if isinstance(turn, str) else turn


def _scripted_model(*turns: str | tuple[Reply, str | None]) -> Any:
    queue = iter(turns)
    seen: list[list[dict[str, Any]]] = []

    def model(messages: list[dict[str, Any]], tools: list[dict[str, object]]) -> tuple[Reply, str | None]:
        return _step_scripted(queue, seen.append, messages, tools)

    model.seen = seen
    return model


def author(tmp_path: Path, model: Any, text: str = _Const.text) -> str:
    result = dispatch([("python_author", {"text": text})], Sandbox(tmp_path), [PythonAuthor], model)[0]
    assert not list(tmp_path.iterdir())
    return result


def test_author_retries_from_python_error_and_succeeds(tmp_path: Path) -> None:
    model = _scripted_model(_Const.bad, _Const.good)
    found = author(tmp_path, model)
    assert found == f"python executed:\n{_Const.expected}"
    assert PythonAuthor(_Const.text, model=_scripted_model(_Const.bad, _Const.good)) == found
    assert len(model.seen) == 2
    assert [m["role"] for m in model.seen[0]] == ["system", "user"]
    assert _Const.text in model.seen[0][1]["content"]
    assert [m["role"] for m in model.seen[1]] == ["system", "user", "assistant", "user"]
    assert 'return x + "bad"' in model.seen[1][2]["content"]
    assert model.seen[1][3]["content"].startswith("Python rejected it:\n")
    assert "TypeError" in model.seen[1][3]["content"]
    assert model.seen[1][3]["content"].endswith("Return the complete corrected Python code in a ```python block.")


@pytest.mark.parametrize(("reply", "expected"), [("```python\nimport math\n\nassert math.gcd(12, 18) == 6\n```", "import math\n\nassert math.gcd(12, 18) == 6"), ("```py\nassert sum([1, 2, 3]) == 6\n```", "assert sum([1, 2, 3]) == 6"), ("```python3\nassert pow(2, 5) == 32\n```", "assert pow(2, 5) == 32"), ('````python\nmsg = "```"\nassert msg == "```"\n````', 'msg = "```"\nassert msg == "```"'), ("{note}\n```python\nok = 1\nassert ok == 1\n```", "ok = 1\nassert ok == 1"), ("```python\n1 / 0\n```\nFinal:\n```python\nx = 2 + 2\nassert x == 4\n```", "x = 2 + 2\nassert x == 4"), (json.dumps({"content": "```python\nx = 21 * 2\nassert x == 42\n```", "calls": []}), "x = 21 * 2\nassert x == 42")])
def test_author_accepts_valid_python_and_cli_envelopes(tmp_path: Path, reply: str, expected: str) -> None:
    assert author(tmp_path, _scripted_model(reply)) == f"python executed:\n{expected}"


@pytest.mark.parametrize(("reply", "why"), [("just prose", "no ```python block"), ("````python\nx = 1\n```", "no ```python block"), ("```bash\necho 1\n```", "no ```python block"), ("```python\n   \n```", "empty"), ("```python\ndef broken(:\n    pass\n```", "SyntaxError"), (_Const.bad, "TypeError"), ("```python\nassert 1 == 2\n```", "AssertionError")])
def test_author_rejects_bad_artifacts_and_bounds_retries(tmp_path: Path, reply: str, why: str) -> None:
    model = _scripted_model(reply, "no python block", "no python block", "no python block")
    found = author(tmp_path, model)
    first = found.split("\n\ntry 2: ")[0]
    assert first.startswith("no runnable python\n\ntry 1: ") and why in first
    assert len(model.seen) == PythonAuthor.max_steps
    assert all([m["role"] for m in turn] in (["system", "user"], ["system", "user", "assistant", "user"]) for turn in model.seen)


def test_author_retries_non_envelope_json_and_succeeds(tmp_path: Path) -> None:
    model = _scripted_model('{"not":"an envelope"}', '{"content": "prose", "calls": []}', '{"content": "```python\\n1 / 0\\n```", "calls": []}', _Const.good)
    assert author(tmp_path, model) == f"python executed:\n{_Const.expected}"
    assert len(model.seen) == 4


@pytest.mark.parametrize("empty", ["", '{"content":" ","calls":[]}'])
def test_author_bounds_retry_context_and_empty_reply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty: str) -> None:
    huge_code = "x = " + "1 + " * 700 + "bad_name"
    monkeypatch.setattr("tiny_harness.agents.python_author.RunPython", lambda code, **_: ("fail", "E" * 1500) if "bad_name" in code else ("ok", ""))
    model = _scripted_model(empty, f"```python\n{huge_code}\n```", _Const.good)
    assert author(tmp_path, model) == f"python executed:\n{_Const.expected}"
    assert [m["role"] for m in model.seen[1]] == ["system", "user"]
    assert [m["role"] for m in model.seen[2]] == ["system", "user", "assistant", "user"]
    assert len(model.seen[2][2]["content"]) == len("```python\n\n```") + 2000
    assert model.seen[2][3]["content"] == f"Python rejected it:\n{'E' * 1000}\nReturn the complete corrected Python code in a ```python block."


def test_author_handles_timeout_empty_output_and_infra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    outcomes = iter([("timeout", "python timeout after 10.0s"), ("timeout", ""), ("fail", ""), ("ok", "")])
    monkeypatch.setattr("tiny_harness.agents.python_author.RunPython", lambda _code, **_: next(outcomes))
    model = _scripted_model(_Const.good, _Const.good, _Const.good, _Const.good)
    assert author(tmp_path, model) == f"python executed:\n{_Const.expected}"
    assert "python timeout after 10.0s" in model.seen[1][3]["content"]
    assert "Python execution timed out" in model.seen[2][3]["content"]
    assert "Python execution failed" in model.seen[3][3]["content"]
    monkeypatch.setattr("tiny_harness.agents.python_author.RunPython", lambda _code, **_: ("infra", "bwrap unavailable"))
    infra_model = _scripted_model(_Const.good, _Const.good)
    assert author(tmp_path, infra_model) == "error: bwrap unavailable"
    assert len(infra_model.seen) == 1
    monkeypatch.setattr("tiny_harness.agents.python_author.RunPython", lambda _code, **_: ("infra", ""))
    empty_infra = _scripted_model(_Const.good, _Const.good)
    assert author(tmp_path, empty_infra) == "error: Python runner unavailable"
    assert len(empty_infra.seen) == 1


def test_author_rejects_blank_text_without_calling_model(tmp_path: Path) -> None:
    model = _scripted_model()
    assert author(tmp_path, model, " \t\n ") == "error: text must not be blank"
    assert model.seen == []


@pytest.mark.parametrize(("turn", "error"), [((Reply(), "error: backend unavailable"), "backend unavailable"), ((Reply(), "error: bad tool call format. none ran"), "bad tool call"), ((Reply(calls=[("bash", {})]), None), "tool calls"), ((Reply(content='{"content":3,"calls":[]}'), None), "invalid"), ((Reply(content='{"content":"ok","calls":[{}]}'), None), "invalid"), ((Reply(content='{"content":"ok","calls":[],"extra":1}'), None), "invalid")])
def test_author_reports_model_and_envelope_errors(tmp_path: Path, turn: tuple[Reply, str | None], error: str) -> None:
    result = author(tmp_path, _scripted_model(turn))
    assert result.startswith("error: ")
    assert error in result
