import itertools
import json
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar, Self
from unittest.mock import Mock

import pytest

from tiny_harness.agents.agent import Agent
from tiny_harness.llms.model import Model, Reply
from tiny_harness.main import ExecutionLoop
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.bash import Bash
from tiny_harness.tools.edit import Edit
from tiny_harness.tools.read import Read
from tiny_harness.tools.tool import Tool
from tiny_harness.tools.write import Write


class Const:
    CONTEXT_FULL = "error: context full. your last reply was dropped. call compact alone"
    USAGE: ClassVar[dict[str, int]] = {"prompt_tokens": 1, "completion_tokens": 1}
    OPTIONS = tuple(itertools.product(("str", "list"), (None, 5), (None, 10), (None, b"x"), (False, True), (False, True), (None, 5), (None, "c")))
    EXPIRED = (pytest.param(([Bash], ("bash", {"command": "true"}), "error: timed out after 120 seconds"), id="bash"), pytest.param(([Bash], ("bash", {"command": "true", "timeout": 7}), "error: timed out after 7 seconds"), id="bash-timeout"), pytest.param(([Write], ("write", {"path": "a", "content": "x"}), "error: write failed: a: timed out"), id="write"), pytest.param(([Read], ("read", {"path": "a"}), "error: reading a timed out"), id="read"), pytest.param(([Edit], ("edit", {"path": "a", "old_text": "x", "new_text": "y"}), "error: reading a timed out"), id="edit"), pytest.param(([Read], ("read", {"path": "p.pdf"}), "error: reading p.pdf timed out"), id="pdf"))
    NON_FATAL: ClassVar[dict[str, Callable[[Sandbox], object]]] = {"nul-byte": lambda sandbox: sandbox(["a\0b"], 5), "oversized-argument": lambda sandbox: sandbox(["x" * (1 << 17)], 5), "zero-timeout": lambda sandbox: sandbox(["true"], 0), "negative-timeout": lambda sandbox: sandbox(["true"], -1), "negative-keep": lambda sandbox: sandbox(["true"], 5, -1)}
    DEGENERATE = ("", ".", "./", "..", "sub/..", "/", "<workspace>")
    QUIET_FAILURES = (pytest.param(([Reply(calls=[("ghost", {})], usage=dict(USAGE)), Reply(calls=[("ghost", {})], usage=dict(USAGE))], "stopped after 2 steps", "error: stopped after 2 steps"), id="out-of-steps"), pytest.param(([(Reply(usage={"prompt_tokens": 123, "completion_tokens": 0}), CONTEXT_FULL)], "context full at 123 tokens", "error: context full at 123 tokens"), id="context-full"), pytest.param(([(Reply(usage=dict(USAGE)), "error: backend down")], "error: backend down", "error: quiet failed: backend down"), id="driver-error"))

    def __new__(cls) -> None:
        pass


class Scripted(Model, abstract=True):
    @staticmethod
    def _decode_reply(reply: Reply | tuple[Reply, str | None] | str) -> tuple[Reply, str | None]:
        if isinstance(reply, tuple):
            return reply
        if isinstance(reply, str):
            return Reply(content=reply, usage=dict(Const.USAGE)), None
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


class Pure(Tool):
    _description = "never touches the sandbox"

    def __new__(cls) -> str:
        return "pure"


class Child(Agent):
    _description = "runs a child loop in its own workspace"
    tools = (Read, Write, Bash)
    max_steps = 5
    _execute: ClassVar[Callable[[Model, str, dict[str, str], str], str]]

    def __new__(cls, prompt: str, *, model: Model) -> str:
        return cls._execute(model, prompt, {"seed.txt": "seed"}, "child system")


class Quiet(Agent):
    _description = "runs a child loop without tools"
    tools = ()
    max_steps = 2
    _execute: ClassVar[Callable[[Model, str, dict[str, str], str], str]]

    def __new__(cls, prompt: str, *, model: Model) -> str:
        return cls._execute(model, prompt, {}, "quiet system")


def turn(*calls: tuple[str, dict[str, object]]) -> Reply:
    return Reply(calls=list(calls), usage=dict(Const.USAGE))


def batch(calls: list[tuple[str, dict[str, object]]], tools: list[type[Tool]], sandbox: Sandbox, model: object = None) -> list[Any]:
    (step,) = ExecutionLoop(model, calls, sandbox, tools=tools)
    return step.batch_outputs


def forbid_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Sandbox, "_launch", lambda *_args, **_kwargs: pytest.fail("launched a sandbox"))


def _build_dispatch_kwargs(option: tuple[Any, ...]) -> dict[str, Any]:
    _kind, timeout_option, keep_option, stdin_option, stdout_only, restore, max_bytes, content = option
    kwargs: dict[str, Any] = {}
    for name, value in (("timeout", timeout_option), ("keep", keep_option), ("stdin", stdin_option), ("max_bytes", max_bytes), ("content", content)):
        if value is not None:
            kwargs[name] = value
    if stdout_only:
        kwargs["stdout_only"] = True
    if restore:
        kwargs["restore_permissions"] = True
    return kwargs


def _expected_dispatch(option: tuple[Any, ...]) -> tuple[str | None, object, list[tuple[object, ...]]]:
    kind, timeout_option, keep_option, stdin_option, stdout_only, restore, max_bytes, content = option
    command_options = timeout_option is not None or keep_option is not None or stdin_option is not None or stdout_only or restore
    if kind == "str":
        if command_options:
            return "command options require an argument list", None, []
        if content is not None and max_bytes is not None:
            return "a write takes content without a byte limit", None, []
        if content is not None:
            return None, None, [("write", "file", "c")]
        if max_bytes is not None:
            return None, b"bytes", [("read_bytes", "file", 5)]
        return None, "text", [("read", "file")]
    if timeout_option is None or max_bytes is not None or content is not None:
        return "a command takes a timeout and no file options", None, []
    expected: list[tuple[object, ...]] = [("execute", ["cmd"], timeout_option, 1 << 17 if keep_option is None else keep_option, stdin_option, stdout_only), *([("restore",)] if restore else [])]
    return None, (0, b"out"), expected


@pytest.mark.parametrize("option", Const.OPTIONS, ids=[str(index) for index in range(len(Const.OPTIONS))])
def test_call_dispatch_matrix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, option: tuple[Any, ...]) -> None:
    log: list[tuple[object, ...]] = []
    stubs = (("_execute", lambda _box, argv, timeout, keep=1 << 17, *, stdin=None, stdout_only=False: (log.append(("execute", argv, timeout, keep, stdin, stdout_only)), (0, b"out"))[1]), ("_write", lambda _box, path, content: log.append(("write", path, content))), ("_read_bytes", lambda _box, path, *, max_bytes=10 << 20: (log.append(("read_bytes", path, max_bytes)), b"bytes")[1]), ("_read", lambda _box, path: (log.append(("read", path)), "text")[1]), ("_restore_permissions", lambda _box: log.append(("restore",))))
    for name, function in stubs:
        monkeypatch.setattr(Sandbox, name, function)
    kwargs = _build_dispatch_kwargs(option)
    target: str | list[str] = ["cmd"] if option[0] == "list" else "file"
    sandbox = Sandbox(tmp_path)
    error, result, expected = _expected_dispatch(option)
    if error is not None:
        with pytest.raises(AssertionError, match=re.escape(error)):
            sandbox(target, **kwargs)
        assert log == []
        return
    assert sandbox(target, **kwargs) == result
    assert log == expected


@pytest.mark.parametrize("case", Const.EXPIRED)
def test_an_expired_deadline_times_out_every_tool_without_launching(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: tuple[list[type[Tool]], tuple[str, dict[str, object]], str]) -> None:
    tools, call, expected = case
    forbid_launch(monkeypatch)
    sandbox = Sandbox(tmp_path, timeout=0)
    assert batch([call], tools, sandbox) == [expected]
    assert sandbox.fatal_error is None and list(tmp_path.iterdir()) == []


def test_the_launch_timeout_is_clamped_to_the_shared_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[float] = []
    monkeypatch.setattr(Sandbox, "_launch", lambda _box, _argv, timeout, *_args, **_kwargs: (seen.append(timeout), (0, b""))[1])
    bounded = Sandbox(tmp_path, timeout=100)
    bounded(["true"], 1000)
    bounded(["true"], 5)
    Sandbox(tmp_path)(["true"], 1000)
    assert 99 < seen[0] <= 100 and seen[1] == 5 and seen[2] == 1000


def test_a_launch_failure_is_fatal_and_visible_but_does_not_stop_the_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Sandbox, "_launch", Mock(side_effect=AssertionError("sandbox failed to start: boom")))
    sandbox = Sandbox(tmp_path)
    assert batch([("bash", {"command": "true"}), ("pure", {})], [Bash, Pure], sandbox) == ["error: sandbox failed to start: boom", "pure"]
    assert sandbox.fatal_error == "sandbox failed to start: boom"
    direct = Sandbox(tmp_path)
    with pytest.raises(AssertionError, match="sandbox failed to start: boom"):
        direct(["true"], 5)
    assert direct.fatal_error == "sandbox failed to start: boom"


@pytest.mark.parametrize("name", Const.NON_FATAL)
def test_rejected_input_never_marks_the_sandbox_unusable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    forbid_launch(monkeypatch)
    sandbox = Sandbox(tmp_path)
    with pytest.raises(AssertionError):
        Const.NON_FATAL[name](sandbox)
    assert sandbox.fatal_error is None


def test_a_freed_sandbox_refuses_commands_without_marking_itself_fatal(monkeypatch: pytest.MonkeyPatch) -> None:
    forbid_launch(monkeypatch)
    sandbox = Sandbox(temporary=True)
    with sandbox:
        pass
    with pytest.raises(AssertionError, match="sandbox has been freed"):
        sandbox(["true"], 5)
    assert sandbox.fatal_error is None


@pytest.mark.parametrize(("argv", "allowed"), [pytest.param(["x" * 131071], True, id="ascii-just-under"), pytest.param(["x" * 131072], False, id="ascii-at-limit"), pytest.param(["é" * 65535 + "a"], True, id="multibyte-just-under"), pytest.param(["é" * 65536], False, id="multibyte-at-limit"), pytest.param(["ok", "x" * 131071], True, id="later-argument-just-under"), pytest.param(["ok", "x" * 131072], False, id="later-argument-at-limit"), pytest.param(["ok", "a\0"], False, id="later-argument-nul")])
def test_argument_limit_counts_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str], allowed: bool) -> None:
    monkeypatch.setattr(Sandbox, "_launch", lambda *_args, **_kwargs: (0, b"ok"))
    sandbox = Sandbox(tmp_path)
    if allowed:
        assert sandbox(argv, 5) == (0, b"ok")
        return
    with pytest.raises(AssertionError, match="NUL byte or is over 128 KiB"):
        sandbox(argv, 5)


@pytest.mark.parametrize("code", [None, 0, 1, 153])
@pytest.mark.parametrize("size", [3, 4, 5])
def test_read_bytes_outcome_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int | None, size: int) -> None:
    calls: list[tuple[list[str], float, int]] = []
    monkeypatch.setattr(Sandbox, "_execute", lambda _box, argv, timeout, keep=1 << 17, **_kwargs: (calls.append((argv, timeout, keep)), (code, b"e" * size))[1])
    sandbox = Sandbox(tmp_path)
    message: str | None
    if code == 153:
        message = "p exceeds the sandbox file size limit"
    elif code is None:
        message = "reading p timed out"
    elif code != 0:
        message = "e" * size
    elif size > 4:
        message = "p is larger than 4 bytes"
    else:
        message = None
    if message is None:
        assert sandbox("p", max_bytes=4) == b"e" * size
    else:
        with pytest.raises(AssertionError) as raised:
            sandbox("p", max_bytes=4)
        assert str(raised.value) == message
    assert calls == [(["head", "-c", "5", "--", str(sandbox.cwd / "p")], 30, 5)]


@pytest.mark.parametrize("max_bytes", [-1, 0, 64 << 20, 65 << 20])
def test_read_bytes_rejects_unreasonable_limits_before_launching(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_bytes: int) -> None:
    monkeypatch.setattr(Sandbox, "_execute", lambda *_args, **_kwargs: pytest.fail("executed a command"))
    with pytest.raises(AssertionError):
        Sandbox(tmp_path)("p", max_bytes=max_bytes)


@pytest.mark.parametrize("max_bytes", [1, (64 << 20) - 1])
def test_read_bytes_accepts_the_extreme_valid_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, max_bytes: int) -> None:
    seen: list[list[str]] = []
    monkeypatch.setattr(Sandbox, "_execute", lambda _box, argv, *_args, **_kwargs: (seen.append(argv), (0, b"x"))[1])
    assert Sandbox(tmp_path)("p", max_bytes=max_bytes) == b"x" and seen[0][:3] == ["head", "-c", str(max_bytes + 1)]


@pytest.mark.parametrize("path", Const.DEGENERATE, ids=["empty", "dot", "dot-slash", "parent", "cancelling", "root", "workspace-itself"])
def test_degenerate_write_targets_are_outside_the_workspace(tmp_path: Path, path: str) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    sandbox = Sandbox(workspace)
    target = str(sandbox.cwd) if path == "<workspace>" else path
    with pytest.raises(AssertionError) as raised:
        sandbox(target, content="x")
    assert str(raised.value) == f"write failed: {target}: outside the workspace"
    assert list(workspace.iterdir()) == [] and list(tmp_path.iterdir()) == [workspace]


def test_a_nested_write_creates_its_parents(tmp_path: Path) -> None:
    sandbox = Sandbox(tmp_path)
    sandbox("a/b/c.txt", content="x≥")
    assert (tmp_path / "a/b/c.txt").read_text() == "x≥" and sandbox("a/b/c.txt") == "x≥"


def test_a_seeded_sandbox_holds_its_files_and_removes_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with Sandbox({"d/a.txt": "A", "b.txt": "B"}, prefix="seed-") as box:
        assert box.cwd.parent == tmp_path.resolve() and box.cwd.name.startswith("seed-")
        assert (box.cwd / "d/a.txt").read_text() == "A" and (box.cwd / "b.txt").read_text() == "B"
        assert [path.name for path in tmp_path.iterdir()] == [box.cwd.name]
    assert list(tmp_path.iterdir()) == []


def test_a_seed_that_escapes_leaves_nothing_behind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with pytest.raises(AssertionError, match="outside the workspace"):
        Sandbox({"ok.txt": "x", "../escape.txt": "y"})
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("final", "expected"), [pytest.param("child done", "child done", id="plain"), pytest.param(json.dumps({"content": "fin", "calls": []}), "fin", id="envelope")])
def test_a_child_agent_runs_in_its_own_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, final: str, expected: str) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "parent.txt").write_text("PARENT-SECRET-31337")
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    model = Scripted([turn(("write", {"path": "made.txt", "content": "m"}), ("bash", {"command": "cat seed.txt; echo; pwd; ls -A"}), ("read", {"path": str(parent / "parent.txt")})), final])
    assert Child("do it", model=model) == expected
    assert model.seen[0][:2] == [{"role": "system", "content": "child system"}, {"role": "user", "content": "do it"}]
    assert [spec["function"]["name"] for spec in model.offered[0]] == ["read", "write", "bash"]
    results = model.seen[1]
    assert results[3]["content"] == "wrote 1 characters to made.txt"
    lines = results[4]["content"].splitlines()
    assert lines[1] == "seed" and lines[3:] == ["made.txt", "seed.txt"]
    assert results[5]["content"].startswith("error:") and "PARENT-SECRET" not in json.dumps(results)
    child_cwd = Path(lines[2])
    assert child_cwd.name.startswith("child-") and child_cwd.parent == scratch.resolve() and not child_cwd.exists()
    assert [path.name for path in parent.iterdir()] == ["parent.txt"] and list(scratch.iterdir()) == []


@pytest.mark.parametrize("case", Const.QUIET_FAILURES)
def test_a_child_failure_reaches_the_parent_as_text_and_frees_its_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: tuple[list[Any], str, str]) -> None:
    replies, direct, via_parent = case
    forbid_launch(monkeypatch)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    with pytest.raises(AssertionError) as raised:
        Quiet("p", model=Scripted(list(replies)))
    assert str(raised.value) == direct and list(scratch.iterdir()) == []
    assert batch([("quiet", {"prompt": "p"})], [Quiet], Sandbox(tmp_path), Scripted(list(replies))) == [via_parent]
    assert list(scratch.iterdir()) == []


@pytest.mark.parametrize(("final", "expected"), [pytest.param("ok", "ok", id="plain"), pytest.param('{"content": " fin ", "calls": []}', "fin", id="envelope")])
def test_a_child_recovers_from_a_bad_tool_call_and_returns_its_final_reply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, final: str, expected: str) -> None:
    forbid_launch(monkeypatch)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    model = Scripted([(Reply(usage=dict(Const.USAGE)), "error: bad tool call format. none ran"), final])
    assert Quiet("p", model=model) == expected
    assert model.seen[1][-1]["content"].startswith("error: bad tool call format. none ran") and list(scratch.iterdir()) == []
