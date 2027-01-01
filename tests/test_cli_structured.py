import base64
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar

import pytest
import pytest_mock
from PIL import Image

from tests.cli_guard import register_stub
from tiny_harness.llms.antigravity import Antigravity, AntigravityNeonMedium
from tiny_harness.llms.codex import Codex, CodexSol
from tiny_harness.llms.model import HarnessWrapper, Reply
from tiny_harness.llms.pi import Pi, PiAstraLow


class _C:
    SCHEMA: ClassVar[dict[str, Any]] = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"], "additionalProperties": False}
    MSG: ClassVar[list[dict[str, Any]]] = [{"role": "user", "content": "hi"}]
    UNSET = object()

    def __new__(cls) -> None:
        return None


class _CustomPi(Pi, abstract=True):
    _provider = "anthropic"
    model_name = "custom-1"
    context_window = PiAstraLow.context_window

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        return super().__new__(cls, *args, **kwargs)


def _install_stub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, binary: str, script: str) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    path = bin_dir / binary
    path.write_text(f"#!{sys.executable}\n{script}\n", encoding="utf-8")
    path.chmod(0o700)
    register_stub(path)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")
    return path


def _jsonl(*events: dict[str, Any]) -> str:
    return "\n".join(json.dumps(event) for event in events)


def _emit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, binary: str, *events: dict[str, Any]) -> Path:
    return _install_stub(tmp_path, monkeypatch, binary, f"print({_jsonl(*events)!r})")


def _antigravity_events(response: str, *, model: Any = AntigravityNeonMedium.model_name, status: Any = "SUCCESS", steps: tuple[str, ...] = ("user_input", "agent_response", "finish")) -> list[dict[str, Any]]:
    result = {"status": status, "response": response, "model": model, "usage": {"output_tokens": 5}}
    return [*({"event": "step_update", "step_update": {"step_type": step}} for step in steps), {"event": "result", "result": result}]


def _codex_events(response: str, *, model: Any = CodexSol.model_name, extra: tuple[dict[str, Any], ...] = ()) -> list[dict[str, Any]]:
    done = {"type": "turn.completed", "model": model, "usage": {"output_tokens": 5}}
    return [{"type": "thread.started"}, *extra, {"type": "item.completed", "item": {"type": "agent_message", "text": response}}, done]


def _pi_end(response: str = '{"answer":"ok"}', *, reason: Any = "stop", model: Any = PiAstraLow.model_name, thinking: str = "", include_response_model: bool = True) -> dict[str, Any]:
    blocks: list[dict[str, Any]] = [{"type": "text", "text": response}]
    if thinking:
        blocks.insert(0, {"type": "thinking", "thinking": thinking})
    message: dict[str, Any] = {"role": "assistant", "provider": "openai", "model": model, "stopReason": reason, "content": blocks, "usage": {"output": 5}}
    if include_response_model:
        message["responseModel"] = model
    return {"type": "message_end", "message": message}


def _reply_events(cls: type[HarnessWrapper], payload: str) -> list[dict[str, Any]]:
    if issubclass(cls, Antigravity):
        return _antigravity_events(payload)
    if issubclass(cls, Codex):
        return _codex_events(payload)
    return [_pi_end(payload)]


def _launch_events(cls: type[HarnessWrapper], payload: str, expected_model: str) -> list[dict[str, Any]]:
    if issubclass(cls, Antigravity):
        return _antigravity_events(payload, model=expected_model)
    if issubclass(cls, Codex):
        return _codex_events(payload, model=expected_model, extra=({"type": "item.completed", "item": {"type": "todo_list", "items": []}}, {"type": "item.completed", "item": {"type": "reasoning", "text": "plan"}}))
    assert issubclass(cls, Pi)
    retry = _pi_end("", reason="error", model=expected_model)
    final = _pi_end(payload, model=expected_model, thinking="plan")
    return [retry, {"type": "message_start", "message": final["message"]}, final, {"type": "turn_end", "message": final["message"]}, {"type": "agent_end", "messages": [final["message"]]}]


def _assert_launch_provider(monkeypatch: pytest.MonkeyPatch, cli: HarnessWrapper, seen: dict[str, Any], ctx: tuple[type[HarnessWrapper], str, Path, Path, str]) -> None:
    cls, expected_model, record, codex_home, large_prompt = ctx
    if issubclass(cls, Antigravity):
        assert {"-p=", "--sandbox", "--disable-slash-commands"} <= set(seen["argv"])
        assert json.loads(seen["schema"]) == _C.SCHEMA
        assert json.loads(seen["argv"][seen["argv"].index("--settings") + 1])["toolPermission"] == "strict"
        assert large_prompt in json.loads(seen["stdin"])["message"]["content"]
    elif issubclass(cls, Codex):
        assert {"exec", "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check"} <= set(seen["argv"])
        assert json.loads(seen["schema"]) == _C.SCHEMA and large_prompt in seen["instructions"] and seen["home_auth"] is False
        (codex_home / "auth.json").write_text('{"OPENAI_API_KEY":"sk-test"}', encoding="utf-8")
        reply2, err2 = cli([{"role": "user", "content": "with auth"}], [], response_grammar=_C.SCHEMA)
        assert err2 is None and reply2.model == expected_model and json.loads(record.read_text(encoding="utf-8"))["home_auth"] is True
    else:
        assert {"-p", "--no-tools", "--no-extensions", "--no-mcp", "--no-session", "--no-skills", "--no-context-files", "--no-prompt-templates"} <= set(seen["argv"])
        assert large_prompt in seen["stdin"] and json.dumps(_C.SCHEMA) in seen["stdin"]
        assert seen["argv"][seen["argv"].index("--thinking") + 1] == "low"
        monkeypatch.setattr(cls, "_thinking", "high")
        cli(_C.MSG, [], response_grammar=_C.SCHEMA)
        argv = json.loads(record.read_text(encoding="utf-8"))["argv"]
        assert argv[argv.index("--thinking") + 1] == "high"


@pytest.mark.parametrize(("cls", "expected_model"), [(AntigravityNeonMedium, "gemini-4-neon-medium"), (CodexSol, "gpt-6.2-sol"), (PiAstraLow, "gpt-6.3-astra")])
def test_grammar_chat_launch_invariants_and_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[HarnessWrapper], expected_model: str) -> None:
    record, codex_home = tmp_path / "record.json", tmp_path / "codex_home"
    codex_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    events = _launch_events(cls, json.dumps({"answer": "tool ok"}), expected_model)
    stub = f"import json, os, sys\nfrom pathlib import Path\ncwd = Path.cwd()\nschema = (cwd / 'schema.json').read_text(encoding='utf-8') if (cwd / 'schema.json').exists() else None\ninstructions = (cwd / 'instructions.md').read_text(encoding='utf-8') if (cwd / 'instructions.md').exists() else None\nhome_auth = Path(os.environ['CODEX_HOME'], 'auth.json').is_symlink() if 'CODEX_HOME' in os.environ else None\nPath({str(record)!r}).write_text(json.dumps({{'argv': sys.argv, 'cwd': str(cwd), 'stdin': sys.stdin.read(), 'schema': schema, 'instructions': instructions, 'home_auth': home_auth}}), encoding='utf-8')\nfor event in {events!r}:\n    print(json.dumps(event))\n"
    _install_stub(tmp_path, monkeypatch, cls.binary, stub)
    cli = cls(timeout=10)
    assert cli.model == expected_model
    large_prompt = "prompt-" + ("x" * 60_000)
    reply, err = cli([{"role": "user", "content": large_prompt}], [], response_grammar=_C.SCHEMA)
    assert err is None and reply.error is None and reply.calls == [] and reply.model == expected_model
    assert json.loads(reply.content) == {"answer": "tool ok"} and reply.usage["completion_tokens"] == 5 and reply.usage["prompt_tokens"] > 0
    if issubclass(cls, (Codex, Pi)):
        assert reply.reasoning == "plan"
    seen = json.loads(record.read_text(encoding="utf-8"))
    assert not Path(seen["cwd"]).exists() and large_prompt not in seen["argv"]
    _assert_launch_provider(monkeypatch, cli, seen, (cls, expected_model, record, codex_home, large_prompt))


def test_pi_preserves_unicode_line_separator_in_grammar_chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _jsonl(_pi_end('{"answer":"a\u2028b"}')).replace("\\u2028", "\u2028").encode("utf-8")
    _install_stub(tmp_path, monkeypatch, "pi", f"import sys\nsys.stdout.buffer.write({raw!r} + b'\\n')")
    reply, err = PiAstraLow(timeout=5)(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert err is None and reply.error is None and json.loads(reply.content) == {"answer": "a\u2028b"} and reply.model == PiAstraLow.model_name


@pytest.mark.parametrize(("bad_payload", "expected"), [("{", "malformed"), ("not json", "malformed"), ('{"answer":"a","answer":"b"}', "malformed"), ('{"answer":NaN}', "malformed"), ('{"answer":1e500}', "malformed"), ('{"answer":1}', "schema"), ("{}", "schema"), ('{"answer":"ok","extra":1}', "schema")])
def test_grammar_diagnostics_distinguish_malformed_from_schema_and_keep_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_payload: str, expected: Reply.Error) -> None:
    for cls in (AntigravityNeonMedium, CodexSol, PiAstraLow):
        _emit(tmp_path, monkeypatch, cls.binary, *_reply_events(cls, bad_payload))
        reply, err = cls(timeout=5)(_C.MSG, [], response_grammar=_C.SCHEMA)
        assert err is not None and err.startswith("error: reply violates response grammar:") and reply.error == expected and reply.model == cls.model_name


def test_full_schema_support_without_wrapper_restrictions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cases: list[tuple[dict[str, Any], str, str]] = [({"type": "array", "items": {"type": "integer"}, "minItems": 1}, "[1, 2]", "[]"), ({"$id": "https://example.com/node.json", "type": "object", "properties": {"kids": {"type": "array", "items": {"$ref": "#"}}}, "required": ["kids"], "additionalProperties": False}, '{"kids":[{"kids":[]}]}', '{"kids":[1]}'), ({"type": "object", "additionalProperties": False}, "{}", '{"extra":1}'), ({"$defs": {"tag": {"type": "string"}}, "type": "object", "properties": {"t": {"$ref": "#/$defs/tag"}}, "required": ["t"], "additionalProperties": False}, '{"t":"ok"}', '{"t":1}')]
    for schema, good, bad in cases:
        _emit(tmp_path, monkeypatch, "codex", *_codex_events(good))
        reply, err = CodexSol(timeout=5)(_C.MSG, [], response_grammar=schema)
        assert err is None and reply.error is None and reply.content == good and reply.model == CodexSol.model_name
        _emit(tmp_path, monkeypatch, "codex", *_codex_events(bad))
        bad_reply, bad_err = CodexSol(timeout=5)(_C.MSG, [], response_grammar=schema)
        assert bad_err is not None and bad_reply.error == "schema" and bad_reply.model == CodexSol.model_name

    for ref_schema in ({"$ref": "#/$defs/missing"}, {"$ref": "https://example.com/s.json"}, {"$defs": {"loop": {"$ref": "#/$defs/loop"}}, "$ref": "#/$defs/loop"}):
        _emit(tmp_path, monkeypatch, "codex", *_codex_events('{"a":1}'))
        reply, err = CodexSol(_C.MSG, response_grammar=ref_schema, timeout=5)
        assert err is not None and reply.error == "schema"


def test_tool_use_is_rejected_for_antigravity_codex_and_pi(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = '{"answer":"ok"}'
    _emit(tmp_path, monkeypatch, "agy", *_antigravity_events(payload, steps=("user_input", "run_command", "finish")))
    reply, err = AntigravityNeonMedium(timeout=5)(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert err is not None and "used its own tools" in err and reply.model is None and reply.error is None

    for event_type in ("item.started", "item.updated", "item.completed"):
        for bad_item in ({"type": "command_execution"}, {"type": "tool_call", "id": "call_1", "tool": "exec"}):
            _emit(tmp_path, monkeypatch, "codex", *_codex_events(payload, extra=({"type": event_type, "item": bad_item},)))
            reply, err = CodexSol(timeout=5)(_C.MSG, [], response_grammar=_C.SCHEMA)
            assert err is not None and "used its own tools" in err and reply.model is None and reply.error is None

    valid = _pi_end(payload)
    for bad in ([{"type": "tool_execution_start"}, valid], [{"type": "message_update", "assistantMessageEvent": {"type": "toolcall_start"}}, valid], [_pi_end(payload, reason="toolUse")], [{"type": "message_end", "message": {"role": "assistant", "provider": "openai", "model": PiAstraLow.model_name, "stopReason": "stop", "content": [{"type": "toolCall"}]}}, valid], [{"type": "message_end", "message": {"role": "toolResult"}}, valid]):
        _emit(tmp_path, monkeypatch, "pi", *bad)
        reply, err = PiAstraLow(timeout=5)(_C.MSG, [], response_grammar=_C.SCHEMA)
        assert err is not None and "used its own tools" in err and reply.model is None and reply.error is None

    nested = b'{"a":' * 500 + b"{}" + b"}" * 500 + b"\n"
    _install_stub(tmp_path, monkeypatch, "pi", f"import sys\nsys.stdout.buffer.write({nested!r})")
    reply, err = PiAstraLow(timeout=5)(_C.MSG, [], response_grammar={"type": "object"})
    assert err is not None and reply.model is None and reply.error is None
    nested_tool = b'{"a":' * 500 + b'{"type":"toolCall"}' + b"}" * 500 + b"\n"
    _install_stub(tmp_path, monkeypatch, "pi", f"import sys\nsys.stdout.buffer.write({nested_tool!r})")
    tool_reply, tool_err = PiAstraLow(timeout=5)(_C.MSG, [], response_grammar={"type": "object"})
    assert tool_err is not None and "used its own tools" in tool_err and tool_reply.model is None


def test_protocol_and_failure_errors_have_no_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = '{"answer":"ok"}'
    pi_missing_reason = _pi_end(payload)
    del pi_missing_reason["message"]["stopReason"]
    cases: list[tuple[type[HarnessWrapper], str, int]] = [(AntigravityNeonMedium, "", 0), (AntigravityNeonMedium, "{bad\n", 0), (AntigravityNeonMedium, '{"event":"result","event":"result"}\n', 0), (AntigravityNeonMedium, _jsonl(*_antigravity_events(payload), {"event": "result", "result": {"status": "SUCCESS", "model": AntigravityNeonMedium.model_name, "response": payload}}), 0), (AntigravityNeonMedium, _jsonl({"event": "result", "result": {"model": AntigravityNeonMedium.model_name, "response": payload}}), 0), (AntigravityNeonMedium, _jsonl(*_antigravity_events(payload, status=123)), 0), (AntigravityNeonMedium, _jsonl(*_antigravity_events(payload, status="ERROR")), 0), (AntigravityNeonMedium, _jsonl(*_antigravity_events(payload)), 1), (CodexSol, "", 0), (CodexSol, _jsonl({"type": "item.completed", "item": {"type": "agent_message", "text": payload}}), 0), (CodexSol, _jsonl(*_codex_events(payload), {"type": "turn.completed", "model": CodexSol.model_name}), 0), (CodexSol, _jsonl({"type": "turn.completed", "model": CodexSol.model_name}, {"type": "item.completed", "item": {"type": "agent_message", "text": payload}}), 0), (CodexSol, _jsonl(*_codex_events(payload, extra=({"type": "turn.failed", "error": {"message": "quota"}},))), 0), (CodexSol, _jsonl(*_codex_events(payload)), 1), (PiAstraLow, "", 0), (PiAstraLow, '{"type":"message_end","type":"message_end"}\n', 0), (PiAstraLow, _jsonl({"type": "agent_end", "messages": []}), 0), (PiAstraLow, _jsonl(pi_missing_reason), 0), (PiAstraLow, _jsonl(_pi_end(payload, reason=None)), 0), (PiAstraLow, _jsonl(_pi_end(payload, reason=123)), 0), (PiAstraLow, _jsonl(_pi_end(payload), _pi_end(payload, reason="error")), 0), (PiAstraLow, _jsonl(_pi_end(payload)), 1)]
    for cls, raw, code in cases:
        _install_stub(tmp_path, monkeypatch, cls.binary, f"import sys\nsys.stdout.write({raw!r})\nsys.exit({code})")
        reply, err = cls(timeout=5)(_C.MSG, [], response_grammar=_C.SCHEMA)
        assert err is not None and reply.model is None and reply.error is None

    done = _codex_events(payload)[-1]
    _emit(tmp_path, monkeypatch, "codex", done)
    missing_reply, missing_err = CodexSol(timeout=5)(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert missing_err is not None and missing_reply.error == "malformed" and missing_reply.model == CodexSol.model_name


def test_timeout_sigint_and_process_group_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for script in ("import time\ntime.sleep(10)", "import subprocess\nsubprocess.Popen(['sh', '-c', 'sleep 60'])\nimport time\ntime.sleep(10)", "import os, sys, time\nsys.stdout.close()\nos.close(1)\ntime.sleep(10)"):
        _install_stub(tmp_path, monkeypatch, "agy", script)
        start = time.monotonic()
        reply, err = AntigravityNeonMedium(timeout=0.2)(_C.MSG, [], response_grammar=_C.SCHEMA)
        assert err is not None and "timed out" in err and reply.model is None and reply.error is None and time.monotonic() - start < 3

    _install_stub(tmp_path, monkeypatch, "agy", "import subprocess, time\nsubprocess.Popen(['sh', '-c', 'sleep 60'])\ntime.sleep(10)")
    cli = AntigravityNeonMedium(timeout=10)
    start = time.monotonic()
    timer = threading.Timer(0.3, signal.pthread_kill, [threading.main_thread().ident, signal.SIGINT])
    timer.start()
    try:
        with pytest.raises(KeyboardInterrupt):
            cli(_C.MSG, [], response_grammar=_C.SCHEMA)
    finally:
        timer.cancel()
    assert time.monotonic() - start < 3


def _track_killpg(real_killpg: Callable[[int, int], None], sink: Callable[[tuple[str, int]], None], pgid: int, sig: int) -> None:
    sink(("killpg", pgid))
    real_killpg(pgid, sig)


def _track_wait(real_wait: Callable[..., int], sink: Callable[[tuple[str, int]], None], process: subprocess.Popen[Any], timeout: float | None = None) -> int:
    code = real_wait(process, timeout=timeout)
    sink(("wait", process.pid))
    return code


def test_orphaned_child_and_kill_group_order_on_clean_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pid_file, marker = tmp_path / "child.pid", tmp_path / "root.txt"
    event = _antigravity_events('{"answer":"ok"}')[-1]
    script = f"import json, subprocess, sys\nfrom pathlib import Path\nchild = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], stdin=subprocess.DEVNULL)\nPath({str(pid_file)!r}).write_text(str(child.pid))\nPath({str(marker)!r}).write_text(str(Path.cwd().parent))\nprint(json.dumps({event!r}))"
    _install_stub(tmp_path, monkeypatch, "agy", script)
    order: list[tuple[str, int]] = []
    real_killpg, real_wait = os.killpg, subprocess.Popen.wait
    monkeypatch.setattr(os, "killpg", lambda pgid, sig: _track_killpg(real_killpg, order.append, pgid, sig))
    monkeypatch.setattr(subprocess.Popen, "wait", lambda self, timeout=None: _track_wait(real_wait, order.append, self, timeout))
    reply, err = AntigravityNeonMedium(timeout=5)(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert err is None and reply.model == AntigravityNeonMedium.model_name and not Path(marker.read_text()).exists()
    assert order[0][0] == "killpg" and all(kind != "killpg" for kind, _ in order[1:]) and order[0][1] == order[1][1]
    child_pid = int(pid_file.read_text())
    deadline = time.monotonic() + 1.0
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
            time.sleep(0.02)
        except ProcessLookupError:
            return
    assert False, f"orphaned child {child_pid} survived clean exit"


def _slow_wait(real_wait: Callable[..., int], process: subprocess.Popen[bytes], timeout: float | None = None) -> int:
    running = process.returncode is None
    code = real_wait(process, timeout=timeout)
    if running:
        time.sleep(0.6)
    return code


def test_drain_exited_leader_near_deadline_and_detached_child_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _emit(tmp_path, monkeypatch, "agy", _antigravity_events('{"answer":"ok"}')[-1])
    real_wait = subprocess.Popen.wait
    with monkeypatch.context() as cleanup:
        cleanup.setattr(subprocess.Popen, "wait", lambda process, timeout=None: _slow_wait(real_wait, process, timeout))
        reply, err = AntigravityNeonMedium(timeout=0.5)(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert err is None and json.loads(reply.content) == {"answer": "ok"} and reply.model == AntigravityNeonMedium.model_name
    pid_file = tmp_path / "detached.pid"
    valid, trailing = json.dumps(_pi_end('{"answer":"ok"}')), '{"type":"tool_execution_start","toolName":"bash"}'
    script = f"import subprocess, sys\nfrom pathlib import Path\nchild = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(2)'], start_new_session=True, stdin=subprocess.DEVNULL)\nPath({str(pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\nsys.stdout.write({valid!r} + '\\n' + {trailing!r})\nsys.stdout.flush()"
    _install_stub(tmp_path, monkeypatch, "pi", script)
    try:
        t_reply, t_err = PiAstraLow(timeout=0.2)(_C.MSG, [], response_grammar=_C.SCHEMA)
    finally:
        with suppress(FileNotFoundError, ProcessLookupError, ValueError):
            os.kill(int(pid_file.read_text(encoding="utf-8")), signal.SIGKILL)
    assert t_err is not None and "timed out" in t_err and t_reply.model is None and t_reply.error is None


def test_output_bounding_for_antigravity_and_codex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    line = json.dumps(_antigravity_events('{"answer":"ok"}')[-1]) + "\n"
    _install_stub(tmp_path, monkeypatch, "agy", f"import sys\nsys.stdout.write({line!r})")
    ok_reply, ok_err = AntigravityNeonMedium(timeout=5, max_output=len(line.encode()))(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert ok_err is None and ok_reply.model == AntigravityNeonMedium.model_name
    over_reply, over_err = AntigravityNeonMedium(timeout=5, max_output=len(line.encode()) - 1)(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert over_err is not None and over_reply.error == "length" and over_reply.model is None

    _install_stub(tmp_path, monkeypatch, "codex", "import sys\ntry:\n    while True:\n        sys.stdout.write('x' * 4096)\nexcept BrokenPipeError:\n    pass")
    start = time.monotonic()
    flood_reply, flood_err = CodexSol(timeout=5, max_output=256)(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert flood_err is not None and flood_reply.error == "length" and flood_reply.model is None and time.monotonic() - start < 3

    marker = tmp_path / "root.txt"
    _install_stub(tmp_path, monkeypatch, "agy", f"import sys\nfrom pathlib import Path\nPath({str(marker)!r}).write_text(str(Path.cwd().parent))\nwhile True:\n    sys.stderr.write('e' * 1024)\n    sys.stderr.flush()")
    start = time.monotonic()
    err_reply, err_msg = AntigravityNeonMedium(timeout=5, max_output=4096)(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert err_msg is not None and err_reply.error == "length" and err_reply.model is None and time.monotonic() - start < 3 and not Path(marker.read_text()).exists()


def test_pi_echo_budget_and_streaming_filter_regression(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocker: pytest_mock.MockerFixture) -> None:
    _emit(tmp_path, monkeypatch, "pi", _pi_end(json.dumps({"answer": "a" * 4096})))
    over, over_err = PiAstraLow(timeout=5, max_output=64)([{"role": "user", "content": "p" * 4096}], [], response_grammar=_C.SCHEMA)
    assert over_err is not None and over.error == "length" and over.model is None
    small_final = _pi_end('{"answer":"ok"}')
    echo_script = f"import json, sys\nprompt = sys.stdin.read()\nuser_msg = {{'role': 'user', 'content': [{{'type': 'text', 'text': prompt}}]}}\nfinal = {small_final!r}\nfor event in ({{'type': 'message_start', 'message': user_msg}}, {{'type': 'message_end', 'message': user_msg}}, final, {{'type': 'turn_end', 'message': final['message']}}, {{'type': 'agent_end', 'messages': [user_msg, final['message']]}}):\n    print(json.dumps(event))\n"
    _install_stub(tmp_path, monkeypatch, "pi", echo_script)
    pi = PiAstraLow(timeout=5, max_output=512)
    events = mocker.spy(HarnessWrapper, "_cli_events")
    ok_reply, ok_err = pi([{"role": "user", "content": "p" * 8192}], [], response_grammar=_C.SCHEMA)
    assert ok_err is None and ok_reply.error is None and json.loads(ok_reply.content) == {"answer": "ok"} and ok_reply.model == PiAstraLow.model_name
    events.assert_called_once_with(json.dumps(small_final) + "\n")
    _emit(tmp_path, monkeypatch, "pi", {"type": "message_update", "message": {"text": "y" * 4000}}, small_final)
    upd_reply, upd_err = PiAstraLow(timeout=5, max_output=64)([{"role": "user", "content": "p" * 4096}], [], response_grammar=_C.SCHEMA)
    assert upd_err is not None and upd_reply.error == "length" and upd_reply.model is None
    for flood_script in ("import sys\ntry:\n    while True:\n        sys.stdout.write('x' * 4096)\nexcept BrokenPipeError:\n    pass", "import json, sys\nline = json.dumps({'type': 'message_update', 'message': {'text': 'x' * 200}}) + '\\n'\ntry:\n    while True:\n        sys.stdout.write(line)\nexcept BrokenPipeError:\n    pass"):
        _install_stub(tmp_path, monkeypatch, "pi", flood_script)
        pi = PiAstraLow(timeout=5, max_output=512)
        monkeypatch.setattr(pi, "_input_limit", 1024)
        start = time.monotonic()
        flood_reply, flood_err = pi(_C.MSG, [], response_grammar=_C.SCHEMA)
        assert flood_err is not None and flood_reply.error == "length" and flood_reply.model is None and time.monotonic() - start < 3


@pytest.mark.parametrize("size", [2, 4096])
def test_pi_stream_budget_is_prompt_independent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int) -> None:
    update = {"type": "message_update", "message": {"text": "x" * 256}}
    _emit(tmp_path, monkeypatch, "pi", *[update] * 32, _pi_end())
    pi = PiAstraLow(timeout=5, max_output=512)
    monkeypatch.setattr(pi, "_input_limit", 4096)
    reply, err = pi([{"role": "user", "content": "p" * size}], [], response_grammar=_C.SCHEMA)
    assert err is not None and reply.error == "length"


def test_pi_streaming_updates_length_stop_and_input_limit_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    final = _pi_end('{"answer":"ok"}')
    updates = [{"type": "message_update", "message": {"text": "x" * 200}} for _ in range(12)]
    final_len = len(_jsonl(final).encode()) + 1
    _emit(tmp_path, monkeypatch, "pi", *updates, final)
    reply, err = PiAstraLow(timeout=5, max_output=final_len + 32)(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert err is None and reply.model == PiAstraLow.model_name

    for bad in ({"type": "message_update", "assistantMessageEvent": {"type": "toolcall_start"}}, {"type": "agent_end", "messages": [{"role": "user", "content": "p" * 2000}, {"role": "toolResult"}]}):
        _emit(tmp_path, monkeypatch, "pi", bad, final)
        bad_reply, bad_err = PiAstraLow(timeout=5, max_output=512)([{"role": "user", "content": "p" * 2000}], [], response_grammar=_C.SCHEMA)
        assert bad_err is not None and "used its own tools" in bad_err and bad_reply.model is None

    big = "x" * 3000
    big_end = _pi_end(json.dumps({"answer": big}))
    _emit(tmp_path, monkeypatch, "pi", big_end)
    pi = PiAstraLow(timeout=5, max_output=4096)
    monkeypatch.setattr(pi, "_input_limit", 1024)
    big_reply, big_err = pi(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert big_err is None and json.loads(big_reply.content) == {"answer": big}

    for event, expected_model in ((_pi_end("", reason="length"), PiAstraLow.model_name), (_pi_end("", reason="length", include_response_model=False), None)):
        _emit(tmp_path, monkeypatch, "pi", event)
        len_reply, len_err = PiAstraLow(timeout=5)(_C.MSG, [], response_grammar=_C.SCHEMA)
        assert len_err == "error: reply cut off. think less" and len_reply.error == "length" and len_reply.model == expected_model


def _seed_isolation_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, auth_rel: str) -> Path:
    host_home = tmp_path / "host_home"
    auth_file = host_home / auth_rel
    auth_file.parent.mkdir(parents=True)
    auth_file.write_text("secret", encoding="utf-8")
    (auth_file.parent / "AGENTS.md").write_text("host-only", encoding="utf-8")
    monkeypatch.setenv("HOME", str(host_home))
    for var in ("CODEX_HOME", "PI_CODING_AGENT_DIR", "ANTIGRAVITY_APP_DATA_DIR", "JETSKI_APP_DATA_DIR", "CLOUDSDK_CONFIG", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(var, raising=False)
    for k, v in (("AWS_SECRET_ACCESS_KEY", "aws-secret"), ("GITHUB_TOKEN", "gh-secret"), ("GIT_DIR", "/tmp/host.git")):
        monkeypatch.setenv(k, v)
    return auth_file


@pytest.mark.parametrize(("cls", "state_vars", "auth_rel"), [(AntigravityNeonMedium, ("ANTIGRAVITY_APP_DATA_DIR", "JETSKI_APP_DATA_DIR"), ".gemini/antigravity-cli/antigravity-oauth-token"), (CodexSol, ("CODEX_HOME",), ".codex/auth.json"), (PiAstraLow, ("PI_CODING_AGENT_DIR",), ".pi/agent/auth.json")])
def test_grammar_chat_applies_cli_isolation_and_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[HarnessWrapper], state_vars: tuple[str, ...], auth_rel: str) -> None:
    auth_file = _seed_isolation_env(tmp_path, monkeypatch, auth_rel)
    record, events = tmp_path / "iso.json", _reply_events(cls, '{"answer":"ok"}')
    stub = f"import json, os\nfrom pathlib import Path\nhome = Path(os.environ['HOME'])\nfound = {{str(p.relative_to(home)): os.readlink(p) if p.is_symlink() else 'regular' for p in home.rglob('*') if p.is_symlink() or p.is_file()}}\nPath({str(record)!r}).write_text(json.dumps({{'cwd': os.getcwd(), 'env': dict(os.environ), 'found': found}}), encoding='utf-8')\nfor event in {events!r}:\n    print(json.dumps(event))\n"
    _install_stub(tmp_path, monkeypatch, cls.binary, stub)
    reply, err = cls(timeout=5)(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert err is None and reply.model == cls.model_name
    seen = json.loads(record.read_text(encoding="utf-8"))
    cwd, env = Path(seen["cwd"]), seen["env"]
    home, tmpdir = Path(env["HOME"]), Path(env["TMPDIR"])
    assert not home.is_relative_to(cwd) and not tmpdir.is_relative_to(cwd) and all(not Path(env[var]).is_relative_to(cwd) for var in state_vars)
    assert not any(p.exists() for p in (cwd, home, tmpdir, cwd.parent)) and not ({"AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "GIT_DIR"} & set(env))
    assert env["GIT_CEILING_DIRECTORIES"] == str(cwd.parent) and env["GIT_CONFIG_NOSYSTEM"] == "1" and env["GIT_CONFIG_GLOBAL"] == os.devnull
    generated = {".pi/agent/models.json": "regular"} if cls is PiAstraLow else {}
    assert seen["found"] == {**generated, auth_rel: str(auth_file)}


def test_cli_init_guards_missing_binary_and_pi_subclass_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stub = _emit(tmp_path, monkeypatch, "agy", *_antigravity_events('{"answer":"ok"}'))
    for bad_timeout in (0, -1, True, float("nan"), float("inf")):
        with pytest.raises(AssertionError, match="invalid timeout"):
            AntigravityNeonMedium(timeout=bad_timeout)
    for bad_limit in (0, -5, True):
        with pytest.raises(AssertionError, match="invalid output limit"):
            AntigravityNeonMedium(max_output=bad_limit)
    cli = AntigravityNeonMedium(timeout=5)
    stub.unlink()
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    missing_reply, missing_err = cli(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert missing_err is not None and missing_reply.model is None and missing_reply.error is None
    script = f"import os, sys\nfrom pathlib import Path\nassert not (Path(os.environ['PI_CODING_AGENT_DIR']) / 'models.json').exists()\nassert sys.argv[sys.argv.index('--provider') + 1] == 'anthropic'\nprint({_jsonl(_pi_end(model='custom-1'))!r})\n"
    _install_stub(tmp_path, monkeypatch, "pi", script)
    reply, err = _CustomPi()(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert err is None and reply.model == "custom-1"


@pytest.mark.parametrize("usage", [_C.UNSET, None, {}, {"output_tokens": None}, {"output_tokens": "5"}, {"output_tokens": -1}, {"output_tokens": True}])
def test_invalid_cli_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, usage: object) -> None:
    events = _codex_events('{"answer":"ok"}')
    if usage is _C.UNSET:
        del events[-1]["usage"]
    else:
        events[-1]["usage"] = usage
    _emit(tmp_path, monkeypatch, "codex", *events)
    reply, err = CodexSol()(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert err and reply.usage["completion_tokens"] == 0


@pytest.mark.parametrize("usage", [_C.UNSET, None])
def test_pi_length_without_usage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, usage: object) -> None:
    event = _pi_end("partial", reason="length")
    if usage is _C.UNSET:
        del event["message"]["usage"]
    else:
        event["message"]["usage"] = usage
    _emit(tmp_path, monkeypatch, "pi", event)
    reply, err = PiAstraLow()(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert err and reply.error == "length" and reply.model == PiAstraLow.model_name
    assert reply.content == "partial" and reply.usage["completion_tokens"] == 0


@pytest.mark.parametrize("content", [False, 0, "", {}])
def test_pi_malformed_length_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: object) -> None:
    event = _pi_end(reason="length")
    event["message"]["content"] = content
    _emit(tmp_path, monkeypatch, "pi", event)
    _, error = PiAstraLow()(_C.MSG, [])
    assert error and "invalid message content" in error


def test_pi_length_preserves_partial_reply_and_usage_after_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    retry = _pi_end("", reason="error", model="stale-model")
    cut = _pi_end('{"answer":"part', reason="length", thinking="plan")
    _emit(tmp_path, monkeypatch, "pi", retry, cut)
    parsed, error = PiAstraLow()(_C.MSG, [])
    assert error == "error: reply cut off. think less"
    assert parsed == Reply("plan", '{"answer":"part', [], {"completion_tokens": 5, "prompt_tokens": parsed.usage["prompt_tokens"]}, PiAstraLow.model_name, "length")
    reply, err = PiAstraLow(timeout=5)(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert err == "error: reply cut off. think less" and reply.error == "length" and reply.model == PiAstraLow.model_name
    assert reply.reasoning == "plan" and reply.content == '{"answer":"part' and reply.usage["completion_tokens"] == 5 and reply.usage["prompt_tokens"] > 0


def _delayed_waitid(waitid: Callable[..., Any], clock: Callable[[], float], monkeypatch: pytest.MonkeyPatch, *args: Any) -> Any:
    result = waitid(*args)
    if result:
        monkeypatch.setattr(time, "monotonic", lambda: clock() + 10)
    return result


def test_cli_rejects_late_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _emit(tmp_path, monkeypatch, "agy", _antigravity_events('{"answer":"ok"}')[-1])
    waitid, clock = os.waitid, time.monotonic
    monkeypatch.setattr(os, "waitid", lambda *args: _delayed_waitid(waitid, clock, monkeypatch, *args))
    reply, error = AntigravityNeonMedium(timeout=5)(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert error and "timed out" in error and not reply.content


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (24, 24), color).save(buf, format="PNG")
    return buf.getvalue()


def test_codex_attaches_ephemeral_png_images_and_enforces_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    record, events = tmp_path / "codex_img.json", _codex_events('{"answer":"saw pngs"}')
    stub = f"import base64, json, os, stat, sys\nfrom pathlib import Path\nargv = sys.argv[1:]\npaths = [argv[i + 1] for i, a in enumerate(argv) if a == '--image']\nfiles = [{{'path': p, 'mode': stat.S_IMODE(Path(p).stat().st_mode), 'data': base64.b64encode(Path(p).read_bytes()).decode('ascii')}} for p in paths]\nPath({str(record)!r}).write_text(json.dumps({{'argv': argv, 'cwd': os.getcwd(), 'home': os.environ['HOME'], 'tmpdir': os.environ['TMPDIR'], 'instructions': (Path.cwd() / 'instructions.md').read_text(encoding='utf-8'), 'files': files}}), encoding='utf-8')\nfor event in {events!r}:\n    print(json.dumps(event))\n"
    _install_stub(tmp_path, monkeypatch, "codex", stub)
    png1, png2, cli = _png_bytes((220, 30, 30)), _png_bytes((30, 80, 225)), CodexSol(timeout=5)
    assert cli.supports_images is True
    reply, err = cli([{"role": "user", "content": "inspect", "images": (("../../etc/passwd\n--evil", png1), ("page 2", png2))}], [], response_grammar=_C.SCHEMA)
    assert err is None and json.loads(reply.content) == {"answer": "saw pngs"}
    seen = json.loads(record.read_text(encoding="utf-8"))
    argv, files = seen["argv"], seen["files"]
    assert argv[-2:] == ["--", "Reply as your instructions say."] and len(files) == 2 and [item["mode"] for item in files] == [0o600, 0o600]
    assert [base64.b64decode(item["data"]) for item in files] == [png1, png2] and [Path(item["path"]).name for item in files] == ["image-1.png", "image-2.png"]
    assert all(Path(item["path"]).is_relative_to(Path(seen["tmpdir"])) and not Path(item["path"]).is_relative_to(Path(seen["cwd"])) and not Path(item["path"]).is_relative_to(Path(seen["home"])) and not Path(item["path"]).exists() for item in files)
    assert "Attached images (in order):\n1. ../../etc/passwd\n--evil\n2. page 2" in seen["instructions"] and '"images"' not in seen["instructions"]
    record.unlink()
    _, bad_err = cli([{"role": "user", "content": "pdf", "images": (("doc", b"%PDF-1.4\n"),)}], [], response_grammar=_C.SCHEMA)
    assert bad_err is not None and "invalid PNG image attachment" in bad_err and not record.exists()
    _, count_err = cli([{"role": "user", "content": "many", "images": tuple((f"p{i}", png1) for i in range(17))}], [], response_grammar=_C.SCHEMA)
    _, bytes_err = cli([{"role": "user", "content": "big", "images": (("big", png1 + b"0" * (20 << 20)),)}], [], response_grammar=_C.SCHEMA)
    cli.max_prompt_tokens = 1500
    _, tok_err = cli([{"role": "user", "content": "tok", "images": (("p1", png1),)}], [], response_grammar=_C.SCHEMA)
    assert count_err == bytes_err == tok_err == CodexSol.context_full_error and not record.exists()


def test_codex_disables_code_mode_and_writes_ephemeral_no_tool_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    record, events = tmp_path / "codex_catalog.json", _codex_events('{"answer":"ok"}')
    stub = f"import json, os, sys\nfrom pathlib import Path\nargv = sys.argv[1:]\ncfg = [argv[i + 1] for i, a in enumerate(argv) if a == '-c']\ncat_arg = next(v for v in cfg if v.startswith('model_catalog_json='))\ncat_path = json.loads(cat_arg.split('=', 1)[1])\nPath({str(record)!r}).write_text(json.dumps({{'argv': argv, 'cwd': os.getcwd(), 'home': os.environ['HOME'], 'tmpdir': os.environ['TMPDIR'], 'catalog_path': cat_path, 'catalog': json.loads(Path(cat_path).read_text(encoding='utf-8'))}}), encoding='utf-8')\nfor event in {events!r}:\n    print(json.dumps(event))\n"
    _install_stub(tmp_path, monkeypatch, "codex", stub)
    reply, err = CodexSol(timeout=5)(_C.MSG, [], response_grammar=_C.SCHEMA)
    assert err is None and json.loads(reply.content) == {"answer": "ok"}
    seen = json.loads(record.read_text(encoding="utf-8"))
    argv, cat_path = seen["argv"], Path(seen["catalog_path"])
    disabled = {argv[i + 1] for i, a in enumerate(argv) if a == "--disable"}
    assert "--no-subagents" in argv and {"code_mode", "code_mode_host", "code_mode_only", "multi_agent_v2"} <= disabled
    assert cat_path.is_relative_to(Path(seen["tmpdir"])) and not cat_path.is_relative_to(Path(seen["cwd"])) and not cat_path.is_relative_to(Path(seen["home"])) and not cat_path.exists()
    models = seen["catalog"]["models"]
    assert len(models) == 1
    spec = models[0]
    assert spec["slug"] == CodexSol.model_name and spec["context_window"] == CodexSol.context_window
    assert spec["tool_mode"] == "direct" and spec["shell_type"] == "disabled" and spec["multi_agent_version"] == "disabled" and spec["apply_patch_tool_type"] is None and spec["experimental_supported_tools"] == [] and spec["supports_search_tool"] is False and spec["input_modalities"] == ["text", "image"]
