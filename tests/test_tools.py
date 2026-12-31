import ast
import errno
import inspect
import io
import json
import os
import re
import resource
import struct
import time
import tomllib
from abc import abstractmethod
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any, ClassVar, Self, get_origin
from unittest.mock import MagicMock, Mock

import pytest
from pikepdf import Dictionary, Name, Pdf, String
from PIL import Image
from pydantic import TypeAdapter, ValidationError
from pytest_mock import MockerFixture

from tiny_harness.agents.agent import Agent
from tiny_harness.agents.lean_author import LeanAuthor
from tiny_harness.agents.lean_prover import LeanProver
from tiny_harness.agents.velvet_author import VelvetAuthor
from tiny_harness.llms.model import Model
from tiny_harness.main import ExecutionLoop
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.bash import Bash
from tiny_harness.tools.compact import Compact
from tiny_harness.tools.edit import Edit
from tiny_harness.tools.read import Read
from tiny_harness.tools.run_lean import CompileLean, EvalLean, VerifyLeanDefs, VerifyLeanTheorem
from tiny_harness.tools.run_velvet import CompileVelvet, EvalVelvet, VerifyVelvet
from tiny_harness.tools.tool import Tool, discover_tools
from tiny_harness.tools.write import Write


class Const:
    SIGNATURE = "method identity (a : Int) returns (r : Int)"
    BODY = f"import Velvet\n{SIGNATURE}\ndo\n  return a\n"
    PROOF = "prove_correct identity by\n  skip\n"
    GUARDS = "#guard identity 4 == some 4"

    def __new__(cls) -> None:
        pass


def dispatch(calls: list[tuple[str, dict[str, object]]], sandbox: Sandbox, tools: Collection[type[Tool]], model: Any = None) -> list[str | tuple[str, tuple[tuple[str, bytes], ...]]]:
    (step,) = ExecutionLoop(model, calls, sandbox, tools=tools)
    return step.batch_outputs


def _dispatch_read(calls: list[tuple[str, dict[str, object]]], sandbox: Sandbox, tools: Collection[type[Tool]], options: dict[str, Any]) -> list[str | tuple[str, tuple[tuple[str, bytes], ...]]]:
    (step,) = ExecutionLoop(None, calls, sandbox, tools=tools, **options)
    return step.batch_outputs


def test_batch_runs_once_without_model_inference(tmp_path: Path) -> None:
    model = Mock()
    calls = [("write", {"path": "x", "content": "x"}), ("read", {"path": "x"})]
    (step,) = ExecutionLoop(model, calls, Sandbox(tmp_path), tools=[Write, Read])
    model.assert_not_called()
    assert step.reply.calls == calls
    assert step.outputs == step.batch_outputs == ["wrote 1 characters to x", "x"]


def test_batch_respects_step_budget(tmp_path: Path) -> None:
    calls = [("write", {"path": "x", "content": "x"})]
    (step,) = ExecutionLoop(None, calls, Sandbox(tmp_path), tools=[Write], max_steps=0)
    assert step.error == "stopped after 0 steps" and not (tmp_path / "x").exists()


def call(tool_call: tuple[str, dict[str, object]], cwd: Path) -> str:
    return dispatch([tool_call], Sandbox(cwd), discover_tools())[0]


@pytest.fixture
def core_tools() -> tuple[type[Tool], ...]:
    return (Bash, Compact, CompileLean, CompileVelvet, Edit, EvalLean, EvalVelvet, LeanAuthor, LeanProver, Read, VelvetAuthor, VerifyLeanDefs, VerifyLeanTheorem, VerifyVelvet, Write)


def test_agent_and_tool_namespaces() -> None:
    root = Path(__file__).parents[1]
    for folder in ("agents", "tools"):
        for path in root.glob(f"*/{folder}/*.py"):
            body = ast.parse(path.read_text()).body
            classes = {node.name for node in body if isinstance(node, ast.ClassDef)}
            for node in body:
                if path.parent == root / "tiny_harness" / "agents" or path.name in {"run_lean.py", "run_velvet.py"}:
                    is_class_alias = path.parent == root / "tiny_harness" / "agents" and isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Name) and node.value.id in classes
                    assert is_class_alias or not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Assign, ast.AnnAssign)), (path, node.lineno)
                if not isinstance(node, ast.ClassDef):
                    continue
                methods = [item.name for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))]
                if "__new__" in methods:
                    assert not {"__init__", "__call__", "run", "execute"} & set(methods), (path, node.name)


@pytest.mark.parametrize("tool, args, hidden", [(VerifyLeanDefs, {"source": ""}, "syntax"), (CompileVelvet, {"source": ""}, "artifact"), (CompileVelvet, {"source": ""}, "workspace"), (VerifyVelvet, {"source": "", "method": "solve"}, "artifact"), (VerifyVelvet, {"source": "", "method": "solve"}, "workspace"), (EvalVelvet, {"source": "", "method": "solve", "args": ()}, "tests")])
def test_language_tools_reject_python_only_arguments(tool: type[Tool], args: dict[str, object], hidden: str) -> None:
    tool.validator.validate_python(args)
    with pytest.raises(ValueError, match="extra_forbidden"):
        tool.validator.validate_python({**args, hidden: None})


@pytest.mark.parametrize("module, expected", [("run_lean", {CompileLean, EvalLean, VerifyLeanDefs, VerifyLeanTheorem}), ("run_velvet", {CompileVelvet, VerifyVelvet, EvalVelvet})])
def test_language_modules_only_define_their_tools(module: str, expected: set[type[Tool]]) -> None:
    path = Path(__file__).parents[1] / "tiny_harness" / "tools" / f"{module}.py"
    classes = [node.name for node in ast.walk(ast.parse(path.read_text())) if isinstance(node, ast.ClassDef)]
    assert sorted(classes) == sorted(tool.__name__ for tool in expected)


@pytest.mark.parametrize("entry", discover_tools())
def test_python_entry_point(entry: type[Tool]) -> None:
    assert "__new__" in vars(entry)
    assert not hasattr(entry, "description")
    schema = entry.spec["function"]
    assert isinstance(schema, dict) and schema["description"]
    for owner in entry.__mro__:
        public = {name for name, value in vars(owner).items() if not name.startswith("_") and not isinstance(value, type) and get_origin(value) is None and (callable(value) or isinstance(value, classmethod))}
        assert not public, (owner, public)
    constructor = inspect.signature(entry.__new__)
    assert inspect.signature(entry) == constructor.replace(parameters=list(constructor.parameters.values())[1:])
    if issubclass(entry, Agent):
        assert all(not issubclass(tool, Agent) for tool in entry.tools)
        assert set(entry.tools) <= {Bash, Compact, CompileLean, CompileVelvet, Edit, EvalLean, EvalVelvet, Read, VerifyLeanDefs, VerifyLeanTheorem, VerifyVelvet, Write}


@pytest.mark.parametrize("argument", ["cls", "model", "sandbox", "cached_example"])
def test_agent_context_is_private(tmp_path: Path, argument: str) -> None:
    calls = [("write", {"path": "x", "content": "x"}), ("velvet_author", {"prompt": "p", argument: "x"})]
    skipped, error = dispatch(calls, Sandbox(tmp_path), discover_tools(), object())
    assert "skipped" in skipped and argument in error
    assert not (tmp_path / "x").exists()


def test_tool_requires_constructor_at_class_definition() -> None:
    assert type(Tool) is type
    assert not {name for name in vars(Tool) if not name.startswith("_")}
    with pytest.raises(AssertionError, match="Tool.*__new__"):
        Tool()
    with pytest.raises(AssertionError, match="MissingTool.*__new__"):
        type("MissingTool", (Tool,), {"_description": "missing constructor"})
    with pytest.raises(AssertionError, match="InheritedTool.*__new__"):
        type("InheritedTool", (Read,), {})
    with pytest.raises(AssertionError, match="BoundTool.*__new__"):
        type("BoundTool", (Tool,), {"_description": "bound constructor", "__new__": classmethod(lambda cls, path: path)})
    with pytest.raises(AssertionError, match="AbstractTool.*__new__"):
        type("AbstractTool", (Tool,), {"__new__": abstractmethod(lambda cls: "")})
    dynamic = type("DynamicTool", (Tool,), {"_description": "dynamic", "__new__": lambda cls, text: text})
    assert dynamic.__module__ == __name__ and dynamic.name == "dynamic_tool" and dynamic("ok") == "ok" and dynamic not in discover_tools()


def test_tools_have_their_spec_and_order(core_tools: tuple[type[Tool], ...]) -> None:
    discovered = discover_tools()
    assert Read.spec == {"type": "function", "function": {"name": "read", "description": "Read a UTF-8 text file up to 10 MiB or a PDF file up to 32,000,000 bytes. For text files, returns up to limit lines starting at line offset (1-indexed). For PDFs, returns delimited per-page extracted text; pass pages (e.g. '1', '2-5', '1,3,5-7') to select 1-indexed pages, and render=true on multimodal models to also attach bounded rendered page images (at most 4 pages per read).", "parameters": {"additionalProperties": False, "properties": {"path": {"title": "Path", "type": "string"}, "offset": {"default": 1, "title": "Offset", "type": "integer"}, "limit": {"default": 2000, "minimum": 1, "title": "Limit", "type": "integer"}, "pages": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None, "title": "Pages"}, "render": {"default": False, "title": "Render", "type": "boolean"}}, "required": ["path"], "type": "object"}}}
    assert discovered == core_tools
    assert list(CompileVelvet.spec["function"]["parameters"]["properties"]) == ["source", "timeout"]
    assert list(LeanAuthor.spec["function"]["parameters"]["properties"]) == ["text"]
    assert list(LeanProver.spec["function"]["parameters"]["properties"]) == ["statement"]


class ContextTool(Tool):
    _description = "receive harness context"
    expected_sandbox: ClassVar[Sandbox | None] = None

    def __new__(cls, value: str, **context: object) -> str:
        assert context["sandbox"] is cls.expected_sandbox
        return value


def test_tool_accepting_keyword_context_receives_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox = Sandbox(tmp_path)
    monkeypatch.setattr(ContextTool, "expected_sandbox", sandbox)
    assert dispatch([("context_tool", {"value": "ok"})], sandbox, [ContextTool]) == ["ok"]


class _IndirectBase(Tool, abstract=True):
    def __new__(cls) -> None:
        assert False, "abstract base"


class _IndirectEcho(_IndirectBase):
    _description = "echo"

    def __new__(cls, text: str) -> str:
        return text


def test_discover_includes_indirect_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_IndirectEcho, "__module__", Read.__module__)
    assert _IndirectEcho in discover_tools()


class _ExternalTool(Tool):
    _description = "external tool"

    def __new__(cls, value: str, *, sandbox: Sandbox) -> str | tuple[str, tuple[tuple[str, bytes], ...]]:
        return f"tool:{value}", ()


class ExternalAgent(Agent, name="echo_v2"):
    _description = "external agent"

    def __new__(_cls, value: str, *, model: object) -> tuple[str, tuple[()]]:
        return f"agent:{value}", ()


def test_discover_isolates_external_tools(tmp_path: Path, core_tools: tuple[type[Tool], ...]) -> None:
    root = Path(__file__).resolve().parents[1]
    assert ExternalAgent.name == ExternalAgent.spec["function"]["name"] == "echo_v2"
    discovered = discover_tools()
    assert discovered == core_tools
    sandbox = Sandbox(tmp_path)
    for cls, model in ((_ExternalTool, None), (ExternalAgent, object())):
        assert dispatch([(cls.name, {"value": "x"})], sandbox, discovered, model) == [f"error: tool '{cls.name}' was not offered"]
    assert dispatch([(_ExternalTool.name, {"value": "x"}), (ExternalAgent.name, {"value": "y"})], sandbox, (*discovered, _ExternalTool, ExternalAgent), object()) == ["tool:x", '["agent:y", []]']
    packages = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["setuptools"]["packages"]
    included = packages["find"]["include"] if isinstance(packages, dict) else packages
    assert included and all(pkg == "tiny_harness" or pkg.startswith("tiny_harness.") for pkg in included)


def test_write_read_edit(tmp_path: Path) -> None:
    path = tmp_path / "pkg/a.py"
    assert call(("write", {"path": "pkg/a.py", "content": "x = 1\ny = 2\n"}), tmp_path) == "wrote 12 characters to pkg/a.py"
    assert call(("edit", {"path": str(path), "old_text": "y = 2", "new_text": "y = 3"}), tmp_path) == f"edited {path}"
    assert path.read_text() == "x = 1\ny = 3\n"
    assert call(("read", {"path": "pkg/a.py"}), tmp_path) == "x = 1\ny = 3"
    assert call(("read", {"path": "pkg/a.py", "offset": "2", "limit": "1"}), tmp_path) == "y = 3"
    assert call(("read", {"path": "pkg/a.py", "limit": "1"}), tmp_path) == "x = 1\n[1 more lines, use offset=2]"
    assert call(("read", {"path": "pkg/a.py", "offset": "0", "limit": "1"}), tmp_path) == "x = 1\n[1 more lines, use offset=2]"


def test_large_write_edit_and_read_page(tmp_path: Path) -> None:
    content = "first\n" + "y" * (10 << 20) + "\nlast"
    assert call(("write", {"path": "big", "content": content}), tmp_path) == f"wrote {len(content)} characters to big"
    error = "error: big is larger than 10485760 bytes"
    assert call(("edit", {"path": "big", "old_text": "last", "new_text": "edited"}), tmp_path) == error
    assert call(("read", {"path": "big", "offset": "3", "limit": "1"}), tmp_path) == error
    assert call(("read", {"path": "big"}), tmp_path) == error
    assert (tmp_path / "big").read_text() == content


def test_read_bounds_device_input_and_edit_preserves_invalid_utf8(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="larger than 10485760 bytes"):
        Read("/dev/zero", sandbox=Sandbox(tmp_path))
    (tmp_path / "blob").write_bytes(b"x = 1\n\xff\n")
    assert call(("edit", {"path": "blob", "old_text": "x = 1", "new_text": "x = 2"}), tmp_path) == "error: blob is not UTF-8"
    assert (tmp_path / "blob").read_bytes() == b"x = 1\n\xff\n"


def test_odd_paths_and_newlines(tmp_path: Path) -> None:
    for path in ["-", "dir\n/file", "a.txt/"]:
        assert call(("write", {"path": path, "content": "a\n"}), tmp_path) == f"wrote 2 characters to {path}"
        assert call(("read", {"path": path}), tmp_path) == "a"
    (tmp_path / "crlf.txt").write_bytes(b"a\r\nb\r\nc\r")
    assert call(("edit", {"path": "crlf.txt", "old_text": "a\nb", "new_text": "x"}), tmp_path) == "edited crlf.txt"
    assert (tmp_path / "crlf.txt").read_bytes() == b"x\nc\n"
    (tmp_path / "empty.txt").write_text("")
    assert call(("read", {"path": "empty.txt"}), tmp_path) == ""
    assert call(("read", {"path": "empty.txt", "offset": 0}), tmp_path) == ""
    assert call(("read", {"path": "empty.txt", "offset": 2}), tmp_path) == "error: offset 2 is past the last line 0"
    breaks = "a\x0bb\x0cc\x85d\u2028e\u2029f"
    (tmp_path / "breaks.txt").write_text(f"{breaks}\n")
    assert call(("read", {"path": "breaks.txt"}), tmp_path) == breaks
    assert call(("edit", {"path": "breaks.txt", "old_text": breaks, "new_text": "ok"}), tmp_path) == "edited breaks.txt"
    assert (tmp_path / "breaks.txt").read_text() == "ok\n"


def test_errors_go_back_as_text(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\nx = 1\n")
    assert "matches 2 times" in call(("edit", {"path": "a.py", "old_text": "x = 1", "new_text": "x = 2"}), tmp_path)
    assert "matches 0 times" in call(("edit", {"path": "a.py", "old_text": "z", "new_text": "y"}), tmp_path)
    assert "missing.py" in call(("read", {"path": "missing.py"}), tmp_path)
    assert call(("fly", {}), tmp_path) == "error: tool 'fly' was not offered"
    assert "line: Unexpected keyword argument" in call(("read", {"path": "a.py", "line": "2"}), tmp_path)
    assert "unable to parse string as an integer" in call(("read", {"path": "a.py", "offset": "two"}), tmp_path)
    for limit in ["0", "-1"]:
        assert "greater than or equal to 1" in call(("read", {"path": "a.py", "limit": limit}), tmp_path)
    assert call(("bash", {"command": "sleep 5", "timeout": "1"}), tmp_path) == "error: timed out after 1 seconds"
    assert "less than or equal to 600" in call(("bash", {"command": "ls", "timeout": "601"}), tmp_path)
    assert "old_text is empty" in call(("edit", {"path": "a.py", "old_text": "", "new_text": "y"}), tmp_path)
    assert call(("read", {"path": "a.py", "offset": 10}), tmp_path) == "error: offset 10 is past the last line 2"
    for command in ["echo \0", "echo " + "x" * (1 << 17)]:
        assert call(("bash", {"command": command}), tmp_path) == "error: an argument has a NUL byte or is over 128 KiB"


def test_the_model_cannot_choose_the_sandbox(tmp_path: Path) -> None:
    assert "sandbox" not in Bash.spec["function"]["parameters"]["properties"]
    assert call(("bash", {"command": "pwd", "sandbox": "/"}), tmp_path) == "error: sandbox: Unexpected keyword argument"


def test_bash_keeps_partial_output_and_does_not_wait_for_background_jobs(tmp_path: Path) -> None:
    for command, status in [("echo partial; sleep 100 | cat", "error: timed out after 1 seconds"), ("echo partial; sleep 100 &", "exit code 0"), ("echo partial; setsid sleep 8 &", "exit code 0")]:
        start = time.time()
        assert call(("bash", {"command": command, "timeout": "1"}), tmp_path) == f"{status}\npartial\n"
        assert time.time() - start < 5


def test_bash_keeps_only_both_ends_of_a_flood(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ExecutionLoop, "_max_chars", 1000)
    start, peak = time.time(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result = call(("bash", {"command": "yes | head -c 50000000; sleep 100", "timeout": "2"}), tmp_path)
    assert result.startswith("error: timed out after 2 seconds\ny\n") and result.count("bytes cut") == 1 and result.endswith("y\n")
    assert len(result) <= 1000
    assert time.time() - start < 5
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - peak < 500_000


def test_bash_endless_output_is_bounded_on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ExecutionLoop, "_max_chars", 1000)
    result = call(("bash", {"command": "yes", "timeout": "10"}), tmp_path)
    assert result.startswith("exit code 153\ny\ny\n") and result.count("bytes cut") == 1 and result.endswith("y\n") and len(result) <= 1000


def test_bash_replaces_invalid_utf8_and_keeps_the_status(tmp_path: Path) -> None:
    assert call(("bash", {"command": "printf 'ok\\377\\n'; exit 3"}), tmp_path) == "exit code 3\nok\ufffd\n"
    assert call(("bash", {"command": "printf 'ok\\377\\n'; sleep 100", "timeout": "1"}), tmp_path) == "error: timed out after 1 seconds\nok\ufffd\n"


def test_long_results_keep_head_and_tail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "big.txt").write_text("a" * 30000 + "b" * 1000)
    result = call(("read", {"path": "big.txt"}), tmp_path)
    assert result == "a" * 15000 + "\n[1000 characters cut, read files in parts with offset and limit, filter long command output]\n" + "a" * 14000 + "b" * 1000
    monkeypatch.setattr(ExecutionLoop, "_max_chars", 1000)
    assert len(call(("bash", {"command": "yes x | head -c 10000"}), tmp_path)) < 1200

    (tmp_path / "edge.txt").write_text("a" * 1050)
    assert call(("read", {"path": "edge.txt"}), tmp_path) == "a" * 1050
    (tmp_path / "edge.txt").write_text("a" * 1200)
    assert len(call(("read", {"path": "edge.txt"}), tmp_path)) < 1200


def test_long_validation_errors_are_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ExecutionLoop, "_max_chars", 200)
    error = call(("x" * 1000, {}), tmp_path)
    assert error.startswith("error: tool '") and error.endswith("' was not offered")
    assert "[823 characters cut," in error and len(error) < 310
    monkeypatch.setattr(ExecutionLoop, "_max_chars", 0)
    assert "x" * 10 not in call(("x" * 1000, {}), tmp_path)


def test_bash_reports_exit_code_and_runs_in_cwd(tmp_path: Path) -> None:
    for command in ["--version", "-e"]:
        result = call(("bash", {"command": command}), tmp_path)
        assert result.startswith("exit code 127\n") and "command not found" in result
    assert call(("bash", {"command": "pwd; exit 3"}), tmp_path) == f"exit code 3\n{tmp_path}\n"
    assert call(("bash", {"command": "read line; echo got:$line"}), tmp_path) == "exit code 0\ngot:\n"


def test_bash_hides_the_gpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert call(("bash", {"command": "echo gpus:${CUDA_VISIBLE_DEVICES-unset}"}), tmp_path) == "exit code 0\ngpus:\n"


def test_compact_notes_are_capped_below_the_result_cut_and_not_empty(tmp_path: Path) -> None:
    assert "at most 20000 characters" in call(("compact", {"summary": "x" * 20001}), tmp_path)
    for blank in ["", " \t\n "]:
        assert call(("compact", {"summary": blank}), tmp_path) == "error: summary: String should have at least 1 character"
    assert call(("compact", {"summary": "  x\n"}), tmp_path).endswith("\n\nx")
    assert call(("compact", {"summary": "x" * 20000}), tmp_path).endswith("\n\n" + "x" * 20000)
    assert len(call(("compact", {"summary": "x" * 20000}), tmp_path)) < 30000


@pytest.mark.parametrize("invalid, reason", [pytest.param(("bash", {"command": "true", "_max_chars": 1}), "_max_chars:", id="private-limit"), pytest.param(("read", {"path": "a", "_split_output": None}), "_split_output:", id="private-split"), pytest.param(("unknown", {}), "tool 'unknown' was not offered", id="unknown-tool"), pytest.param(("edit", {"path": "a", "old_text": "a", "new_text": "b"}), "tool 'edit' was not offered", id="unoffered-tool"), pytest.param(("read", {}), "path: Missing required argument", id="missing-path"), pytest.param(("read", {"path": "a", "limit": 0}), "limit: Input should be greater than or equal to 1", id="invalid-limit")])
def test_invalid_call_denies_the_batch(invalid: tuple[str, dict[str, object]], reason: str, tmp_path: Path) -> None:
    skipped, rejected = dispatch([("write", {"path": "a", "content": "hi"}), invalid], Sandbox(tmp_path), [Write, Read, Bash])
    assert skipped == "error: skipped because call 2 was denied"
    assert rejected.startswith(f"error: {reason}")
    assert not (tmp_path / "a").exists()


def test_typed_arguments_validate(tmp_path: Path) -> None:
    (tmp_path / "a").write_text("1\n2\n")
    assert call(("read", {"path": "a", "offset": 2, "limit": 1}), tmp_path) == "2"
    assert call(("bash", {"command": "echo ok", "timeout": 7}), tmp_path) == "exit code 0\nok\n"


def test_bash_result_is_cut_once_within_the_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ExecutionLoop, "_max_chars", 1000)
    result = call(("bash", {"command": "yes x | head -c 10000"}), tmp_path)
    assert len(result) <= 1000 and result.startswith("exit code 0\nx\n") and result.endswith("x\n")
    assert result.count("cut") == 1 and "characters cut" not in result


def test_compile_lean_public_surface() -> None:
    module = inspect.getmodule(CompileLean)
    assert module is not None
    assert {name for name, obj in vars(module).items() if not name.startswith("_") and getattr(obj, "__module__", None) == module.__name__} == {"CompileLean", "EvalLean", "VerifyLeanDefs", "VerifyLeanTheorem"}
    assert {name for name in vars(CompileLean) if not name.startswith("_")} == {"name", "spec", "validator", "Status", "Result", "Tokens", "Diagnostics"}
    assert not any(isinstance(value, classmethod) for value in vars(CompileLean).values())
    params = CompileLean.spec["function"]["parameters"]
    assert list(params["properties"]) == ["source", "timeout"]


def test_compile_lean_source_timeout(mocker: MockerFixture) -> None:
    execute = mocker.patch.object(Sandbox, "_execute", return_value=(0, b"ok"))
    assert CompileLean("#check Nat") == ("ok", "ok")
    assert execute.call_args.args[1] == 180
    assert CompileLean("#check Nat", 120) == ("ok", "ok")
    assert execute.call_args.args[1] == 120


def test_compile_lean_source() -> None:
    assert CompileLean("#eval 6 * 7") == ("ok", "42\n")
    literal = "\"declaration uses 'sorry'\""
    assert CompileLean(f"#eval {literal}") == ("ok", literal + "\n")
    status, output = CompileLean("theorem t : True := by sorry")
    assert status != "ok" and "sorry" in output
    status, output = CompileLean("#check unknownName")
    assert status != "ok" and "error" in output


def test_lean_reports_compiler_output_and_errors(tmp_path: Path) -> None:
    assert json.loads(call(("compile_lean", {"source": "theorem ok : True := by trivial"}), tmp_path)) == ["ok", ""]
    assert json.loads(call(("compile_lean", {"source": "#eval 6 * 7"}), tmp_path)) == ["ok", "42\n"]
    status, sorry = json.loads(call(("compile_lean", {"source": "theorem todo : True := by sorry"}), tmp_path))
    assert status == "fail" and "sorry" in sorry
    status, bad = json.loads(call(("compile_lean", {"source": "theorem bad : 1 = 2 := rfl"}), tmp_path))
    assert status == "fail" and "stdin" in bad


def test_compile_lean_definitions(tmp_path: Path) -> None:
    assert VerifyLeanDefs("def answer := 42") == ("ok", "")
    error, starts, spans = VerifyLeanDefs("def answer := 42", syntax=True)
    assert error == "" and starts == (0,) and "1:1-1:17" in spans
    status, error = VerifyLeanDefs("#eval 42")
    assert status != "ok" and "disallowed command" in error
    args: dict[str, object] = {"source": "#eval 42"}
    assert json.loads(call(("verify_lean_defs", args), tmp_path)) == ["fail", error]


def test_lean_rejects_file_and_evaluation_arguments(tmp_path: Path) -> None:
    for extra in ({"path": "proof.lean"}, {"name": "answer"}, {"args": [1]}, {"diagnostics": True}, {"goal": "axiom t : True"}, {"syntax": True}, {"definitions": True}, {"definitions": "syntax"}, {"definitions": "invalid"}, {"citations": [[0], []]}):
        result = call(("compile_lean", {"source": "def answer := 42", **extra}), tmp_path)
        assert result.startswith("error:")


def test_eval_lean_source_and_dispatch(tmp_path: Path) -> None:
    source = '#eval IO.print "noise"\n#eval 99\n#check Nat\ndef double (n : Nat) := 2 * n'
    assert EvalLean(source=source, expression="double 21", timeout=60) == ("ok", "42")
    assert EvalLean("", '"hello \\"world\\""') == ("ok", '"hello \\"world\\""')
    assert EvalLean(source, "let x := 20\nlet y := 1 -- sum\ndouble (x + y)") == ("ok", "42")
    assert EvalLean("", "let unused := 1\n6 * 7") == ("ok", "42")
    assert call(("eval_lean", {"source": source}), tmp_path).startswith("error:")
    assert json.loads(call(("eval_lean", {"source": source, "expression": 's!"v={double 21}"'}), tmp_path)) == ["ok", '"v=42"']
    assert call(("eval_lean", {"source": source, "expression": "double 21", "extra": 1}), tmp_path).startswith("error:")


def _fake_eval_compile(wrapped: str, timeout: float, on_seen: Callable[[tuple[str, float]], None], next_resp: Callable[[], Callable[[str, str], tuple[str, str]]]) -> tuple[str, str]:
    on_seen((wrapped, timeout))
    start = re.search(r"eval_lean_start_[0-9a-f]+", wrapped)
    end = re.search(r"eval_lean_end_[0-9a-f]+", wrapped)
    assert start is not None and end is not None
    return next_resp()(start.group(0), end.group(0))


def test_eval_lean_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with monkeypatch.context() as m:
        m.setattr(Sandbox, "_execute", Mock(side_effect=AssertionError("unexpected execution")))
        for bad in ("", " \t\n ", "1\0"):
            assert EvalLean("def x := 1", bad)[0] == "fail"
    for bad_expr in ("-- only comment", "1, 2", "1; 2", 'IO.println "hi"', "(sorry : Nat)"):
        assert EvalLean("", bad_expr)[0] == "fail"
    status, err = EvalLean("", "missingName")
    assert status == "fail" and "error" in err
    assert EvalLean("theorem t : True := by sorry", "42")[0] == "fail"
    assert json.loads(call(("eval_lean", {"source": "", "expression": "missingName"}), tmp_path))[0] == "fail"
    seen: list[tuple[str, float]] = []
    responses = [lambda _s, _e: ("ok", "42\n"), lambda s, _e: ("ok", f"\n{s}\n42\n"), lambda s, e: ("ok", f"\n{s}\n1\n{e}\n\n{s}\n2\n{e}\n"), lambda _s, _e: ("fail", "lean output truncated")]
    monkeypatch.setattr(CompileLean, "__new__", lambda _cls, wrapped, timeout=180: _fake_eval_compile(wrapped, timeout, seen.append, lambda: responses.pop(0)))
    assert EvalLean("def x := 1", "x", 77)[0] == "fail"
    assert seen[0][1] == 77
    assert EvalLean("", "42")[0] == "fail"
    assert EvalLean("", "42")[0] == "fail"
    assert EvalLean("", "42") == ("fail", "lean output truncated")


def test_lean_verifies_velvet_programs(tmp_path: Path) -> None:
    method = "import Velvet\n\nmethod maxOf (a b : Int) returns (r : Int)\n  ensures r ≥ a ∧ r ≥ b\ndo\n  return {body}\n\nprove_correct maxOf by\n  velvet_vcgen [maxOf] with finish\n"
    assert json.loads(call(("compile_lean", {"source": method.format(body="if a ≥ b then a else b")}), tmp_path)) == ["ok", ""]
    status, error = json.loads(call(("compile_lean", {"source": method.format(body="if a ≥ b then b else a")}), tmp_path))
    assert status == "fail" and "`finish` failed" in error


def eval_velvet_suite(source: str, *, tests: str) -> str:
    status, detail = EvalVelvet(source, tests=tests)
    assert status != "infra", detail
    return "pass" if status == "ok" else status


@pytest.mark.parametrize("tool,fields", [(CompileLean, {"source"}), (EvalLean, {"source", "expression"}), (VerifyLeanDefs, {"source"}), (VerifyLeanTheorem, {"source", "goal", "name"}), (CompileVelvet, {"source"}), (VerifyVelvet, {"source", "method"}), (EvalVelvet, {"source", "method", "args"})])
def test_language_tool_schema(tool: type[Tool], fields: set[str]) -> None:
    function = tool.spec["function"]
    assert isinstance(function, dict)
    if tool is EvalVelvet:
        assert "\n" not in function["description"]
    params = function["parameters"]
    assert set(params["properties"]) == fields | {"timeout"}
    assert set(params["required"]) == fields - {"name"}
    extra = {CompileLean: ("Status", "Result", "Tokens", "Diagnostics"), CompileVelvet: ("Workspace",), VerifyVelvet: ("VERIFIER",), EvalVelvet: ("SuiteResult", "TEMPLATE", "Source")}.get(tool, ())
    assert {key for key in vars(tool) if not key.startswith("_")} == {"name", "spec", "validator", *extra}


@pytest.mark.parametrize("name,extra", [("compile_lean", {}), ("eval_lean", {"expression": "42"}), ("verify_lean_defs", {}), ("verify_lean_theorem", {"goal": "axiom x : True"}), ("compile_velvet", {}), ("verify_velvet", {"method": "identity"}), ("eval_velvet", {"method": "identity", "args": [1]})])
def test_language_tool_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, extra: dict[str, object]) -> None:
    args = {"source": Const.BODY, **extra}
    monkeypatch.setattr(Sandbox, "_execute", Mock(return_value=(None, b"")))
    assert json.loads(call((name, args), tmp_path))[0] == "timeout"
    monkeypatch.setattr(Sandbox, "_execute", Mock(side_effect=AssertionError("private sandbox details")))
    status, message = json.loads(call((name, args), tmp_path))
    assert status == "infra" and "private sandbox details" not in message
    for timeout in (0, -1, True):
        assert call((name, {**args, "timeout": timeout}), tmp_path).startswith("error:")


def test_eval_velvet_ignores_broken_proof() -> None:
    assert EvalVelvet(Const.BODY + "prove_correct identity by\n  no_such_tactic\n", "identity", (3,)) == ("ok", "some 3")
    assert EvalVelvet(Const.BODY + "prove_correct identity by\n  no_such_tactic\n", tests=Const.GUARDS) == ("ok", "")
    assert EvalVelvet(Const.BODY, tests="#guard identity 4 == some 5")[0] == "fail"


def test_eval_velvet_rejects_mixed_missing_and_agent_tests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for bad in ({"source": Const.BODY, "tests": Const.GUARDS}, {"source": Const.BODY, "method": "identity", "args": [1], "tests": Const.GUARDS}, {"source": Const.BODY}):
        assert call(("eval_velvet", bad), tmp_path).startswith("error:")
    monkeypatch.setattr(Sandbox, "_execute", Mock(side_effect=AssertionError("unexpected execution")))
    for call_args, call_kwargs in [((), {}), (("identity",), {}), ((), {"args": ()}), (("identity", ()), {"tests": Const.GUARDS}), (("identity",), {"tests": Const.GUARDS}), ((), {"args": (), "tests": Const.GUARDS})]:
        with pytest.raises(AssertionError):
            EvalVelvet(Const.BODY, *call_args, **call_kwargs)
    for timeout in (0, -1, True, float("nan"), float("inf")):
        with pytest.raises(AssertionError, match="timeout"):
            EvalVelvet(Const.BODY, tests=Const.GUARDS, timeout=timeout)
        with pytest.raises(AssertionError, match="timeout"):
            EvalVelvet(Const.BODY, "identity", (), timeout=timeout)
    for blank in ("", " \n\t"):
        with pytest.raises(AssertionError, match="blank"):
            EvalVelvet(Const.BODY, tests=blank)


def _eval_velvet_suite_exec(work: Sandbox, argv: list[str], test_result: tuple[int | None, bytes] | Exception) -> tuple[int | None, bytes]:
    if argv[-1] == "Program.lean":
        (work.cwd / "Program.olean").write_bytes(b"artifact")
        return 0, b""
    if isinstance(test_result, Exception):
        return Mock(side_effect=test_result)()
    code, out = test_result
    return code, out.replace(b"{cwd}", str(work.cwd).encode())


def _run_velvet_suite(monkeypatch: pytest.MonkeyPatch, test_result: tuple[int | None, bytes] | Exception) -> tuple[str, str]:
    monkeypatch.setattr(Sandbox, "_execute", lambda work, argv, *_args, **_kwargs: _eval_velvet_suite_exec(work, argv, test_result))
    return EvalVelvet(Const.BODY, tests=Const.GUARDS)


def test_eval_velvet_suite_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    for compile_result, expected in [((1, b"compile err"), "compile_fail"), ((None, b""), "compile_timeout"), ((137, b""), "infra")]:
        monkeypatch.setattr(Sandbox, "_execute", Mock(return_value=compile_result))
        assert EvalVelvet(Const.BODY, tests=Const.GUARDS)[0] == expected
    status, diag = _run_velvet_suite(monkeypatch, (1, b"{cwd}/Tests.lean:4:0: error: failed"))
    assert status == "fail" and diag == "Tests.lean:4:0: error: failed"
    assert _run_velvet_suite(monkeypatch, (2, b"test failure")) == ("fail", "test failure")
    assert _run_velvet_suite(monkeypatch, (0, b"PANIC at identity")) == ("fail", "PANIC at identity")
    assert _run_velvet_suite(monkeypatch, (1, b"[100 bytes cut, filter long command output]"))[0] == "fail"
    for code in (0, 2):
        assert _run_velvet_suite(monkeypatch, (code, b"[100 bytes cut, filter long command output]")) == ("infra", "Lean output truncated")
    assert _run_velvet_suite(monkeypatch, (None, b"")) == ("timeout", "Lean timed out running tests")
    for infra_case in [(137, b""), (1, b"No space left on device"), (1, b"Disk quota exceeded"), (1, b"failed to create thread"), (1, b"bwrap: unavailable")]:
        assert _run_velvet_suite(monkeypatch, infra_case)[0] == "infra"
    for exc in (AssertionError("private"), OSError("disk")):
        assert _run_velvet_suite(monkeypatch, exc) == ("infra", "Lean compiler unavailable")
    assert _run_velvet_suite(monkeypatch, (0, b"bwrap: unavailable\nfailed to create thread\n"))[0] == "ok"
    for infra_case in [(0, b"[100 bytes cut, filter long command output]"), (137, b"")]:
        _run_velvet_suite(monkeypatch, infra_case)
        with pytest.raises(AssertionError, match="Lean compiler unavailable|Lean output truncated"):
            eval_velvet_suite(Const.BODY, tests=Const.GUARDS)


@pytest.mark.parametrize("options", [{"tests": "example"}, {"path": "source", "method": "solve", "tests": "example"}, {"path": "source", "method": "solve", "args": (), "signature": "method solve"}])
def test_compile_velvet_rejects_mixed_or_missing_inputs(options: dict[str, object]) -> None:
    with pytest.raises(TypeError):
        CompileVelvet(**options)


@pytest.mark.parametrize("signature", ["", "method", "def solve"])
def test_compile_velvet_rejects_incomplete_signature(signature: str) -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(VelvetAuthor.Candidate).validate_python(f"import Velvet\n{signature}\ndo\n", context=signature)


def test_velvet_allows_prove_correct_prefix_in_identifier() -> None:
    body, proof = TypeAdapter(VelvetAuthor.Candidate).validate_python(Const.BODY + "prove_correct identity by\nprove_correct_helper\n", context=Const.SIGNATURE)
    assert body == Const.BODY and proof == "prove_correct identity by\nprove_correct_helper\n"


def test_velvet_validates_evaluation_before_compiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Sandbox, "_execute", Mock(side_effect=AssertionError("unexpected execution")))
    assert EvalVelvet(Const.BODY, method="bad name", args=())[0] == "fail"
    assert EvalVelvet(Const.BODY, method="identity", args=(1.5,))[0] == "fail"


def _verify_velvet_exec(work: Sandbox, argv: list[str], artifact: io.BytesIO, exit_code: int | None) -> tuple[int | None, bytes]:
    if argv[-1] == "Program.lean":
        (work.cwd / "Program.olean").write_bytes(b"compiled")
        return 0, b""
    assert argv == ["lean", "--run", "Verify.lean", "identity"]
    assert (work.cwd / "Program.olean").read_bytes() == b"compiled"
    assert not (work.cwd / "Program.lean").exists()
    assert not artifact.getvalue()
    return exit_code, b""


@pytest.mark.parametrize("exit_code, status", [(0, "ok"), (2, "fail"), (1, "infra"), (None, "timeout")])
def test_verify_velvet_only_exports_verified_modules(monkeypatch: pytest.MonkeyPatch, exit_code: int | None, status: str) -> None:
    artifact = io.BytesIO()
    monkeypatch.setattr(Sandbox, "__call__", lambda work, argv, *_args, **_kwargs: _verify_velvet_exec(work, argv, artifact, exit_code))
    assert VerifyVelvet(Const.BODY + Const.PROOF, "identity", artifact=artifact)[0] == status
    assert artifact.getvalue() == (b"compiled" if status == "ok" else b"")


def test_velvet_honors_falsey_workspace() -> None:
    workspace = MagicMock()
    workspace.__bool__.return_value = False
    workspace.return_value.__enter__.return_value.return_value = (1, b"compile error")
    assert CompileVelvet(Const.BODY, workspace=workspace) == ("fail", "compile error")
    workspace.assert_called_once_with({"Program.lean": Const.BODY})


def _behavior_only_exec(work: Sandbox, argv: list[str], on_stage: Callable[[Path], None]) -> tuple[int, bytes]:
    on_stage(work.cwd)
    if argv[-1] == "Program.lean":
        assert (work.cwd / "Program.lean").read_text().strip() == Const.BODY.strip()
        (work.cwd / "Program.olean").write_bytes(b"artifact")
    else:
        assert argv[-1] == "Tests.lean"
        assert (work.cwd / "Program.olean").read_bytes() == b"artifact"
        assert not (work.cwd / "Program.lean").exists()
        assert Const.GUARDS in (work.cwd / "Tests.lean").read_text()
    return 0, b""


def test_velvet_behavior_only_compiles_the_body(monkeypatch: pytest.MonkeyPatch) -> None:
    stages: list[Path] = []
    monkeypatch.setattr(Sandbox, "__call__", lambda work, argv, *_args, **_kwargs: _behavior_only_exec(work, argv, stages.append))
    assert eval_velvet_suite(Const.BODY + Const.PROOF, tests=Const.GUARDS) == "pass"
    assert len(stages) == 2 and stages[0] != stages[1]


def test_velvet_live_behavior_survives_unterminated_proof() -> None:
    body, proof = TypeAdapter(VelvetAuthor.Candidate).validate_python("-- solution\n" + Const.BODY + Const.PROOF + "/-", context=Const.SIGNATURE)
    assert proof is None and eval_velvet_suite(body, tests=Const.GUARDS) == "pass"


def _timeout_exec(work: Sandbox, argv: list[str], timeout: float, behavior_times_out: bool) -> tuple[int | None, bytes]:
    if argv[-1] == "Program.lean":
        if "prove_correct" in (work.cwd / "Program.lean").read_text():
            assert timeout == 120
            return None, b""
        assert timeout == 60
        (work.cwd / "Program.olean").write_bytes(b"artifact")
        return 0, b""
    assert argv[-1] == "Tests.lean" and timeout == 60
    return (None if behavior_times_out else 0), b""


@pytest.mark.parametrize("behavior_times_out", [False, True])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_velvet_timeouts_are_independent(monkeypatch: pytest.MonkeyPatch, behavior_times_out: bool, newline: str) -> None:
    monkeypatch.setattr(Sandbox, "_execute", lambda work, argv, timeout, *_args, **_kwargs: _timeout_exec(work, argv, timeout, behavior_times_out))
    source = (Const.BODY + Const.PROOF).replace("\n", newline)
    assert VerifyVelvet(source, "identity", timeout=120)[0] == "timeout"
    assert EvalVelvet(source, tests=Const.GUARDS, timeout=60)[0] == ("timeout" if behavior_times_out else "ok")


@pytest.mark.parametrize("suffix, bad_body", [("\tprove_correct identity by\n  skip\n", False), (" prove_correct identity by\n  skip\n", True), ("/-\nprove_correct example\n-/\n" + Const.PROOF + "/-", False), ("/-\n" + Const.PROOF, True), ("prove_correct other by\n  skip\n", False), ("prove_correct\nidentity by\n  skip\n", False), (Const.PROOF * 2, False), (Const.PROOF + "  skip prove_correct\n", False)])
def test_velvet_malformed_proof_does_not_reach_compiler(suffix: str, bad_body: bool) -> None:
    source = (Const.BODY.rstrip() if suffix.startswith(" ") else Const.BODY) + suffix
    if bad_body:
        with pytest.raises(ValidationError):
            TypeAdapter(VelvetAuthor.Candidate).validate_python(source, context=Const.SIGNATURE)
        return
    body, proof = TypeAdapter(VelvetAuthor.Candidate).validate_python(source, context=Const.SIGNATURE)
    assert proof is None and body.rstrip() == Const.BODY.rstrip()


@pytest.mark.parametrize("code, diagnostic", [(1, b"bwrap: unavailable"), (1, b"error writing Program.olean: No space left on device"), (1, b"error writing Program.olean: Disk quota exceeded"), (1, b"failed to create thread"), (0, b"[100 bytes cut, filter long command output]"), (137, b"")])
def test_velvet_infrastructure_error(monkeypatch: pytest.MonkeyPatch, code: int, diagnostic: bytes) -> None:
    monkeypatch.setattr(Sandbox, "_execute", lambda *_, **__: (code, diagnostic))
    with pytest.raises(AssertionError, match="Lean compiler unavailable|Lean output truncated"):
        eval_velvet_suite(Const.BODY, tests=Const.GUARDS)


def _infra_text_exec(work: Sandbox, argv: list[str]) -> tuple[int, bytes]:
    if argv[-1] == "Program.lean":
        (work.cwd / "Program.olean").write_bytes(b"artifact")
    return 0, b"bwrap: unavailable\nfailed to create thread\n"


def test_velvet_ignores_infrastructure_text_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Sandbox, "_execute", lambda work, argv, *_args, **_kwargs: _infra_text_exec(work, argv))
    assert VerifyVelvet(Const.BODY + Const.PROOF, "identity")[0] == "ok"
    assert eval_velvet_suite(Const.BODY, tests=Const.GUARDS) == "pass"


def test_velvet_missing_artifact(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Sandbox, "_execute", lambda *_, **__: (0, b""))
    assert VerifyVelvet(Const.BODY, "identity")[1] == "Lean did not produce a regular Program.olean file"
    with pytest.raises(AssertionError, match="Lean did not produce a regular Program.olean file"):
        eval_velvet_suite(Const.BODY, tests=Const.GUARDS)


def test_velvet_rejects_blank_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(CompileVelvet, "_compile_module", lambda *args, **kwargs: pytest.fail("unexpected compilation"))
    with pytest.raises(AssertionError, match="blank"):
        eval_velvet_suite(Const.BODY, tests=" \n\t")


def test_velvet_artifact_io_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Sandbox, "_execute", lambda *args, **kwargs: (0, b""))
    monkeypatch.setattr(CompileVelvet, "_read_artifact", Mock(side_effect=OSError(errno.EIO, "I/O error")))
    assert VerifyVelvet(Const.BODY, "identity")[0] == "infra"
    with pytest.raises(AssertionError, match="Lean compiler unavailable"):
        eval_velvet_suite(Const.BODY, tests=Const.GUARDS)


@pytest.mark.parametrize("diagnostic", [b"[100 bytes cut, filter long command output]", b"Lean timed out unexpectedly", b"Lean did not produce a regular Program.olean file"])
def test_velvet_failed_compile_diagnostics(monkeypatch: pytest.MonkeyPatch, diagnostic: bytes) -> None:
    monkeypatch.setattr(Sandbox, "_execute", lambda *_, **__: (1, diagnostic))
    assert eval_velvet_suite(Const.BODY, tests=Const.GUARDS) == "compile_fail"


def make_pdf(pages: list[str], *, draw_box: bool = False, mediabox: tuple[int, int, int, int] = (0, 0, 200, 100), user_unit: float | None = None) -> bytes:
    out = io.BytesIO()
    with Pdf.new() as pdf:
        font = pdf.make_indirect(Dictionary(Type=Name.Font, Subtype=Name.Type1, BaseFont=Name.Helvetica))
        for text in pages:
            page = pdf.add_blank_page()
            page.MediaBox = list(mediabox)
            if user_unit is not None:
                page.UserUnit = user_unit
            page.Resources = Dictionary(Font=Dictionary(F1=font))
            stream = b"0 0 1 rg 10 10 60 30 re f 0 0 0 rg\n" if draw_box else b""
            if text:
                lines = (String(line.encode()).unparse() + b" Tj" for line in text.split("\n"))
                stream += b"BT /F1 12 Tf 10 70 Td\n" + b"\n0 -14 Td\n".join(lines) + b"\nET"
            page.Contents = pdf.make_stream(stream)
        pdf.save(out, compress_streams=False, deterministic_id=True, min_version="1.4")
    return out.getvalue()


def mutate_pdf(pdf: bytes, marker: bytes, replacement: bytes) -> bytes:
    assert pdf.count(marker) == 1
    return pdf.replace(marker, replacement)


class VisionModel(Model, abstract=True):
    supports_images: ClassVar[bool] = True

    def __new__(cls) -> Self:
        return object.__new__(cls)


class _TextOnlyModel(Model, abstract=True):
    supports_images: ClassVar[bool] = False

    def __new__(cls) -> Self:
        return object.__new__(cls)


class LongImageTool(Tool):
    _description = "Return long text with images"
    images: ClassVar[tuple[tuple[str, bytes], ...]] = ()

    def __new__(cls) -> str | tuple[str, tuple[tuple[str, bytes], ...]]:
        return "x" * 1000, cls.images


class OtherTool(Tool):
    _description = "other tool"

    def __new__(cls, record_read: str, number_pdf_lines: str) -> str:
        return record_read + number_pdf_lines


class OtherAgent(Agent):
    _description = "other agent"

    def __new__(cls, record_read: str, number_pdf_lines: str) -> str:
        return record_read + number_pdf_lines


class PublicRead(Read):
    _excluded_parameters = ()

    def __new__(cls, record_read: str, number_pdf_lines: str) -> str:
        return record_read + number_pdf_lines


class OtherRead(Read):
    def __new__(cls, path: str) -> str:
        return path


class Diagnostic(Agent):
    _description = "structured diagnostics"

    def __new__(cls) -> dict[str, object]:
        return {"report": "ok", "errors": ["failure"]}


def test_read_pdf_delimited_text_and_page_selection(tmp_path: Path) -> None:
    (tmp_path / "paper.pdf").write_bytes(make_pdf(["Alpha line 1\nAlpha line 2", "", "Gamma page"]))
    assert call(("read", {"path": "paper.pdf"}), tmp_path) == "--- page 1 of 3 ---\nAlpha line 1\nAlpha line 2\n\n--- page 2 of 3 ---\n[no extractable text]\n\n--- page 3 of 3 ---\nGamma page"
    assert call(("read", {"path": "paper.pdf", "pages": "2"}), tmp_path) == "--- page 2 of 3 ---\n[no extractable text]"
    assert call(("read", {"path": "paper.pdf", "pages": "1-2"}), tmp_path) == "--- page 1 of 3 ---\nAlpha line 1\nAlpha line 2\n\n--- page 2 of 3 ---\n[no extractable text]"
    assert call(("read", {"path": "paper.pdf", "pages": "3, 1-2, 2"}), tmp_path) == "--- page 3 of 3 ---\nGamma page\n\n--- page 1 of 3 ---\nAlpha line 1\nAlpha line 2\n\n--- page 2 of 3 ---\n[no extractable text]"
    assert call(("read", {"path": "paper.pdf", "pages": "1", "offset": 2, "limit": 1}), tmp_path) == "Alpha line 1\n[1 more lines, use offset=3]"
    (tmp_path / "indent.pdf").write_bytes(make_pdf(["  Indented\nPlain"]))
    assert call(("read", {"path": "indent.pdf"}), tmp_path) == "--- page 1 of 1 ---\n Indented\nPlain"
    cmap = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /Test def /CMapType 2 def 1 begincodespacerange <00> <FF> endcodespacerange 2 beginbfchar <41> <03B1> <42> <D800> endbfchar endcmap CMapName currentdict /CMap defineresource pop end end"
    uni_pdf = b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n2 0 obj << /Type /Pages /Kids [4 0 R] /Count 1 >> endobj\n3 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >> endobj\n4 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 5 0 R /Resources << /Font << /F1 3 0 R >> >> >> endobj\n5 0 obj << /Length 36 >>\nstream\nBT /F1 12 Tf 10 70 Td (A B) Tj ET\nendstream\nendobj\n6 0 obj << /Length " + str(len(cmap)).encode() + b" >>\nstream\n" + cmap + b"\nendstream\nendobj\ntrailer << /Size 7 /Root 1 0 R >>\n%%EOF\n"
    (tmp_path / "unicode.pdf").write_bytes(uni_pdf)
    assert call(("read", {"path": "unicode.pdf"}), tmp_path) == "--- page 1 of 1 ---\n\u03b1\ufffd"
    for rel in ("UPPER.PDF", "-dash.pdf", "dir\n/doc.pdf"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(make_pdf(["Odd path ok"]))
        assert call(("read", {"path": rel}), tmp_path) == "--- page 1 of 1 ---\nOdd path ok"


def test_read_pdf_errors_and_limits(tmp_path: Path) -> None:
    sample = make_pdf(["Page one", "Page two", "Page three"])
    (tmp_path / "sample.pdf").write_bytes(sample)
    (tmp_path / "locked.pdf").write_bytes(mutate_pdf(sample, b"trailer << ", b"trailer << /Encrypt << /Filter /Standard /V 1 /R 2 /O <" + b"00" * 32 + b"> /U <" + b"00" * 32 + b"> /P -4 >> "))
    assert call(("read", {"path": "locked.pdf"}), tmp_path) == "error: locked.pdf is encrypted"

    (tmp_path / "corrupt.pdf").write_bytes(b"not a pdf at all")
    assert call(("read", {"path": "corrupt.pdf"}), tmp_path).startswith("error: corrupt.pdf is not a valid PDF")
    (tmp_path / "empty.pdf").write_bytes(b"")
    assert call(("read", {"path": "empty.pdf"}), tmp_path).startswith("error: empty.pdf is not a valid PDF")

    (tmp_path / "zero.pdf").write_bytes(b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n2 0 obj << /Type /Pages /Kids [] /Count 0 >> endobj\nxref\n0 3\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \ntrailer << /Size 3 /Root 1 0 R >>\nstartxref\n107\n%%EOF\n")
    assert call(("read", {"path": "zero.pdf"}), tmp_path) == "error: zero.pdf has no pages"

    (tmp_path / "huge.pdf").write_bytes(b"0" * 32_000_001)
    assert call(("read", {"path": "huge.pdf"}), tmp_path) == "error: huge.pdf is larger than 32000000 bytes"

    for bad in ("", "   ", "0", "-1", "3-1", "1-4", "4", "abc", "1,,2"):
        assert call(("read", {"path": "sample.pdf", "pages": bad}), tmp_path).startswith("error:")

    (tmp_path / "many.pdf").write_bytes(make_pdf([""] * 105))
    assert "select at most 100 pages" in call(("read", {"path": "many.pdf"}), tmp_path)
    assert call(("read", {"path": "many.pdf", "pages": "1-2"}), tmp_path) == "--- page 1 of 105 ---\n[no extractable text]\n\n--- page 2 of 105 ---\n[no extractable text]"

    (tmp_path / "note.txt").write_text("line1\nline2\n")
    assert call(("read", {"path": "note.txt"}), tmp_path) == "line1\nline2"
    assert call(("read", {"path": "note.txt", "pages": "1"}), tmp_path) == "error: pages and render are only supported for PDF files"
    assert call(("read", {"path": "note.txt", "render": True}), tmp_path) == "error: pages and render are only supported for PDF files"


def _assert_pdf_render_caps(sandbox: Sandbox, monkeypatch: pytest.MonkeyPatch, images: tuple[tuple[str, bytes], ...]) -> None:
    monkeypatch.setattr(LongImageTool, "images", images)
    with monkeypatch.context() as m:
        m.setattr(ExecutionLoop, "_max_chars", 200)
        [(clipped, attached)] = dispatch([(LongImageTool.name, {})], sandbox, [LongImageTool])
    assert attached == images and "characters cut" in clipped
    with monkeypatch.context() as m:
        m.setattr("tiny_harness.tools.read._PdfReader._max_image_bytes", 16)
        assert "exceeds 16 bytes" in dispatch([("read", {"path": "fig.pdf", "pages": "1", "render": True})], sandbox, [Read], VisionModel())[0]
    with monkeypatch.context() as m:
        m.setattr("tiny_harness.tools.read._PdfReader._max_total_image_bytes", len(images[0][1]) + 1)
        assert "rendered pages exceed" in dispatch([("read", {"path": "fig.pdf", "pages": "1,2", "render": True})], sandbox, [Read], VisionModel())[0]
    with monkeypatch.context() as m:
        m.setattr("tiny_harness.tools.read._PdfReader._max_pdf_text_bytes", 4)
        assert "extracted text exceeds 4 bytes" in dispatch([("read", {"path": "fig.pdf", "pages": "1"})], sandbox, [Read])[0]
    with monkeypatch.context() as m:
        m.setattr("tiny_harness.tools.read._PdfReader._max_pdf_text_bytes", 6)
        assert dispatch([("read", {"path": "fig.pdf", "pages": "1"})], sandbox, [Read]) == ["--- page 1 of 5 ---\nPage 1"]


def test_read_pdf_render_bounds_and_multimodal_compatibility(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture) -> None:
    (tmp_path / "fig.pdf").write_bytes(make_pdf(["Page 1", "Page 2", "Page 3", "Page 4", "Page 5"], draw_box=True))
    sandbox = Sandbox(tmp_path)
    assert dispatch([("read", {"path": "fig.pdf", "pages": "1", "render": True})], sandbox, [Read]) == ["error: rendered PDF pages require a multimodal model; omit render to read extracted text"]
    assert dispatch([("read", {"path": "fig.pdf", "pages": "1", "render": True})], sandbox, [Read], _TextOnlyModel()) == ["error: rendered PDF pages require a multimodal model; omit render to read extracted text"]
    assert "at most 4 pages" in dispatch([("read", {"path": "fig.pdf", "render": True})], sandbox, [Read], VisionModel())[0]
    before = sorted(p.name for p in tmp_path.iterdir())
    exec_spy = mocker.spy(sandbox, "_execute")
    [(text, images)] = dispatch([("read", {"path": "fig.pdf", "pages": "1,3", "render": True})], sandbox, [Read], VisionModel())
    calls = exec_spy.call_args_list
    assert calls[0].args[0][0] == "head" and {c.args[0][0] for c in calls[1:]} == {"pdfinfo", "pdftotext", "pdftoppm"}
    assert all(c.kwargs["stdin"] == (tmp_path / "fig.pdf").read_bytes() for c in calls[1:]) and sorted(p.name for p in tmp_path.iterdir()) == before
    assert text == "--- page 1 of 5 ---\nPage 1\n\n--- page 3 of 5 ---\nPage 3" and [label for label, _ in images] == ["fig.pdf page 1 of 5", "fig.pdf page 3 of 5"]
    for _, png in images:
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        with Image.open(io.BytesIO(png)) as img:
            assert img.format == "PNG" and img.size[0] > 0 and img.size[1] > 0
    _assert_pdf_render_caps(sandbox, monkeypatch, images)


def _assert_pdf_render_limits_and_ihdr(tmp_path: Path, sandbox: Sandbox, base: bytes, mocker: MockerFixture) -> None:
    for name, data in (("unit.pdf", make_pdf(["Scaled"], draw_box=True, mediabox=(0, 0, 200, 100), user_unit=10)), ("u1000.pdf", make_pdf(["Scaled"], draw_box=True, mediabox=(0, 0, 200, 100), user_unit=1000)), ("dup.pdf", mutate_pdf(base, b"/MediaBox [ 0 0 200 100 ]", b"/MediaBox [0 0 10000 10000] /MediaBox [0 0 100 100]"))):
        (tmp_path / name).write_bytes(data)
        [(_, images)] = dispatch([("read", {"path": name, "render": True})], sandbox, [Read], VisionModel())
        assert len(images) == 1
        with Image.open(io.BytesIO(images[0][1])) as img:
            assert max(img.size) <= 1537
    (tmp_path / "long_info.pdf").write_bytes(mutate_pdf(base, b"trailer << ", b"trailer << /Info << /Title (Page 1 size: 1.2.3 x 1 pts\n" + b"a" * 70000 + b") >> "))
    [(_, images)] = dispatch([("read", {"path": "long_info.pdf", "render": True})], sandbox, [Read], VisionModel())
    assert len(images) == 1
    assert call(("read", {"path": "ok.pdf", "pages": ",".join(["1"] * 35000)}), tmp_path) == "--- page 1 of 1 ---\nHello"
    spy = mocker.spy(sandbox, "_execute")
    for bad in ("", "bad", "3-1"):
        assert dispatch([("read", {"path": "ok.pdf", "pages": bad})], sandbox, [Read])[0].startswith("error:")
    assert spy.call_count == 0
    fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + struct.pack(">II", 2000, 2000) + b"\x08\x02\x00\x00\x00"
    outputs = {"head": base, "pdfinfo": b"Pages: 1\nPage    1 size: 200 x 100 pts\n", "pdftotext": b"hi\n\x0c"}
    mocker.patch.object(sandbox, "_execute", new=lambda argv, *_, **__: (0, outputs[argv[0]]))
    for png, error in ((fake_png, "pixel limit"), (b"warn", "did not produce a PNG")):
        outputs["pdftoppm"] = png
        assert error in dispatch([("read", {"path": "ok.pdf", "render": True})], sandbox, [Read], VisionModel())[0]


def test_read_pdf_blocks_host_subprocess_and_malformed_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture) -> None:
    sandbox = Sandbox(tmp_path)
    base = make_pdf(["Hello"])
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    marker = tmp_path / "jbig2_ran"
    fake = bin_dir / "jbig2dec"
    fake.write_text(f"#!/bin/sh\ntouch {marker}\nexit 0\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    (tmp_path / "jbig2.pdf").write_bytes(mutate_pdf(base, b"<< /Length ", b"<< /Filter /JBIG2Decode /Length "))
    assert call(("read", {"path": "jbig2.pdf"}), tmp_path) == "--- page 1 of 1 ---\n[no extractable text]" and not marker.exists()
    (tmp_path / "no_pages.pdf").write_bytes(b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\nxref\n0 2\n0000000000 65535 f \n0000000009 00000 n \ntrailer << /Size 2 /Root 1 0 R >>\nstartxref\n50\n%%EOF\n")
    assert call(("read", {"path": "no_pages.pdf"}), tmp_path).startswith("error: no_pages.pdf is not a valid PDF")
    (tmp_path / "ok.pdf").write_bytes(base)
    assert call(("read", {"path": "ok.pdf", "pages": "9" * 4301}), tmp_path).startswith("error: invalid page selection")
    (tmp_path / "thin.pdf").write_bytes(make_pdf(["Thin"], mediabox=(0, 0, 10, 3000)))
    assert "aspect ratio" in dispatch([("read", {"path": "thin.pdf", "render": True})], sandbox, [Read], VisionModel())[0]
    _assert_pdf_render_limits_and_ihdr(tmp_path, sandbox, base, mocker)


def _build_large_greek_pdf() -> bytes:
    cmap = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /G def /CMapType 2 def 1 begincodespacerange <00> <FF> endcodespacerange 1 beginbfchar <41> <03B1> endbfchar endcmap CMapName currentdict /CMap defineresource pop end end"
    chunk = b"(" + b"A" * 1000 + b") Tj 0 -1 Td\n"
    stream = b"BT /F1 12 Tf 10 70 Td\n" + chunk * 15 + b"ET"
    objs: list[bytes] = [b"<< /Type /Catalog /Pages 2 0 R >>", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 4 0 R >>", b"<< /Length " + str(len(cmap)).encode() + b" >>\nstream\n" + cmap + b"\nendstream", b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"]
    page_ids: list[int] = []
    for _ in range(20):
        page_ids.append(len(objs) + 1)
        objs.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 5 0 R /Resources << /Font << /F1 3 0 R >> >> >>")
    objs[1] = b"<< /Type /Pages /Kids [" + " ".join(f"{p} 0 R" for p in page_ids).encode() + b"] /Count 20 >>"
    greek = bytearray(b"%PDF-1.4\n")
    for i, body in enumerate(objs, 1):
        greek.extend(f"{i} 0 obj\n".encode() + body + b"\nendobj\n")
    greek.extend(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\n%%EOF\n".encode())
    return bytes(greek)


def test_read_pdf_handles_large_unicode_stderr_flood_and_metadata_spoofing(tmp_path: Path) -> None:
    (tmp_path / "greek.pdf").write_bytes(_build_large_greek_pdf())
    res = call(("read", {"path": "greek.pdf"}), tmp_path)
    assert res.startswith("--- page 1 of 20 ---\n\u03b1") and "error:" not in res
    flood_stream = b"BT " + b"UnknownOp " * 3000 + b"ET"
    flood = b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Contents 4 0 R >> endobj\n4 0 obj << /Length " + str(len(flood_stream)).encode() + b" >>\nstream\n" + flood_stream + b"\nendstream\nendobj\ntrailer << /Size 5 /Root 1 0 R >>\n%%EOF\n"
    (tmp_path / "stderr_flood.pdf").write_bytes(flood)
    t0 = time.monotonic()
    assert call(("read", {"path": "stderr_flood.pdf"}), tmp_path) == "--- page 1 of 1 ---\n[no extractable text]"
    assert time.monotonic() - t0 < 15
    two = make_pdf(["First", "Second"])
    for name, spoof in (("spoof_enc.pdf", b"My Paper\nEncrypted: yes"), ("spoof_pages.pdf", b"My Paper\nPages: 1")):
        (tmp_path / name).write_bytes(mutate_pdf(two, b"trailer << ", b"trailer << /Info << /Title (" + spoof + b") >> "))
        assert call(("read", {"path": name}), tmp_path) == "--- page 1 of 2 ---\nFirst\n\n--- page 2 of 2 ---\nSecond"
        assert call(("read", {"path": name, "pages": "2"}), tmp_path) == "--- page 2 of 2 ---\nSecond"


@pytest.mark.parametrize("argument", ["record_read", "number_pdf_lines", "pdf_bytes"])
def test_read_callbacks_are_private_and_per_call(tmp_path: Path, argument: str) -> None:
    (tmp_path / "paper.txt").write_text("a\nb\nc")
    sandbox = Sandbox(tmp_path)
    record = Mock()
    read = ("read", {"path": "paper.txt", "offset": 2})
    forged = ("read", {"path": "paper.txt", argument: None})
    skipped, error = _dispatch_read([read, forged], sandbox, [Read], {"record_read": record})
    assert "skipped" in skipped and argument in error
    record.assert_not_called()
    assert _dispatch_read([read], sandbox, [Read], {"record_read": record}) == ["b\nc"]
    assert dispatch([read], sandbox, [Read]) == ["b\nc"]
    record.assert_called_once_with("paper.txt", ["a", "b", "c"], range(2, 4))


def test_read_callback_names_are_public_elsewhere(tmp_path: Path) -> None:
    calls = [(tool.name, {"record_read": "on", "number_pdf_lines": "off"}) for tool in (OtherTool, OtherAgent, PublicRead)]
    calls.append((OtherRead.name, {"path": "file"}))
    assert _dispatch_read(calls, Sandbox(tmp_path), [OtherTool, OtherAgent, PublicRead, OtherRead], {"record_read": Mock(), "number_pdf_lines": True}) == ["onoff", "onoff", "onoff", "file"]


def test_dispatch_preserves_unrelated_report_fields(tmp_path: Path) -> None:
    [output] = dispatch([(Diagnostic.name, {})], Sandbox(tmp_path), [Diagnostic])
    assert json.loads(output) == {"report": "ok", "errors": ["failure"]}
