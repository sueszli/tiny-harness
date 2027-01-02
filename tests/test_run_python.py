import json
import math
import shutil
import socket
import subprocess
import time
from fractions import Fraction
from inspect import cleandoc
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest
from pydantic import TypeAdapter

from tiny_harness.main import ExecutionLoop
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.run_python import EvalPython, RunPython


def test_run_python_executes_via_offline_isolated_uv_in_sandbox() -> None:
    source = cleandoc("""
        import os
        import sys
        from fractions import Fraction

        match (sys.version_info.major, sys.version_info.minor):
            case (major, minor) if (major, minor) >= (3, 12):
                print(f"{major}.{minor}|{Fraction(2, 6)}|{os.environ.get('UV') is not None}")
            case _:
                sys.exit(9)
    """)
    with patch("subprocess.Popen", wraps=subprocess.Popen) as launch:
        status, output = RunPython(source)
    assert status == "ok", output
    parts = output.strip().split("|")
    assert len(parts) == 3 and parts[1] == "1/3" and parts[2] == "True"
    argv = launch.call_args.args[0]
    assert "/usr/bin/bwrap" in argv and "/opt/uv/bin/uv" in argv
    for flag in ("--offline", "--no-project", "--no-config", "--isolated", "--no-python-downloads"):
        assert flag in argv


def test_run_python_ignores_pep723_script_metadata() -> None:
    source = cleandoc("""
        # /// script
        # dependencies = ["nonexistent-package-xyz-12345"]
        # ///
        print("metadata-ignored")
    """)
    assert RunPython(source) == ("ok", "metadata-ignored\n")


def _isolation_probe(canary: Path, repo: Path, port: int) -> str:
    return cleandoc(f"""
        import os, pathlib, socket
        assert os.environ["HOME"] == "/tmp" and os.environ["USER"] == "agent" and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        assert "RUN_PYTHON_SECRET" not in os.environ
        assert not pathlib.Path({str(canary)!r}).exists() and not pathlib.Path({str(Path.home())!r}).exists()
        assert not pathlib.Path({str(repo / "tiny_harness/sandbox.py")!r}).exists()
        assert sorted(os.listdir("/opt/uv/bin")) == ["uv"] and not os.access("/opt/uv/bin/uv", os.W_OK)
        with open("/proc/net/dev") as fh:
            assert [line.split(":")[0].strip() for line in fh.readlines()[2:]] == ["lo"]
        for addr in [("127.0.0.1", {port}), ("192.0.2.1", 80)]:
            with socket.socket() as sock:
                sock.settimeout(1)
                assert sock.connect_ex(addr) != 0
        print("isolated")
    """)


def test_run_python_isolation_host_files_env_and_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    token = uuid4().hex
    monkeypatch.setenv("RUN_PYTHON_SECRET", token)
    repo = Path(__file__).parents[1].resolve()
    with TemporaryDirectory(prefix=".run-py-canary-", dir=Path.home()) as home_dir:
        canary = Path(home_dir) / "secret.txt"
        canary.write_text(token, encoding="utf-8")
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            status, output = RunPython(_isolation_probe(canary, repo, listener.getsockname()[1]))
        assert status == "ok" and output == "isolated\n" and canary.read_text(encoding="utf-8") == token
    assert tmp_path.is_dir()


def test_run_python_failures_timeout_truncation_and_infra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert RunPython("def broken(:\n")[0] == "fail"
    status, out = RunPython("1 / 0\n")
    assert status == "fail" and "ZeroDivisionError" in out and str(tmp_path) not in out
    assert RunPython("import sys\nsys.exit(2)\n")[0] == "fail"
    assert RunPython("print('a\0b')")[0] == "fail"
    ok_status, flood = RunPython("print('x' * 200000)\n")
    assert ok_status == "ok" and "bytes cut" in flood and len(flood) <= 1 << 17
    start = time.monotonic()
    t_status, t_out = RunPython("while True:\n    pass\n", timeout=0.5)
    assert t_status == "timeout" and "timeout" in t_out and time.monotonic() - start < 5.0
    with monkeypatch.context() as ctx:
        ctx.setattr(Sandbox, "_execute", Mock(side_effect=AssertionError("private host detail")))
        i_status, i_out = RunPython("print(1)")
        assert i_status == "infra" and "private host detail" not in i_out
    with monkeypatch.context() as ctx:
        ctx.setenv("PATH", "")
        ctx.setenv("HOME", str(tmp_path / "empty-home"))
        assert RunPython("print(1)")[0] == "infra"


def test_eval_python_exact_values_and_per_case_exceptions() -> None:
    source = cleandoc("""
        def transform(x):
            if x == "boom":
                raise ValueError("bad input")
            if x == "zero":
                return 1 / 0
            return x
    """)
    cases: list[tuple[object, ...]] = [(None,), (True,), (False,), (0,), (1,), (10**40,), ("hi",), (0.0,), (-0.0,), (float("inf"),), (float("-inf"),), (float("nan"),), (Fraction(-3, 7),), ([1, (True, None, Fraction(5, 2), [float("inf")])],), ("boom",), ("zero",)]
    res = EvalPython(source, "transform", cases)
    assert res["status"] == "ok" and res["execution_mode"] == "bwrap" and res["reason"] is None
    vals = res["results"]
    assert len(vals) == len(cases) and vals[0] == {"ok": True, "value": None}
    assert vals[1]["value"] is True and vals[2]["value"] is False
    assert type(vals[3]["value"]) is int and vals[3]["value"] == 0 and type(vals[4]["value"]) is int and vals[4]["value"] == 1
    assert vals[5]["value"] == 10**40 and vals[6]["value"] == "hi"
    assert vals[7]["value"] == 0.0 and math.copysign(1.0, vals[8]["value"]) == -1.0
    assert math.isinf(vals[9]["value"]) and vals[9]["value"] > 0 and math.isinf(vals[10]["value"]) and vals[10]["value"] < 0 and math.isnan(vals[11]["value"])
    assert type(vals[12]["value"]) is Fraction and vals[12]["value"] == Fraction(-3, 7)
    nested = vals[13]["value"]
    assert type(nested) is list and type(nested[1]) is tuple and nested[1][2] == Fraction(5, 2)
    assert vals[14] == {"ok": False, "exception": {"type": "ValueError", "message": "bad input"}}
    assert vals[15]["ok"] is False and vals[15]["exception"]["type"] == "ZeroDivisionError"


def test_eval_python_ignores_stdout_stderr_and_unlinks_cases() -> None:
    source = cleandoc("""
        import os, sys

        def check(n):
            print("stdout noise")
            print("stderr noise", file=sys.stderr)
            assert not os.path.exists("cases.json")
            return n * 2
    """)
    res = EvalPython(source, "check", [(3,), (4,)])
    assert res == {"status": "ok", "execution_mode": "bwrap", "results": [{"ok": True, "value": 6}, {"ok": True, "value": 8}], "reason": None}
    empty = EvalPython(source=source, function_name="check", cases=[])
    assert empty == {"status": "ok", "execution_mode": "bwrap", "results": [], "reason": None}


def test_eval_python_failures_timeout_and_infra(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad_name = EvalPython("def f(x): return x", "bad name", [(1,)])
    assert bad_name["status"] == "fail" and "function_name" in (bad_name["reason"] or "")
    assert EvalPython("def f(x): return x\0", "f", [(1,)])["status"] == "fail"
    assert EvalPython("def broken(:\n", "f", [(1,)])["status"] == "fail"
    missing = EvalPython("x = 1\n", "missing", [(1,)])
    assert missing["status"] == "fail" and "function_name" in (missing["reason"] or "")
    not_callable = EvalPython("x = 1\n", "x", [(1,)])
    assert not_callable["status"] == "fail" and "function_name" in (not_callable["reason"] or "")
    assert EvalPython("def f(x): return {x}\n", "f", [(1,)])["status"] == "fail"
    assert EvalPython("def f():\n    a = []\n    a.append(a)\n    return a\n", "f", [()])["status"] == "fail"
    assert EvalPython("import sys\ndef f(): sys.exit(0)\n", "f", [()])["status"] == "fail"
    assert EvalPython("def f():\n    while True:\n        pass\n", "f", [()], timeout=0.5)["status"] == "timeout"
    with monkeypatch.context() as ctx:
        ctx.setattr(Sandbox, "_execute", Mock(side_effect=AssertionError("unexpected launch")))
        assert EvalPython("def f(x): return x", "f", [({1, 2},)])["status"] == "fail"
    with monkeypatch.context() as ctx:
        ctx.setattr(Sandbox, "_execute", Mock(side_effect=AssertionError("private secret")))
        infra = EvalPython("def f(x): return x", "f", [(1,)])
        assert infra["status"] == "infra" and infra["execution_mode"] == "bwrap" and "private secret" not in (infra["reason"] or "")
    for bad_timeout in (0, -1, True, float("nan"), float("inf")):
        with pytest.raises(AssertionError, match="timeout"):
            EvalPython("def f(x): return x", "f", [(1,)], timeout=bad_timeout)
    assert tmp_path.is_dir()


def test_sandbox_uv_mount_is_opt_in_and_binds_only_executable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    work, host_bin, unused_cache = tmp_path / "work", tmp_path / "host-bin", tmp_path / "unused-cache"
    work.mkdir()
    host_bin.mkdir()
    with patch("subprocess.Popen", wraps=subprocess.Popen) as launch:
        assert Sandbox(work)(["true"], 5) == (0, b"")
    assert "/opt/uv/bin/uv" not in launch.call_args.args[0]
    real_uv = Path(shutil.which("uv") or Path.home() / ".local/bin/uv").resolve(strict=True)
    (host_bin / "uv").symlink_to(real_uv)
    sibling = host_bin / "sibling-secret"
    sibling.write_text("secret", encoding="utf-8")
    monkeypatch.setenv("PATH", str(host_bin))
    monkeypatch.setenv("TINY_HARNESS_CACHE_DIR", str(unused_cache))
    with patch("subprocess.Popen", wraps=subprocess.Popen) as launch, Sandbox(work, uv=True) as box:
        code, out = box(["/opt/uv/bin/uv", "--version"], 5)
        check_code, check_out = box(["bash", "-c", f'[[ "$(ls -A /opt/uv/bin)" == uv && ! -e {str(sibling)!r} ]]'], 5)
    argv = launch.call_args_list[0].args[0]
    idx = argv.index("/opt/uv/bin/uv")
    assert code == 0 and b"uv " in out and check_code == 0 and check_out == b""
    assert argv[idx - 2 : idx + 1] == ["--ro-bind", str(real_uv), "/opt/uv/bin/uv"] and not unused_cache.exists()
    monkeypatch.setenv("PATH", "")
    assert Sandbox(work, uv=True)(["/opt/uv/bin/uv", "--version"], 5)[0] == 0
    monkeypatch.setenv("HOME", str(tmp_path / "empty-home"))
    with pytest.raises(AssertionError, match="uv executable unavailable"):
        Sandbox(work, uv=True)(["true"], 5)


def test_eval_python_dict_round_trip_and_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    sample = {"b": 1, "a": (True, Fraction(1, 3), -0.0, {"k": [None, "z"]})}
    res = EvalPython("def echo(x): return x\n", "echo", [(sample,)])
    assert res["status"] == "ok" and res["reason"] is None
    mapping = res["results"][0]["value"]
    assert type(mapping) is dict and list(mapping.keys()) == ["b", "a"] and mapping["a"][1] == Fraction(1, 3) and math.copysign(1.0, mapping["a"][2]) == -1.0 and mapping["a"][3] == {"k": [None, "z"]}
    assert EvalPython("def f(x): return {1: x}\n", "f", [(1,)])["status"] == "fail"
    assert EvalPython("def f():\n    a = {}\n    a['x'] = a\n    return a\n", "f", [()])["status"] == "fail"
    with monkeypatch.context() as ctx:
        ctx.setattr(Sandbox, "_execute", Mock(side_effect=AssertionError("unexpected launch")))
        assert EvalPython("def f(x): return x", "f", [({1: "a"},)])["status"] == "fail"


def test_eval_python_codec_strict_dict_validation() -> None:
    encode, decode = TypeAdapter(EvalPython.Encoded).validate_python, TypeAdapter(EvalPython.Decoded).validate_python
    enc = encode({"b": 1, "a": True})
    assert enc == {"t": "dict", "v": [["b", {"t": "int", "v": 1}], ["a", {"t": "bool", "v": True}]]}
    ok, val = decode(enc)
    assert ok and list(val.keys()) == ["b", "a"] and val["a"] is True
    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    assert encode({1: "a"}) is None and encode({"a": {1, 2}}) is None and encode(cyclic) is None
    assert decode({"t": "dict", "v": [[1, {"t": "int", "v": 1}]]}) == (False, None)
    assert decode({"t": "dict", "v": [["a", {"t": "int", "v": 1}], ["a", {"t": "int", "v": 2}]]}) == (False, None)
    assert decode({"t": "none", "extra": 1}) == (False, None)
    deep: dict[str, object] = {"t": "none"}
    for _ in range(70):
        deep = {"t": "dict", "v": [["k", deep]]}
    assert decode(deep) == (False, None)


def test_execution_loop_dispatches_run_python_and_eval_python(tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, object]]] = [("run_python", {"source": "print(6 * 7)"}), ("eval_python", {"source": "def add(a, b): return a + b", "function_name": "add", "cases": [[2, 3], [10, -4]]})]
    (step,) = ExecutionLoop(None, calls, Sandbox(tmp_path), tools=[RunPython, EvalPython])
    assert json.loads(step.outputs[0]) == ["ok", "42\n"]
    assert json.loads(step.outputs[1]) == {"status": "ok", "execution_mode": "bwrap", "results": [{"ok": True, "value": 5}, {"ok": True, "value": 6}], "reason": None}
