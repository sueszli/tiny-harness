import json
import math
import re
from collections.abc import Sequence
from fractions import Fraction
from inspect import cleandoc
from pathlib import Path
from secrets import token_hex
from typing import Annotated, Any, Final, Literal

from pydantic import BeforeValidator, Field, TypeAdapter

from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.tool import Tool


class RunPython(Tool):
    type Status = Literal["ok", "fail", "timeout", "infra"]
    type Result = tuple[Status, str]

    UV_RUN: Final[tuple[str, ...]] = ("/opt/uv/bin/uv", "run", "--no-cache", "--offline", "--no-project", "--no-config", "--no-env-file", "--isolated", "--no-python-downloads", "--no-managed-python", "--python", ">=3.12", "--", "python", "-I", "-B")
    _description = "Run a standalone Python 3.12 script in an isolated offline sandbox via uv run. No network, no project or script dependency installs, no host files. Returns [status, output] where status is ok, fail, timeout, or infra."
    _default_timeout = 10.0
    _output_limit = 1 << 17

    @staticmethod
    def _diagnostics(output: bytes) -> set[str]:
        found: set[str] = set()
        if b"No space left on device" in output or b"Disk quota exceeded" in output:
            found.add("storage")
        if b"failed to create thread" in output or output.startswith(b"bwrap:") or b"\nbwrap:" in output or b"No interpreter found" in output or b"error: Failed to initialize" in output:
            found.add("launch")
        for line in output.split(b"\n"):
            if line.startswith(b"[") and re.fullmatch(rb"\[\d+ bytes cut, filter long command output\]", line):
                found.add("truncated")
        return found

    type Diagnostics = Annotated[set[str], BeforeValidator(_diagnostics)]

    @staticmethod
    def _interpret(code: int | None, output: bytes, cwd: Path, timeout: float) -> Result:
        if code is None:
            return "timeout", f"python timeout after {timeout}s"
        diagnostics = RunPython._diagnostics(output)
        if code in (126, 127) or (code != 0 and diagnostics & {"storage", "launch"}):
            return "infra", f"Python runner unavailable (exit {code})"
        prefix = str(cwd)
        text = output.decode(errors="replace").replace(prefix + "/", "").replace(prefix, ".")
        if code != 0:
            return "fail", text.strip()[:4000] or f"python exited with code {code}"
        return "ok", text

    def __new__(cls, source: str, timeout: Annotated[float, Field(strict=True, gt=0, le=600)] = _default_timeout) -> Result:
        assert type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0, "timeout must be positive and finite"
        if type(source) is not str or "\0" in source:
            return "fail", "source must be a string without NUL bytes"
        try:
            with Sandbox(temporary=True, prefix="run-python-", uv=True) as sandbox:
                (sandbox.cwd / "script.py").write_text(source, encoding="utf-8")
                code, output = sandbox([*cls.UV_RUN, "script.py"], timeout, cls._output_limit)
                cwd = sandbox.cwd
        except (AssertionError, OSError):
            return "infra", "Python runner unavailable"
        return cls._interpret(code, output, cwd, timeout)


class EvalPython(Tool):
    _description = "Evaluate a Python function in source on batched positional argument tuples in an isolated offline sandbox via uv run. Returns a dict with status, execution_mode, results, and reason."
    _default_timeout = 10.0
    _output_limit = 1 << 17
    _runner = (
        cleandoc(r"""
            def run():
                import io
                import json
                import math
                import os
                import runpy
                import sys
                import traceback
                from fractions import Fraction

                def encode(val, depth=0):
                    if depth > 64:
                        return None
                    if val is None:
                        return {"t": "none"}
                    if type(val) in (bool, int, str):
                        return {"t": type(val).__name__, "v": val}
                    if type(val) is Fraction:
                        return {"t": "rat", "n": val.numerator, "d": val.denominator}
                    if type(val) is float:
                        return {"t": "float", "v": str(val) if not math.isfinite(val) else val}
                    if type(val) in (list, tuple):
                        items = [encode(x, depth + 1) for x in val]
                        return {"t": type(val).__name__, "v": items} if all(x is not None for x in items) else None
                    if type(val) is dict:
                        if not all(type(k) is str for k in val):
                            return None
                        pairs = [[k, encode(v, depth + 1)] for k, v in val.items()]
                        return {"t": "dict", "v": pairs} if all(p[1] is not None for p in pairs) else None
                    return None

                def decode(tag):
                    kind = tag["t"]
                    if kind == "none":
                        return None
                    if kind in ("bool", "int", "str"):
                        return tag["v"]
                    if kind == "rat":
                        return Fraction(tag["n"], tag["d"])
                    if kind == "float":
                        return float(tag["v"])
                    if kind in ("list", "tuple"):
                        return (list if kind == "list" else tuple)(decode(x) for x in tag["v"])
                    if kind == "dict":
                        return {k: decode(v) for k, v in tag["v"]}
                    raise ValueError(kind)

                path, function_name, start, end, payload_path = sys.argv[1:6]
                with open(payload_path, "r", encoding="utf-8") as fh:
                    raw_cases = json.load(fh)
                os.unlink(payload_path)
                cases = [[decode(arg) for arg in case] for case in raw_cases]
                out_fd = os.dup(1)
                sys.stdout = io.StringIO()
                sys.stderr = io.StringIO()
                error = None
                results = []
                try:
                    ns = runpy.run_path(path)
                    if function_name not in ns:
                        error = f"function_name not found: {function_name}"
                    elif not callable(ns[function_name]):
                        error = f"function_name is not callable: {function_name}"
                    else:
                        fn = ns[function_name]
                        for args in cases:
                            try:
                                ret = fn(*args)
                            except Exception as exc:
                                results.append({"ok": False, "exception": {"type": type(exc).__name__, "message": str(exc)[:200]}})
                            else:
                                enc = encode(ret)
                                if enc is None:
                                    error = f"unsupported return value type: {type(ret).__name__}"
                                    break
                                results.append({"ok": True, "result": enc})
                except Exception as exc:
                    error = "".join(traceback.format_exception_only(type(exc), exc)).strip()[:1000]
                payload = {"error": error, "results": results}
                body = f"\n{start}\n{json.dumps(payload)}\n{end}\n".encode("utf-8")
                with os.fdopen(out_fd, "wb") as out:
                    out.write(body)
                    out.flush()

            run()
        """)
        + "\n"
    )

    @staticmethod
    def _fail(status: RunPython.Status, reason: str) -> dict[str, Any]:
        return {"status": status, "execution_mode": "bwrap", "results": [], "reason": reason}

    @staticmethod
    def _encode_value(value: Any, depth: int = 0) -> dict[str, Any] | None:
        if depth > 64:
            return None
        match value:
            case None:
                return {"t": "none"}
            case bool() | int() | str() if type(value) in (bool, int, str):
                return {"t": type(value).__name__, "v": value}
            case Fraction() if type(value) is Fraction:
                return {"t": "rat", "n": value.numerator, "d": value.denominator}
            case float() if type(value) is float:
                return {"t": "float", "v": str(value) if not math.isfinite(value) else value}
            case list() | tuple() if type(value) in (list, tuple):
                items = [EvalPython._encode_value(item, depth + 1) for item in value]
                return {"t": type(value).__name__, "v": items} if all(item is not None for item in items) else None
            case dict() if type(value) is dict:
                if not all(type(k) is str for k in value):
                    return None
                pairs = [[k, EvalPython._encode_value(v, depth + 1)] for k, v in value.items()]
                return {"t": "dict", "v": pairs} if all(pair[1] is not None for pair in pairs) else None
            case _:
                return None

    @staticmethod
    def _encode_cases(cases: Sequence[tuple[Any, ...]]) -> list[list[dict[str, Any]]] | None:
        if isinstance(cases, (str, bytes)) or not isinstance(cases, Sequence):
            return None
        encoded: list[list[dict[str, Any]]] = []
        for case in cases:
            if not isinstance(case, (tuple, list)):
                return None
            row = [EvalPython._encode_value(arg) for arg in case]
            if any(item is None for item in row):
                return None
            encoded.append([item for item in row if item is not None])
        return encoded

    @staticmethod
    def _decode_seq(kind: str, raw: Any, depth: int) -> tuple[bool, Any]:
        if not isinstance(raw, list):
            return False, None
        decoded = [EvalPython._decode_value(item, depth + 1) for item in raw]
        if not all(ok for ok, _ in decoded):
            return False, None
        vals = [val for _, val in decoded]
        return True, vals if kind == "list" else tuple(vals)

    @staticmethod
    def _decode_dict(raw: Any, depth: int) -> tuple[bool, Any]:
        if not isinstance(raw, list):
            return False, None
        out: dict[str, Any] = {}
        for pair in raw:
            if not isinstance(pair, list) or len(pair) != 2 or type(pair[0]) is not str or pair[0] in out:
                return False, None
            ok, val = EvalPython._decode_value(pair[1], depth + 1)
            if not ok:
                return False, None
            out[pair[0]] = val
        return True, out

    @staticmethod
    def _decode_value(tag: Any, depth: int = 0) -> tuple[bool, Any]:
        if depth > 64 or type(tag) is not dict or "t" not in tag:
            return False, None
        match tag["t"]:
            case "none" if set(tag) == {"t"}:
                return True, None
            case "bool" if set(tag) == {"t", "v"} and type(tag["v"]) is bool:
                return True, tag["v"]
            case "int" if set(tag) == {"t", "v"} and type(tag["v"]) is int:
                return True, tag["v"]
            case "str" if set(tag) == {"t", "v"} and type(tag["v"]) is str:
                return True, tag["v"]
            case "rat" if set(tag) == {"t", "n", "d"} and type(tag["n"]) is int and type(tag["d"]) is int and tag["d"] != 0:
                return True, Fraction(tag["n"], tag["d"])
            case "float" if set(tag) == {"t", "v"} and (tag["v"] in ("nan", "inf", "-inf") or type(tag["v"]) in (int, float)):
                return True, float(tag["v"])
            case ("list" | "tuple") as kind if set(tag) == {"t", "v"}:
                return EvalPython._decode_seq(kind, tag["v"], depth)
            case "dict" if set(tag) == {"t", "v"}:
                return EvalPython._decode_dict(tag["v"], depth)
            case _:
                return False, None

    @staticmethod
    def _encode_one(value: Any) -> dict[str, Any] | None:
        return EvalPython._encode_value(value)

    @staticmethod
    def _decode_one(tag: Any) -> tuple[bool, Any]:
        return EvalPython._decode_value(tag)

    type Encoded = Annotated[dict[str, Any] | None, BeforeValidator(_encode_one)]
    type Decoded = Annotated[tuple[bool, Any], BeforeValidator(_decode_one)]

    @staticmethod
    def _extract_payload(out: bytes, markers: tuple[str, str]) -> tuple[dict[str, Any] | None, str | None]:
        start, end = f"\n{markers[0]}\n".encode(), f"\n{markers[1]}\n".encode()
        if out.count(start) != 1 or out.count(end) != 1 or out.index(start) > out.index(end):
            return None, "malformed sandboxed Python output"
        try:
            payload = json.loads(out.partition(start)[2].partition(end)[0].decode("utf-8"))
        except ValueError:
            return None, "invalid sandboxed Python JSON output"
        if not isinstance(payload, dict):
            return None, "invalid sandboxed Python payload"
        return payload, None

    @staticmethod
    def _decode_case(item: Any) -> tuple[dict[str, Any] | None, str | None]:
        if not isinstance(item, dict) or type(item.get("ok")) is not bool:
            return None, "malformed sandboxed Python case result"
        if item["ok"]:
            ok_val, val = EvalPython._decode_value(item.get("result"))
            if not ok_val:
                return None, "unsupported return value type from sandboxed Python"
            return {"ok": True, "value": val}, None
        exc = item.get("exception")
        if not isinstance(exc, dict) or type(exc.get("type")) is not str:
            return None, "malformed sandboxed Python exception"
        return {"ok": False, "exception": {"type": exc["type"], "message": str(exc.get("message", ""))[:200]}}, None

    @staticmethod
    def _decode_results(raw_results: Any, count: int) -> tuple[list[dict[str, Any]] | None, str | None]:
        if not isinstance(raw_results, list) or len(raw_results) != count:
            return None, "sandboxed Python result count mismatch"
        parsed: list[dict[str, Any]] = []
        for item in raw_results:
            decoded, err = EvalPython._decode_case(item)
            if err is not None or decoded is None:
                return None, err or "malformed sandboxed Python case result"
            parsed.append(decoded)
        return parsed, None

    @staticmethod
    def _finalize(code: int | None, out: bytes, cwd: Path, meta: tuple[str, str, int, float]) -> dict[str, Any]:
        start, end, count, timeout = meta
        if code is None:
            return EvalPython._fail("timeout", f"python evaluation timed out after {timeout}s")
        diagnostics = TypeAdapter(RunPython.Diagnostics).validate_python(out)
        if code in (126, 127) or (code != 0 and diagnostics & {"storage", "launch"}):
            return EvalPython._fail("infra", f"Python runner unavailable (exit {code})")
        if "truncated" in diagnostics:
            return EvalPython._fail("fail", "python output truncated")
        prefix = str(cwd)
        if code != 0:
            text = out.decode(errors="replace").replace(prefix + "/", "").replace(prefix, ".").strip()
            return EvalPython._fail("fail", text[:2000] or f"python evaluation failed (exit {code})")
        payload, p_err = EvalPython._extract_payload(out, (start, end))
        if p_err is not None or payload is None:
            return EvalPython._fail("fail", p_err or "invalid payload")
        if payload.get("error"):
            err_text = str(payload["error"]).replace(prefix + "/", "").replace(prefix, ".")
            return EvalPython._fail("fail", err_text)
        parsed, r_err = EvalPython._decode_results(payload.get("results"), count)
        if r_err is not None or parsed is None:
            return EvalPython._fail("fail", r_err or "invalid results")
        return {"status": "ok", "execution_mode": "bwrap", "results": parsed, "reason": None}

    def __new__(cls, source: str, function_name: str, cases: Sequence[tuple[Any, ...]], timeout: Annotated[float, Field(strict=True, gt=0, le=600)] = _default_timeout) -> dict[str, Any]:
        assert type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0, "timeout must be positive and finite"
        if type(source) is not str or "\0" in source:
            return cls._fail("fail", "source must be a string without NUL bytes")
        if type(function_name) is not str or not function_name.isidentifier():
            return cls._fail("fail", "function_name must be a valid Python identifier")
        encoded = cls._encode_cases(cases)
        if encoded is None:
            return cls._fail("fail", "unsupported argument type for sandboxed Python")
        token = token_hex(16)
        start, end = f"eval_python_start_{token}", f"eval_python_end_{token}"
        try:
            with Sandbox(temporary=True, prefix="eval-python-", uv=True) as sandbox:
                (sandbox.cwd / "entry.py").write_text(source, encoding="utf-8")
                (sandbox.cwd / "cases.json").write_text(json.dumps(encoded), encoding="utf-8")
                code, out = sandbox([*RunPython.UV_RUN, "-", "entry.py", function_name, start, end, "cases.json"], timeout, cls._output_limit, stdin=cls._runner.encode("utf-8"))
                cwd = sandbox.cwd
        except (AssertionError, OSError):
            return cls._fail("infra", "Python runner unavailable")
        return cls._finalize(code, out, cwd, (start, end, len(encoded), timeout))
