import json
import re
from pathlib import Path

import pytest

from tiny_harness.main import ExecutionLoop
from tiny_harness.sandbox import Sandbox


def fail(pattern: str) -> re.Pattern[str]:
    return re.compile(r'\["fail", "' + pattern)


class _Const:
    def __new__(cls) -> None:
        assert False, cls

    cases_dir = Path(__file__).parent / "lean_cases"
    ok = '["ok", ""]'
    cases = (("compile_lean_definitions_valid.lean", "verify_lean_defs", (), ok), ("compile_lean_definitions_reject_theorem.lean", "compile_lean", (), ok), ("compile_lean_definitions_reject_theorem.lean", "verify_lean_defs", (), fail(r".*disallowed declaration kind:.*theorem")), ("compile_lean_definitions_reject_empty.lean", "verify_lean_defs", (), fail(r".*it declares no definitions")), ("compile_lean_definitions_reject_class.lean", "verify_lean_defs", (), fail(r".*disallowed declaration kind: class")), ("compile_lean_definitions_reject_sorry.lean", "verify_lean_defs", (), fail(r".*artifact uses sorry")), ("compile_lean_definitions_reject_eval.lean", "compile_lean", (), r'["ok", "6\n"]'), ("compile_lean_definitions_reject_eval.lean", "verify_lean_defs", (), fail(r".*disallowed command:")), ("compile_lean_definitions_reject_import.lean", "compile_lean", (), ok), ("compile_lean_definitions_reject_import.lean", "verify_lean_defs", (), fail(r".*import and module headers are not allowed")), ("compile_lean_definitions_reject_modifier.lean", "verify_lean_defs", (), fail(r".*disallowed modifier:")), ("compile_lean_eval.lean", "compile_lean", (), r'["ok", "120\n[2, 4, 6]\n"]'), ("compile_lean_eval.lean", "eval_lean", ("fact 6",), '["ok", "720"]'), ("compile_lean_proof_error.lean", "compile_lean", (), fail(r".*Type mismatch")), ("compile_lean_proof_sorry.lean", "compile_lean", (), fail(r".*declaration uses [`\x27]sorry[`\x27]")), ("compile_lean_proof_valid.lean", "compile_lean", (), ok), ("compile_velvet_axiom_rejected.lean", "verify_velvet", ("badAbs",), fail(r".*the proof uses axioms #\[cheat")), ("compile_velvet_bool_and_empty_args.lean", "verify_velvet", ("choose",), ok), ("compile_velvet_bool_and_empty_args.lean", "eval_velvet", ("choose", "[true, 10, -3]"), '["ok", "some 10"]'), ("compile_velvet_bool_and_empty_args.lean", "eval_velvet", ("choose", "[false, 10, -3]"), '["ok", "some (-3)"]'), ("compile_velvet_bool_and_empty_args.lean", "eval_velvet", ("choose", "[]"), fail(r".*Type mismatch")), ("compile_velvet_proof_fail.lean", "verify_velvet", ("brokenInc",), fail(r".*Program\.lean:[0-9]+:[0-9]+: error: `finish` failed")), ("compile_velvet_max_of.lean", "verify_velvet", ("maxOf",), ok), ("compile_velvet_max_of.lean", "eval_velvet", ("maxOf", "[3, 7]"), '["ok", "some 7"]'), ("compile_velvet_max_of.lean", "eval_velvet", ("maxOf", "[-5, -12]"), '["ok", "some (-5)"]'), ("compile_velvet_missing_proof.lean", "verify_velvet", ("idInt",), '["fail", "no verified theorem idInt.spec"]'), ("compile_velvet_missing_proof.lean", "verify_velvet", ("missingMethod",), '["fail", "no verified theorem missingMethod.spec"]'), ("compile_velvet_namespace.lean", "eval_velvet", ("MathOps.absVal", "[-9]"), '["ok", "some 9"]'), ("compile_velvet_namespace.lean", "eval_velvet", ("bad method", "[]"), '["fail", "evaluation requires a qualified Lean identifier"]'), ("compile_velvet_nullary_args.lean", "verify_velvet", ("answer",), ok), ("compile_velvet_nullary_args.lean", "eval_velvet", ("answer", "[]"), '["ok", "some 42"]'), ("compile_velvet_requires.lean", "eval_velvet", ("positiveDouble", "[6]"), '["ok", "some 12"]'), ("compile_velvet_requires.lean", "eval_velvet", ("positiveDouble", "[0]"), fail(r".*input does not meet the requires clauses of positiveDouble")), ("compile_velvet_requires.lean", "eval_velvet", ("positiveDouble", "[-4]"), fail(r".*input does not meet the requires clauses of positiveDouble")), ("compile_velvet_sorry.lean", "verify_velvet", ("cheated",), fail(r".*declaration uses [`\x27]sorry[`\x27]")))


def run_tool(tool: str, name: str, *args: str) -> str:
    text = (_Const.cases_dir / name).read_text()
    params: dict[str, object]
    if tool in ("compile_lean", "verify_lean_defs", "compile_velvet"):
        params = {"source": text}
    elif tool == "eval_lean":
        (expression,) = args
        params = {"source": text, "expression": expression}
    else:
        assert tool in ("verify_velvet", "eval_velvet"), tool
        method, *inputs = args
        params = {"source": text, "method": method}
        if inputs:
            (values,) = inputs
            params["args"] = json.loads(values)
    with Sandbox(temporary=True) as sandbox:
        sandbox(name, content=text)
        (step,) = ExecutionLoop(None, [(tool, params)], sandbox)
        assert sandbox(name) == text
    return step.outputs[0]


@pytest.mark.usefixtures("tmp_cwd")
@pytest.mark.parametrize(("name", "tool", "args", "expected"), _Const.cases, ids=[" ".join((Path(case[0]).stem, case[1], *case[2])) for case in _Const.cases])
def test_lean_tool(name: str, tool: str, args: tuple[str, ...], expected: str | re.Pattern[str]) -> None:
    output = run_tool(tool, name, *args)
    if isinstance(expected, str):
        assert output == expected
    else:
        assert expected.search(output), output
