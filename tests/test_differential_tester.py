import json
from collections.abc import Callable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from hypothesis import strategies as st

from tiny_harness.main import ExecutionLoop
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.differential_tester import DifferentialTester
from tiny_harness.tools.run_python import EvalPython
from tiny_harness.tools.tool import discover_tools


class Src:
    IDENTITY = "def solve(x: int) -> int:\n    return x\n"
    STEP = "def solve(x: int) -> int:\n    return x + (1 if x >= 50 else 0)\n"
    DIV = "def solve(x: int) -> int:\n    return 1 // x\n"

    def __new__(cls) -> None:
        pass


def _outcome(fn: Callable[..., Any], args: tuple[Any, ...]) -> dict[str, Any]:
    try:
        return {"ok": True, "value": fn(*args)}
    except Exception as exc:
        return {"ok": False, "exception": {"type": type(exc).__name__, "message": str(exc)}}


def _fake_eval(source: str, function_name: str, cases: Sequence[tuple[Any, ...]], timeout: float = 10.0) -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    exec(source, namespace)
    results = [_outcome(namespace[function_name], args) for args in cases]
    return {"status": "ok", "execution_mode": "bwrap", "results": results, "reason": None}


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Mock:
    mock = Mock(side_effect=_fake_eval)
    monkeypatch.setattr("tiny_harness.tools.differential_tester.EvalPython", mock)
    return mock


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> Mock:
    mock = Mock(wraps=EvalPython)
    monkeypatch.setattr("tiny_harness.tools.differential_tester.EvalPython", mock)
    return mock


def _returning(expression: str) -> str:
    return f"from fractions import Fraction\n\n\ndef solve(x):\n    return {expression}\n"


def _replay(*rows: list[Any]) -> dict[str, Any]:
    return {"examples": list(rows), "max_examples": 0}


def _cases(fake: Mock, source: str, options: dict[str, Any]) -> list[tuple[Any, ...]]:
    fake.reset_mock()
    DifferentialTester(source, source, options=options)
    return fake.call_args_list[0].args[2]


def test_schema_and_discovery() -> None:
    params = DifferentialTester.spec["function"]["parameters"]
    assert DifferentialTester.name == "differential_tester" and DifferentialTester in discover_tools()
    assert list(params["properties"]) == ["original", "candidate", "function_name", "options"]
    assert set(params["required"]) == {"original", "candidate"} and params["properties"]["function_name"]["default"] == "solve"


def test_dispatch_runs_real_sandbox_in_two_batched_calls(tmp_path: Path, spy: Mock) -> None:
    candidate = "def solve(x: int) -> int:\n    return x + 0\n"
    calls = [("differential_tester", {"original": Src.IDENTITY, "candidate": candidate, "options": {"max_examples": 5}})]
    (step,) = ExecutionLoop(None, calls, Sandbox(tmp_path), tools=[DifferentialTester])
    report = json.loads(step.outputs[0])
    assert report["status"] == "agree" and report["seed"] == 0 and report["counterexample"] is None
    assert report["counts"]["evaluated"] == report["counts"]["agreed"] > 0 and report["counts"]["mismatched"] == 0 and spy.call_count == 2


def test_json_cannot_supply_trusted_strategies(tmp_path: Path) -> None:
    options = {"strategies": {"x": 1}}
    calls = [("differential_tester", {"original": Src.IDENTITY, "candidate": Src.IDENTITY, "options": options})]
    (step,) = ExecutionLoop(None, calls, Sandbox(tmp_path), tools=[DifferentialTester])
    assert step.outputs[0].startswith("error:") and "strategies" in step.outputs[0]


def test_equal_functions_agree_with_default_seed(fake: Mock) -> None:
    report = DifferentialTester(Src.IDENTITY, "def solve(x: int) -> int:\n    return x * 1\n")
    assert report["status"] == "agree" and report["seed"] == 0 and fake.call_count == 2
    assert report["counts"]["evaluated"] == report["counts"]["agreed"] > 1 and report["counts"]["mismatched"] == 0 and report["counts"]["both_raised"] == 0


def test_seed_controls_generated_cases(fake: Mock) -> None:
    first = _cases(fake, Src.IDENTITY, {"seed": 1})
    assert first == _cases(fake, Src.IDENTITY, {"seed": 1}) and first != _cases(fake, Src.IDENTITY, {"seed": 2})
    assert DifferentialTester(Src.IDENTITY, Src.IDENTITY, options={"seed": 7})["seed"] == 7


def test_generated_failure_is_shrunk_and_replayed_fresh(fake: Mock) -> None:
    report = DifferentialTester(Src.IDENTITY, Src.STEP, options={"max_examples": 200, "max_shrinks": 200})
    example = report["counterexample"]
    assert report["status"] == "mismatch" and example["args"] == [50] and example["shrunk"] is True and example["differing"] == "value"
    assert example["original"] == {"ok": True, "value": 50} and example["candidate"] == {"ok": True, "value": 51}
    assert example["replay"] == {"encoded_examples": [[{"t": "int", "v": 50}]], "max_examples": 0}
    calls = fake.call_args_list
    probes = {call.args[2][0] for call in calls[2:-2]}
    assert all(len(call.args[2]) == 1 for call in calls[2:]) and not probes & set(calls[0].args[2])
    fake.reset_mock()
    again = DifferentialTester(Src.IDENTITY, Src.STEP, options=example["replay"])
    assert again["status"] == "mismatch" and again["counterexample"]["args"] == [50] and again["counterexample"]["shrunk"] is False
    assert fake.call_count == 4 and again["counts"] == {"evaluated": 1, "agreed": 0, "both_raised": 0, "mismatched": 1}


def test_zero_shrink_budget_only_replays_the_first_failure(fake: Mock) -> None:
    report = DifferentialTester(Src.IDENTITY, Src.STEP, options={"max_examples": 200, "max_shrinks": 0})
    assert report["status"] == "mismatch" and report["counterexample"]["shrunk"] is False and fake.call_count == 4


def test_real_sandbox_shrinks_and_confirms(spy: Mock) -> None:
    report = DifferentialTester(Src.IDENTITY, "def solve(x: int) -> int:\n    return x + 1\n", options={"max_examples": 5, "max_shrinks": 5})
    assert report["status"] == "mismatch" and report["counterexample"]["args"] == [0] and report["counterexample"]["shrunk"] is True
    assert report["counterexample"]["candidate"] == {"ok": True, "value": 1} and spy.call_args_list[-1].args[2] == [(0,)]


def test_exceptions_compare_by_type_and_never_pass_alone(fake: Mock) -> None:
    both = DifferentialTester(Src.DIV, Src.DIV, options=_replay([0], [1]))
    assert both["status"] == "agree" and both["counts"] == {"evaluated": 2, "agreed": 1, "both_raised": 1, "mismatched": 0}
    only_raised = DifferentialTester(Src.DIV, Src.DIV, options=_replay([0]))
    assert only_raised["status"] == "inconclusive" and only_raised["counts"] == {"evaluated": 1, "agreed": 0, "both_raised": 1, "mismatched": 0} and only_raised["counterexample"] is None
    kinds = DifferentialTester(Src.DIV, "def solve(x: int) -> int:\n    return [][0]\n", options=_replay([0]))
    assert kinds["status"] == "mismatch" and kinds["counterexample"]["differing"] == "exception.type"
    raised = DifferentialTester(Src.DIV, "def solve(x: int) -> int:\n    return 0\n", options=_replay([0]))
    assert raised["status"] == "mismatch" and raised["counterexample"]["differing"] == "ok"
    assert raised["counterexample"]["original"]["exception"]["type"] == "ZeroDivisionError"


@pytest.mark.parametrize("left, right, differs", [("True", "1", True), ("[1, [True]]", "[1, [1]]", True), ("(1, 2)", "[1, 2]", True), ("0.0", "-0.0", True), ("[1]", "[1, 2]", True), ("1", "1.0", True), ("Fraction(1, 2)", "0.5", True), ("float('nan')", "float('nan')", False), ("-0.0", "-0.0", False), ("(1, [2.5, None], 'a')", "(1, [2.5, None], 'a')", False), ("Fraction(1, 3)", "Fraction(2, 6)", False), ("{'a': 1, 'b': 2}", "{'b': 2, 'a': 1}", False), ("[{'a': 1, 'b': {'x': 1, 'y': 2}}]", "[{'b': {'y': 2, 'x': 1}, 'a': 1}]", False), ("{'a': True}", "{'a': 1}", True), ("{'a': 0.0}", "{'a': -0.0}", True), ("{'a': float('nan')}", "{'a': float('nan')}", False), ("{'a': (1, 2)}", "{'a': [1, 2]}", True)])
def test_comparison_is_type_aware(fake: Mock, left: str, right: str, differs: bool) -> None:
    report = DifferentialTester(_returning(left), _returning(right), options=_replay([0]))
    assert report["status"] == ("mismatch" if differs else "agree")
    assert (report["counterexample"]["differing"] == "value") if differs else (report["counterexample"] is None)


@pytest.mark.parametrize("original", ["def solve(:\n", "x = 1\n", "async def solve(x: int):\n    return x\n", "def solve(*args):\n    return 0\n", "def solve(x: set):\n    return x\n", "def solve(x: bytes):\n    return x\n", "def solve(x: dict[int, str]):\n    return x\n", "def solve(x: CustomType):\n    return x\n", 'def solve(x: "str"):\n    return x\n', "def solve(x: Union[int, str]):\n    return x\n", "def solve(x: list[list[list[list[int]]]]):\n    return x\n"])
def test_unusable_reference_is_inconclusive_without_running(fake: Mock, original: str) -> None:
    report = DifferentialTester(original, Src.IDENTITY)
    assert report["status"] == "inconclusive" and report["reason"] and report["counterexample"] is None
    fake.assert_not_called()


def test_unannotated_reference_can_still_replay(fake: Mock) -> None:
    source = "def solve(x):\n    return x\n"
    assert DifferentialTester(source, source, options=_replay([1]))["status"] == "agree"


@pytest.mark.parametrize("options", [{"max_examples": 501}, {"seed": -1}, {"timeout": 0}, {"max_shrinks": 201}, {"bogus": 1}, {"params": {"x": {"type": "int"}}}, {"strategies": {"x": "no"}}, {"strategies": {"y": st.integers()}}, {"examples": [[1, 2]]}, {"examples": [1]}, {"examples": [[1]], "encoded_examples": [[{"t": "int", "v": 1}]]}, {"encoded_examples": [[{"t": "int", "v": 1}, {"t": "int", "v": 2}]]}, {"encoded_examples": [1]}])
def test_invalid_options_are_rejected_before_running(fake: Mock, options: dict[str, Any]) -> None:
    with pytest.raises(AssertionError):
        DifferentialTester(Src.IDENTITY, Src.IDENTITY, options=options)
    fake.assert_not_called()


@pytest.mark.parametrize("options", [_replay([{1: "bad"}]), _replay([{1, 2}]), {"encoded_examples": [[{"t": "rat", "n": 1, "d": 0}]], "max_examples": 0}, {"encoded_examples": [[{"t": "dict", "v": [["a", {"t": "int", "v": 1}], ["a", {"t": "int", "v": 2}]]}]], "max_examples": 0}, {"encoded_examples": [[{"t": "none", "extra": 1}]], "max_examples": 0}])
def test_unsupported_example_value_is_inconclusive(fake: Mock, options: dict[str, Any]) -> None:
    report = DifferentialTester(Src.IDENTITY, Src.IDENTITY, options=options)
    assert report["status"] == "inconclusive" and "unsupported" in report["reason"]
    fake.assert_not_called()


def test_strategies_and_annotations_build_expected_values(fake: Mock) -> None:
    plain = "def solve(x):\n    return x\n"
    assert _cases(fake, plain, {"strategies": {"x": st.just(3)}}) == [(3,)]
    assert _cases(fake, plain, {"strategies": {"x": st.sampled_from([(1, 2)])}}) == [((1, 2),)]
    assert _cases(fake, plain, {"strategies": {"x": st.just(Fraction(1, 3))}}) == [(Fraction(1, 3),)]
    flags = _cases(fake, plain, {"strategies": {"x": st.lists(st.booleans(), max_size=3)}})
    assert flags and all(type(case[0]) is list and len(case[0]) <= 3 and all(type(flag) is bool for flag in case[0]) for case in flags)
    annotated = "from fractions import Fraction\nfrom typing import Optional\n\n\ndef solve(a: list[int], b: tuple[int, ...], c: int | None, d: Optional[str], e: tuple[bool, float], f: Fraction):\n    return 0\n"
    rows = _cases(fake, annotated, {})
    assert rows
    for a, b, c, d, e, f in rows:
        assert type(a) is list and all(type(i) is int for i in a) and type(b) is tuple
        assert (c is None or type(c) is int) and (d is None or type(d) is str)
        assert type(e) is tuple and len(e) == 2 and type(e[0]) is bool and type(e[1]) is float and type(f) is Fraction


@pytest.mark.parametrize("source", ["def solve(x):\n    return x\n", "from typing import Any\n\n\ndef solve(x: Any):\n    return x\n", "import typing\n\n\ndef solve(x: typing.Any):\n    return x\n", "def solve(x: object):\n    return x\n"])
def test_recursive_fuzzer_for_unannotated_any_and_object(fake: Mock, source: str) -> None:
    first = _cases(fake, source, {"max_examples": 60, "seed": 0})
    assert first == _cases(fake, source, {"max_examples": 60, "seed": 0}) and first != _cases(fake, source, {"max_examples": 60, "seed": 1})
    kinds = {type(case[0]) for case in first}
    assert kinds & {list, tuple, dict} and kinds & {int, float, str, bool, type(None)}
    assert all(all(type(k) is str for k in case[0]) for case in first if type(case[0]) is dict)
    report = DifferentialTester(source, source, options={"max_examples": 40})
    assert report["status"] == "agree" and report["counts"]["agreed"] == report["counts"]["evaluated"] > 10


def test_typed_and_bare_container_annotations(fake: Mock) -> None:
    annotated = "def solve(a: dict, b: dict[str, int], c: dict[str, list[dict[str, bool]]], d: list, e: tuple):\n    return 0\n"
    rows = _cases(fake, annotated, {"max_examples": 30})
    assert rows
    for a, b, c, d, e in rows:
        assert type(a) is dict and all(type(k) is str for k in a)
        assert type(b) is dict and all(type(k) is str and type(v) is int for k, v in b.items())
        assert type(c) is dict and all(type(k) is str and type(xs) is list and all(type(m) is dict and all(type(mk) is str and type(mv) is bool for mk, mv in m.items()) for m in xs) for k, xs in c.items())
        assert type(d) is list and type(e) is tuple


def test_fuzzer_mixed_successful_and_raised_and_replay_mismatch(fake: Mock) -> None:
    mixed = DifferentialTester("def solve(x):\n    return x + 1\n", "def solve(x):\n    return 1 + x\n", options={"max_examples": 60})
    assert mixed["status"] == "agree" and mixed["counts"]["agreed"] > 0 and mixed["counts"]["both_raised"] > 0
    assert mixed["counts"]["agreed"] + mixed["counts"]["both_raised"] == mixed["counts"]["evaluated"] and mixed["counts"]["mismatched"] == 0
    always = DifferentialTester("def solve(x):\n    return x.missing_attr\n", "def solve(x):\n    return x.missing_attr\n", options={"max_examples": 20})
    assert always["status"] == "inconclusive" and always["counts"]["agreed"] == 0 and always["counts"]["both_raised"] == always["counts"]["evaluated"] > 0
    orig = "def solve(x):\n    return len(x) if isinstance(x, dict) else 0\n"
    cand = "def solve(x):\n    return len(x) + 1 if isinstance(x, dict) and len(x) > 0 else 0\n"
    found = DifferentialTester(orig, cand, options={"max_examples": 80, "max_shrinks": 50})
    assert found["status"] == "mismatch" and found["counterexample"]["differing"] == "value" and json.dumps(found, allow_nan=False)
    assert "encoded_examples" in found["counterexample"]["replay"]
    replayed = DifferentialTester(orig, cand, options=found["counterexample"]["replay"])
    assert replayed["status"] == "mismatch" and replayed["counts"] == {"evaluated": 1, "agreed": 0, "both_raised": 0, "mismatched": 1}
    assert replayed["counterexample"]["args"] == found["counterexample"]["args"]


def test_state_leak_between_batched_cases_is_not_reported_as_mismatch(fake: Mock) -> None:
    stateful = "calls = []\n\n\ndef solve(x):\n    calls.append(x)\n    return x if len(calls) == 1 else x + 1\n"
    report = DifferentialTester("def solve(x):\n    return x\n", stateful, options=_replay([1], [2]))
    assert report["status"] == "inconclusive" and "replayed alone" in report["reason"] and report["counterexample"] is None
    assert report["counts"]["mismatched"] == 1


def test_real_sandbox_codec_round_trip_and_signed_zero(spy: Mock) -> None:
    original = "def solve(a, b, c, d, e):\n    return [a, b, c, d, e]\n"
    candidate = "def solve(a, b, c, d, e):\n    return [a, b, c, 0.0, e]\n"
    row = [{"t": "tuple", "v": [{"t": "int", "v": 1}, {"t": "bool", "v": True}]}, {"t": "rat", "n": 1, "d": 3}, {"t": "float", "v": "nan"}, {"t": "float", "v": -0.0}, {"t": "dict", "v": [["t", {"t": "str", "v": "none"}]]}]
    opts = {"encoded_examples": [row], "max_examples": 0}
    agree = DifferentialTester(original, original, options=opts)
    assert agree["status"] == "agree" and agree["counts"] == {"evaluated": 1, "agreed": 1, "both_raised": 0, "mismatched": 0} and spy.call_count == 2
    report = DifferentialTester(original, candidate, options=opts)
    assert report["status"] == "mismatch" and report["counterexample"]["differing"] == "value" and json.dumps(report, allow_nan=False)
    replayed = DifferentialTester(original, candidate, options=report["counterexample"]["replay"])
    assert replayed["status"] == "mismatch" and replayed["counterexample"]["args"] == report["counterexample"]["args"]


def test_real_sandbox_raw_dicts_tag_collision_order_and_equality(spy: Mock) -> None:
    literal_tag = "def solve(d):\n    return type(d) is dict and d == {'t': 'none'}\n"
    assert DifferentialTester(literal_tag, "def solve(d):\n    return True\n", options=_replay([{"t": "none"}]))["status"] == "agree"
    literal_sentinel = "def solve(d):\n    return type(d) is dict and d == {'__eval_python__': {'t': 'none'}}\n"
    assert DifferentialTester(literal_sentinel, "def solve(d):\n    return True\n", options=_replay([{"__eval_python__": {"t": "none"}}]))["status"] == "agree"
    order_orig = "def solve(d):\n    return list(d.keys())\n"
    order_cand = "def solve(d):\n    return sorted(d.keys())\n"
    mismatch = DifferentialTester(order_orig, order_cand, options=_replay([{"b": 1, "a": 2}]))
    assert mismatch["status"] == "mismatch" and mismatch["counterexample"]["differing"] == "value"
    assert DifferentialTester(order_orig, order_cand, options=mismatch["counterexample"]["replay"])["status"] == "mismatch"
    assert DifferentialTester("def solve(x):\n    return {'a': 1, 'b': 2}\n", "def solve(x):\n    return {'b': 2, 'a': 1}\n", options=_replay([0]))["status"] == "agree"
    assert spy.call_count > 0


@pytest.mark.parametrize("candidate, timeout", [("def solve(x: int):\n    return {x}\n", 10.0), ("def solve(x: int):\n    return {1: x}\n", 10.0), ("y = 1\n", 10.0), ("def solve(x: int):\n    while True:\n        pass\n", 3.0)])
def test_real_candidate_problems_are_inconclusive(candidate: str, timeout: float) -> None:
    report = DifferentialTester(Src.IDENTITY, candidate, options={**_replay([1]), "timeout": timeout})
    assert report["status"] == "inconclusive" and report["reason"].startswith("candidate:") and report["counterexample"] is None


def test_sandbox_failure_is_infra_without_private_details(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Sandbox, "_execute", Mock(side_effect=AssertionError("private")))
    report = DifferentialTester(Src.IDENTITY, Src.IDENTITY, options=_replay([1]))
    assert report["status"] == "infra" and "private" not in report["reason"] and report["counterexample"] is None
