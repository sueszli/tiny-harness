import ast
import json
import math
from collections.abc import Callable
from fractions import Fraction
from functools import cache
from itertools import count
from random import Random
from typing import Any, ClassVar

from hypothesis import HealthCheck, Phase, find, settings
from hypothesis import strategies as st
from hypothesis.errors import HypothesisException, NoSuchExample
from more_itertools import chunked

from tiny_harness.tools.run_python import EvalPython
from tiny_harness.tools.tool import Tool


class DifferentialTester(Tool):
    type Case = tuple[Any, ...]
    type Context = tuple[str, str, str, float]
    type Strategy = st.SearchStrategy[Any]
    type Row = tuple[Case, dict[str, Any], dict[str, Any], list[str]]
    type Plan = tuple[list[Case], Strategy | None, set[str]]

    _description = 'Differentially test a candidate Python function against an original in the offline sandbox with Hypothesis, no LLM. Both sources must define function_name taking positional arguments and be deterministic and pure. Argument strategies come from the original\'s simple annotations (int, bool, str, float, None, Fraction, list[T], tuple[...], unions, Optional) or options.params. options (all optional): max_examples 0-500 (default 50), seed (default 0), timeout seconds per sandbox call (default 10), max_shrinks 0-200 (default 25), examples (list of argument lists, run first; use max_examples 0 to only replay them), params (parameter name -> spec {type: int|float|bool|none|str|fraction|list|tuple|one_of|sampled_from, min, max, allow_special, min_size, max_size, alphabet, items, values, max_denominator}; list takes one items spec, tuple and one_of a list of specs, sampled_from a values list). Tagged values: {"t": "tuple", "v": [...]}, {"t": "rat", "n": 1, "d": 3}, {"t": "float", "v": "nan"|"inf"|"-inf"}. Returns status agree|mismatch|inconclusive|infra, reason, seed, counts and counterexample (args, original, candidate, differing, shrunk, replay). Pass counterexample.replay as options to replay it.'
    _option_keys = ("max_examples", "seed", "timeout", "max_shrinks", "examples", "params", "strategies")
    _spec_keys = ("type", "min", "max", "allow_special", "min_size", "max_size", "alphabet", "items", "values", "max_denominator")
    _simple: ClassVar[dict[str, st.SearchStrategy[Any]]] = {"int": st.integers(-1000, 1000), "bool": st.booleans(), "str": st.text(max_size=16), "float": st.floats(-1000, 1000, allow_nan=False, allow_infinity=False), "Fraction": st.fractions(-1000, 1000, max_denominator=100)}
    _batch = 100
    _source_limit = 1 << 20
    _key_limit = 1 << 16

    @staticmethod
    def _supported(value: Any, depth: int = 0) -> bool:
        match value:
            case list() | tuple() if type(value) in (list, tuple):
                return depth < 8 and all(DifferentialTester._supported(item, depth + 1) for item in value)
            case _:
                return value is None or type(value) in (bool, int, str, float, Fraction)

    @staticmethod
    def _encode(value: Any) -> Any:
        match value:
            case float() if not math.isfinite(value):
                return {"t": "float", "v": str(value)}
            case tuple():
                return {"t": "tuple", "v": [DifferentialTester._encode(item) for item in value]}
            case list():
                return [DifferentialTester._encode(item) for item in value]
            case Fraction():
                return {"t": "rat", "n": value.numerator, "d": value.denominator}
            case _:
                return value

    @staticmethod
    def _decode(tag: Any, depth: int = 0) -> Any:
        match tag:
            case _ if depth > 8:
                return object()
            case list():
                return [DifferentialTester._decode(item, depth + 1) for item in tag]
            case {"t": "tuple", "v": list() as items}:
                return tuple(DifferentialTester._decode(item, depth + 1) for item in items)
            case {"t": "rat", "n": int() as n, "d": int() as d} if type(n) is int and type(d) is int and d != 0:
                return Fraction(n, d)
            case {"t": "float", "v": "nan" | "inf" | "-inf" as special}:
                return float(special)
            case _:
                return tag

    @staticmethod
    def _key(case: Case) -> str:
        return json.dumps([DifferentialTester._encode(arg) for arg in case], sort_keys=True)

    @staticmethod
    def _diff(left: Any, right: Any, path: str = "value") -> list[str]:
        if type(left) is not type(right):
            return [f"{path} ({type(left).__name__} vs {type(right).__name__})"]
        match left:
            case list() | tuple():
                if len(left) != len(right):
                    return [f"{path} (length {len(left)} vs {len(right)})"]
                return [found for i, (a, b) in enumerate(zip(left, right)) for found in DifferentialTester._diff(a, b, f"{path}[{i}]")]
            case float():
                same = (left == right and math.copysign(1.0, left) == math.copysign(1.0, right)) or (left != left and right != right)
                return [] if same else [path]
            case _:
                return [] if left == right else [path]

    @staticmethod
    def _outcome_diff(original: dict[str, Any], candidate: dict[str, Any]) -> list[str]:
        if original["ok"] != candidate["ok"]:
            return ["ok"]
        if not original["ok"]:
            return [] if original["exception"]["type"] == candidate["exception"]["type"] else ["exception.type"]
        return DifferentialTester._diff(original["value"], candidate["value"])[:8]

    @staticmethod
    def _show(outcome: dict[str, Any]) -> dict[str, Any]:
        if outcome["ok"]:
            return {"ok": True, "value": DifferentialTester._encode(outcome["value"])}
        return outcome

    @staticmethod
    def _level(status: str) -> str:
        return "infra" if status == "infra" else "inconclusive"

    @staticmethod
    def _report(status: str, reason: str | None, info: dict[str, Any]) -> dict[str, Any]:
        return {"status": status, "reason": reason, "seed": None, "counts": None, "counterexample": None} | info

    @staticmethod
    def _counts(rows: list[Row], explicit: set[str]) -> dict[str, int]:
        return {"evaluated": len(rows), "examples": sum(DifferentialTester._key(row[0]) in explicit for row in rows), "agreed": sum(bool(row[1]["ok"]) and not row[3] for row in rows), "both_raised": sum(not row[1]["ok"] and not row[3] for row in rows), "mismatched": sum(bool(row[3]) for row in rows)}

    @staticmethod
    def _number(options: dict[str, Any], key: str, default: int, high: int) -> int:
        value = options.get(key, default)
        assert type(value) is int and 0 <= value <= high, f"{key} must be an integer from 0 to {high}"
        return value

    @staticmethod
    def _options(options: dict[str, Any] | None) -> dict[str, Any]:
        raw: dict[str, Any] = {} if options is None else options
        assert isinstance(raw, dict) and set(raw) <= set(DifferentialTester._option_keys), f"options keys must be among {DifferentialTester._option_keys}"
        timeout = raw.get("timeout", 10.0)
        assert type(timeout) in (int, float) and math.isfinite(timeout) and 0 < timeout <= 600, "timeout must be a number in (0, 600]"
        examples, params, strategies = raw.get("examples", []), raw.get("params", {}), raw.get("strategies", {})
        assert isinstance(examples, list) and len(examples) <= 100 and all(isinstance(row, list) for row in examples), "examples must be at most 100 argument lists"
        assert isinstance(params, dict) and len(params) <= 32, "params must be an object of at most 32 specs"
        assert isinstance(strategies, dict) and all(isinstance(item, st.SearchStrategy) for item in strategies.values()), "strategies must map names to Hypothesis strategies"
        number = DifferentialTester._number
        return {"max_examples": number(raw, "max_examples", 50, 500), "seed": number(raw, "seed", 0, 2**63 - 1), "timeout": timeout, "max_shrinks": number(raw, "max_shrinks", 25, 200), "examples": examples, "params": params, "strategies": strategies}

    @staticmethod
    def _bound(spec: dict[str, Any], key: str, default: int) -> float:
        value = spec.get(key, default)
        assert type(value) in (int, float) and math.isfinite(value) and abs(value) <= 1e18, f"{key} must be a finite number within 1e18"
        return value

    @staticmethod
    def _sizes(spec: dict[str, Any]) -> tuple[int, int]:
        low, high = spec.get("min_size", 0), spec.get("max_size", 8)
        assert type(low) is int and type(high) is int and 0 <= low <= high <= 64, "min_size and max_size must be integers with 0 <= min_size <= max_size <= 64"
        return low, high

    @staticmethod
    def _numeric_spec(kind: str, spec: dict[str, Any]) -> Strategy:
        low, high = DifferentialTester._bound(spec, "min", -1000), DifferentialTester._bound(spec, "max", 1000)
        assert low <= high, "min must not exceed max"
        if kind == "int":
            return st.integers(math.ceil(low), math.floor(high))
        if kind == "fraction":
            denominator = spec.get("max_denominator", 100)
            assert type(denominator) is int and 1 <= denominator <= 1000, "max_denominator must be an integer from 1 to 1000"
            return st.fractions(Fraction(low), Fraction(high), max_denominator=denominator)
        special = spec.get("allow_special", False)
        assert type(special) is bool, "allow_special must be a boolean"
        finite = st.floats(low, high, allow_nan=False, allow_infinity=False)
        return st.one_of(finite, st.sampled_from([math.nan, math.inf, -math.inf, -0.0])) if special else finite

    @staticmethod
    def _text_spec(spec: dict[str, Any]) -> Strategy:
        alphabet = spec.get("alphabet")
        assert alphabet is None or (type(alphabet) is str and 1 <= len(alphabet) <= 256), "alphabet must be a string of 1 to 256 characters"
        low, high = DifferentialTester._sizes(spec)
        return st.text(st.characters(codec="ascii") if alphabet is None else alphabet, min_size=low, max_size=high)

    @staticmethod
    def _group_spec(kind: str, spec: dict[str, Any], depth: int) -> Strategy:
        if kind == "list":
            low, high = DifferentialTester._sizes(spec)
            return st.lists(DifferentialTester._spec(spec.get("items"), depth + 1), min_size=low, max_size=high)
        items = spec.get("items")
        assert isinstance(items, list) and len(items) <= 8 and (kind == "tuple" or items), "items must list at most 8 specs (at least 1 for one_of)"
        children = [DifferentialTester._spec(item, depth + 1) for item in items]
        return st.tuples(*children) if kind == "tuple" else st.one_of(*children)

    @staticmethod
    def _sampled_spec(spec: dict[str, Any]) -> Strategy:
        values = spec.get("values")
        assert isinstance(values, list) and 1 <= len(values) <= 100, "values must list 1 to 100 values"
        decoded = [DifferentialTester._decode(value) for value in values]
        assert all(DifferentialTester._supported(value) for value in decoded), "values contain an unsupported value"
        return st.sampled_from(decoded)

    @staticmethod
    def _spec(spec: Any, depth: int = 0) -> Strategy:
        assert isinstance(spec, dict) and depth <= 3, "spec must be an object nested at most 3 levels"
        unknown = set(spec) - set(DifferentialTester._spec_keys)
        assert not unknown, f"unknown spec keys: {sorted(unknown)}"
        kind = spec.get("type")
        match kind:
            case "bool":
                return st.booleans()
            case "none":
                return st.none()
            case "int" | "float" | "fraction":
                return DifferentialTester._numeric_spec(kind, spec)
            case "str":
                return DifferentialTester._text_spec(spec)
            case "list" | "tuple" | "one_of":
                return DifferentialTester._group_spec(kind, spec, depth)
            case "sampled_from":
                return DifferentialTester._sampled_spec(spec)
            case _:
                assert False, f"unknown spec type {kind!r}"

    @staticmethod
    def _kids(parts: list[ast.expr], depth: int) -> list[Strategy] | None:
        kids = [DifferentialTester._annotated(part, depth + 1) for part in parts]
        return [kid for kid in kids if kid is not None] if all(kid is not None for kid in kids) else None

    @staticmethod
    def _generic(head: str, inner: ast.expr, depth: int) -> Strategy | None:
        parts = list(inner.elts) if isinstance(inner, ast.Tuple) else [inner]
        dots = [isinstance(part, ast.Constant) and part.value is Ellipsis for part in parts]
        kids = DifferentialTester._kids([part for part, dot in zip(parts, dots) if not dot], depth)
        if kids is None:
            return None
        match head:
            case "list" if len(kids) == 1:
                return st.lists(kids[0], max_size=8)
            case "tuple" if any(dots) and len(kids) == 1:
                return st.lists(kids[0], max_size=8).map(tuple)
            case "tuple" if not any(dots):
                return st.tuples(*kids)
            case "Optional" if len(kids) == 1:
                return st.one_of(kids[0], st.none())
            case "Union" if kids:
                return st.one_of(*kids)
            case _:
                return None

    @staticmethod
    def _quoted(text: str, depth: int) -> Strategy | None:
        try:
            return DifferentialTester._annotated(ast.parse(text, mode="eval").body, depth + 1)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return None

    @staticmethod
    def _annotated(node: ast.expr | None, depth: int = 0) -> Strategy | None:
        match node:
            case _ if depth > 3 or node is None:
                return None
            case ast.Constant(value=None):
                return st.none()
            case ast.Constant(value=str() as text):
                return DifferentialTester._quoted(text, depth)
            case ast.Name(id=name):
                return DifferentialTester._simple.get(name)
            case ast.BinOp(left=left, op=ast.BitOr(), right=right):
                kids = DifferentialTester._kids([left, right], depth)
                return None if kids is None else st.one_of(*kids)
            case ast.Subscript(value=ast.Name(id=head), slice=inner):
                return DifferentialTester._generic(head, inner, depth)
            case _:
                return None

    @staticmethod
    def _signature(source: str, name: str) -> list[ast.arg] | str:
        try:
            body = ast.parse(source).body
        except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
            return f"original could not be parsed: {type(exc).__name__}"
        found = [node for node in body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name]
        if not found or not isinstance(found[-1], ast.FunctionDef):
            return f"original has no top-level def {name}"
        spec = found[-1].args
        if spec.vararg or spec.kwarg or spec.kwonlyargs:
            return "original must take positional parameters only"
        return [*spec.posonlyargs, *spec.args]

    @staticmethod
    def _param(arg: ast.arg, opts: dict[str, Any]) -> Strategy | None:
        if arg.arg in opts["strategies"]:
            return opts["strategies"][arg.arg]
        if arg.arg in opts["params"]:
            return DifferentialTester._spec(opts["params"][arg.arg])
        return DifferentialTester._annotated(arg.annotation)

    @staticmethod
    def _strategy(params: list[ast.arg], opts: dict[str, Any]) -> Strategy | str | None:
        unknown = (set(opts["params"]) | set(opts["strategies"])) - {arg.arg for arg in params}
        assert not unknown, f"unknown parameters: {sorted(unknown)}"
        if opts["max_examples"] == 0:
            return None
        parts = [DifferentialTester._param(arg, opts) for arg in params]
        missing = [arg.arg for arg, part in zip(params, parts) if part is None]
        if missing:
            return f"no strategy for {missing}: annotate the original with simple types or pass options.params"
        return st.tuples(*[part for part in parts if part is not None])

    @staticmethod
    def _examples(opts: dict[str, Any], arity: int) -> list[Case]:
        rows = [tuple(DifferentialTester._decode(value) for value in row) for row in opts["examples"]]
        assert all(len(row) == arity for row in rows), f"each example needs {arity} arguments"
        return rows

    @staticmethod
    def _settings(examples: int) -> settings:
        return settings(max_examples=examples, database=None, deadline=None, phases=(Phase.generate, Phase.shrink), suppress_health_check=list(HealthCheck))

    @staticmethod
    def _generate(strategy: Strategy, opts: dict[str, Any]) -> list[Case] | str:
        seen: list[DifferentialTester.Case] = []
        try:
            find(strategy, lambda case: bool(seen.append(case)), settings=DifferentialTester._settings(opts["max_examples"]), random=Random(opts["seed"]))
        except NoSuchExample:
            return seen
        except HypothesisException as exc:
            return f"hypothesis could not generate cases: {type(exc).__name__}"
        return seen

    @staticmethod
    def _problem(cases: list[Case]) -> str | None:
        for case in cases:
            if not all(DifferentialTester._supported(arg) for arg in case):
                return "unsupported argument value (supported: None, bool, int, float, str, Fraction, list, tuple)"
            if len(DifferentialTester._key(case)) > DifferentialTester._key_limit:
                return f"an argument case exceeds {DifferentialTester._key_limit} characters"
        return None

    @staticmethod
    def _plan(original: str, name: str, opts: dict[str, Any]) -> Plan | str:
        params = DifferentialTester._signature(original, name)
        if isinstance(params, str):
            return params
        strategy = DifferentialTester._strategy(params, opts)
        if isinstance(strategy, str):
            return strategy
        examples = DifferentialTester._examples(opts, len(params))
        generated: list[DifferentialTester.Case] | str = [] if strategy is None else DifferentialTester._generate(strategy, opts)
        if isinstance(generated, str):
            return generated
        problem = DifferentialTester._problem([*examples, *generated])
        if problem is not None:
            return problem
        cases = list({DifferentialTester._key(case): case for case in [*examples, *generated]}.values())
        return cases, strategy, {DifferentialTester._key(case) for case in examples}

    @staticmethod
    def _evaluate(ctx: Context, cases: list[Case]) -> tuple[str, str | None, list[tuple[dict[str, Any], dict[str, Any]]]]:
        original, candidate, name, timeout = ctx
        results: list[list[dict[str, Any]]] = []
        for label, source in (("original", original), ("candidate", candidate)):
            reply = EvalPython(source, name, cases, timeout)
            if reply["status"] != "ok":
                return reply["status"], f"{label}: {reply['reason']}", []
            results.append(reply["results"])
        return "ok", None, list(zip(*results))

    @staticmethod
    def _sweep(ctx: Context, cases: list[Case]) -> tuple[str, str | None, list[Row]]:
        rows: list[DifferentialTester.Row] = []
        for chunk in chunked(cases, DifferentialTester._batch):
            status, reason, pairs = DifferentialTester._evaluate(ctx, chunk)
            if status != "ok":
                return status, reason, rows
            fresh = [(case, left, right, DifferentialTester._outcome_diff(left, right)) for case, (left, right) in zip(chunk, pairs)]
            rows.extend(fresh)
            if any(row[3] for row in fresh):
                break
        return "ok", None, rows

    @staticmethod
    def _differs(ctx: Context, key: str) -> bool:
        case = tuple(DifferentialTester._decode(arg) for arg in json.loads(key))
        status, _, pairs = DifferentialTester._evaluate(ctx, [case])
        return status == "ok" and bool(DifferentialTester._outcome_diff(*pairs[0]))

    @staticmethod
    def _shrink(strategy: Strategy, ctx: Context, known: dict[str, bool], limits: tuple[int, int, int]) -> Case | None:
        seed, budget, examples = limits
        ticks = count()
        lookup: Callable[[str], bool] = lambda key: known[key] if key in known else next(ticks) < budget and DifferentialTester._differs(ctx, key)
        probe = cache(lookup)
        try:
            return find(strategy, lambda case: probe(DifferentialTester._key(case)), settings=DifferentialTester._settings(examples), random=Random(seed))
        except HypothesisException:
            return None

    @staticmethod
    def _confirm(ctx: Context, case: Case, shrunk: bool) -> tuple[str, str | None, dict[str, Any] | None]:
        status, reason, pairs = DifferentialTester._evaluate(ctx, [case])
        if status != "ok":
            return DifferentialTester._level(status), f"counterexample replay {reason}", None
        original, candidate = pairs[0]
        differing = DifferentialTester._outcome_diff(original, candidate)
        if not differing:
            return "inconclusive", "counterexample agreed when replayed alone, so the targets may be stateful or nondeterministic", None
        args = [DifferentialTester._encode(arg) for arg in case]
        show = DifferentialTester._show
        return "mismatch", f"outputs differ at {', '.join(differing)}", {"args": args, "original": show(original), "candidate": show(candidate), "differing": differing, "shrunk": shrunk, "replay": {"examples": [args], "max_examples": 0}}

    @staticmethod
    def _conclude(ctx: Context, rows: list[Row], plan: tuple[Strategy | None, dict[str, Any], set[str]], info: dict[str, Any]) -> dict[str, Any]:
        strategy, opts, explicit = plan
        full = info | {"counts": DifferentialTester._counts(rows, explicit)}
        bad = [row for row in rows if row[3]]
        if not bad:
            returned = sum(bool(row[1]["ok"]) for row in rows)
            if not rows or not returned:
                return DifferentialTester._report("inconclusive", "no returned values were compared (no cases, or every case raised the same exception type)", full)
            return DifferentialTester._report("agree", f"{len(rows)} cases agree", full)
        case, shrunk = bad[0][0], False
        if strategy is not None and opts["max_shrinks"] > 0 and DifferentialTester._key(case) not in explicit:
            known = {DifferentialTester._key(row[0]): bool(row[3]) for row in rows}
            found = DifferentialTester._shrink(strategy, ctx, known, (opts["seed"], opts["max_shrinks"], opts["max_examples"]))
            case, shrunk = (case, False) if found is None else (found, True)
        status, reason, example = DifferentialTester._confirm(ctx, case, shrunk)
        return DifferentialTester._report(status, reason, full | {"counterexample": example})

    def __new__(cls, original: str, candidate: str, function_name: str = "solve", options: dict[str, Any] | None = None) -> dict[str, Any]:
        opts = cls._options(options)
        assert function_name.isidentifier() and max(len(original), len(candidate)) <= cls._source_limit, "function_name must be an identifier and sources at most 1 MiB"
        info: dict[str, Any] = {"seed": opts["seed"]}
        plan = cls._plan(original, function_name, opts)
        if isinstance(plan, str):
            return cls._report("inconclusive", plan, info)
        cases, strategy, explicit = plan
        ctx = (original, candidate, function_name, opts["timeout"])
        status, reason, rows = cls._sweep(ctx, cases)
        if status != "ok":
            return cls._report(cls._level(status), reason, info | {"counts": cls._counts(rows, explicit)})
        return cls._conclude(ctx, rows, (strategy, opts, explicit), info)
