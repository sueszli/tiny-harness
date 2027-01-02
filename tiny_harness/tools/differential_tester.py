import ast
import json
import math
from collections.abc import Callable
from functools import cache
from itertools import count
from random import Random
from typing import Any, ClassVar

from hypothesis import HealthCheck, Phase, find, settings
from hypothesis import strategies as st
from hypothesis.errors import HypothesisException, NoSuchExample
from more_itertools import chunked
from pydantic import TypeAdapter

from tiny_harness.tools.run_python import EvalPython
from tiny_harness.tools.tool import Tool


class DifferentialTester(Tool):
    type Case = tuple[Any, ...]
    type Context = tuple[str, str, str, float]
    type Strategy = st.SearchStrategy[Any]
    _description = "Differentially test candidate against original in an isolated offline sandbox with Hypothesis. Both define positional-only function_name. Strategies come from annotations (int, bool, str, float, None, Fraction, list, tuple, dict, dict[str, T], A | B, Optional, Any, object), a recursive fallback for unannotated/Any/object args, or Python-only options.strategies. options: max_examples (0-500, default 50), seed (default 0), timeout (default 10s), max_shrinks (0-200, default 25), examples (plain argument lists, dicts kept literal), encoded_examples (mutually exclusive EvalPython-tagged lists for JSON replay; max_examples 0 replays only). Returns status (agree|mismatch|inconclusive|infra), reason, seed, counts (evaluated, agreed, both_raised, mismatched), and counterexample (pass counterexample.replay as options to replay)."
    _any: ClassVar[st.SearchStrategy[Any]] = st.recursive(st.one_of(st.none(), st.booleans(), st.integers(-1000, 1000), st.floats(-1000, 1000, allow_nan=False, allow_infinity=False), st.text(max_size=8)), lambda c: st.one_of(st.lists(c, max_size=4), st.lists(c, max_size=4).map(tuple), st.dictionaries(st.text(max_size=4), c, max_size=4)), max_leaves=8)
    _simple: ClassVar[dict[str, st.SearchStrategy[Any]]] = {"int": st.integers(-1000, 1000), "bool": st.booleans(), "str": st.text(max_size=16), "float": st.floats(-1000, 1000, allow_nan=False, allow_infinity=False), "Fraction": st.fractions(-1000, 1000, max_denominator=100), "Any": _any, "object": _any, "list": st.lists(_any, max_size=4), "tuple": st.lists(_any, max_size=4).map(tuple), "dict": st.dictionaries(st.text(max_size=4), _any, max_size=4)}
    _encoded: ClassVar[TypeAdapter[EvalPython.Encoded]] = TypeAdapter(EvalPython.Encoded)
    _decoded: ClassVar[TypeAdapter[EvalPython.Decoded]] = TypeAdapter(EvalPython.Decoded)

    @staticmethod
    def _key(value: Any) -> str | None:
        return None if (tag := DifferentialTester._encoded.validate_python(value)) is None else json.dumps(tag, sort_keys=True)

    @staticmethod
    def _canonical(tag: Any) -> Any:
        if type(tag) is dict and tag.get("t") in ("list", "tuple"):
            return {"t": tag["t"], "v": [DifferentialTester._canonical(x) for x in tag["v"]]}
        if type(tag) is dict and tag.get("t") == "dict":
            return {"t": "dict", "v": sorted(([k, DifferentialTester._canonical(v)] for k, v in tag["v"]), key=lambda p: p[0])}
        return tag

    @staticmethod
    def _outcome_diff(original: dict[str, Any], candidate: dict[str, Any]) -> str | None:
        if original["ok"] != candidate["ok"]:
            return "ok"
        if not original["ok"]:
            return None if original["exception"]["type"] == candidate["exception"]["type"] else "exception.type"
        canon: Callable[[Any], str] = lambda v: json.dumps(DifferentialTester._canonical(DifferentialTester._encoded.validate_python(v)), sort_keys=True)
        return None if canon(original["value"]) == canon(candidate["value"]) else "value"

    @staticmethod
    def _report(status: str, reason: str | None, info: dict[str, Any]) -> dict[str, Any]:
        return {"status": status, "reason": reason, "seed": None, "counts": None, "counterexample": None} | info

    @staticmethod
    def _options(options: dict[str, Any] | None) -> dict[str, Any]:
        raw: dict[str, Any] = {} if options is None else options
        assert isinstance(raw, dict) and set(raw) <= {"max_examples", "seed", "timeout", "max_shrinks", "examples", "encoded_examples", "strategies"} and not ("examples" in raw and "encoded_examples" in raw), "invalid option keys"
        nums = {k: raw.get(k, default) for k, default in (("max_examples", 50), ("seed", 0), ("max_shrinks", 25))}
        assert all(type(nums[k]) is int and 0 <= nums[k] <= hi for k, hi in (("max_examples", 500), ("seed", 2**63 - 1), ("max_shrinks", 200))), "invalid integer option"
        timeout, examples, encoded, strategies = raw.get("timeout", 10.0), raw.get("examples", []), raw.get("encoded_examples", []), raw.get("strategies", {})
        assert type(timeout) in (int, float) and math.isfinite(timeout) and 0 < timeout <= 600 and all(isinstance(g, list) and len(g) <= 100 and all(isinstance(r, list) for r in g) for g in (examples, encoded)), "invalid timeout or examples"
        assert isinstance(strategies, dict) and all(isinstance(v, st.SearchStrategy) for v in strategies.values()), "strategies must map names to Hypothesis strategies"
        return nums | {"timeout": timeout, "examples": examples, "encoded_examples": encoded, "strategies": strategies}

    @staticmethod
    def _annotated(node: ast.expr | None, depth: int = 0) -> Strategy | None:
        if node is None or depth > 3:
            return DifferentialTester._any if node is None else None
        match node:
            case ast.Constant(value=None):
                return st.none()
            case ast.Name(id=name) | ast.Attribute(value=ast.Name(id="typing"), attr="Any" as name):
                return DifferentialTester._simple.get(name)
            case ast.BinOp(left=left, op=ast.BitOr(), right=right):
                a, b = DifferentialTester._annotated(left, depth + 1), DifferentialTester._annotated(right, depth + 1)
                return None if a is None or b is None else st.one_of(a, b)
            case ast.Subscript(value=ast.Name(id="tuple"), slice=ast.Tuple(elts=[elem, ast.Constant(value=val)])) if val is Ellipsis:
                return None if (item := DifferentialTester._annotated(elem, depth + 1)) is None else st.lists(item, max_size=8).map(tuple)
            case ast.Subscript(value=ast.Name(id="dict"), slice=ast.Tuple(elts=[ast.Name(id="str"), val_node])):
                return None if (item := DifferentialTester._annotated(val_node, depth + 1)) is None else st.dictionaries(st.text(max_size=4), item, max_size=4)
            case ast.Subscript(value=ast.Name(id="list"), slice=inner):
                return None if (item := DifferentialTester._annotated(inner, depth + 1)) is None else st.lists(item, max_size=8)
            case ast.Subscript(value=ast.Name(id="Optional"), slice=inner):
                return None if (item := DifferentialTester._annotated(inner, depth + 1)) is None else st.one_of(item, st.none())
            case ast.Subscript(value=ast.Name(id="tuple"), slice=inner):
                parts = list(inner.elts) if isinstance(inner, ast.Tuple) else [inner]
                resolved = [k for p in parts if (k := DifferentialTester._annotated(p, depth + 1)) is not None]
                return st.tuples(*resolved) if len(resolved) == len(parts) else None
        return None

    @staticmethod
    def _spec(original: str, name: str, opts: dict[str, Any]) -> Strategy | str | None:
        try:
            body = ast.parse(original).body
        except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
            return f"original could not be parsed: {type(exc).__name__}"
        found = [n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name]
        if not found or not isinstance(found[-1], ast.FunctionDef):
            return f"original has no top-level def {name}"
        if (args := found[-1].args).vararg or args.kwarg or args.kwonlyargs:
            return "original must take positional parameters only"
        params = [*args.posonlyargs, *args.args]
        assert not (unknown := set(opts["strategies"]) - {p.arg for p in params}) and all(len(row) == len(params) for row in (opts["examples"] or opts["encoded_examples"])), f"invalid strategies {sorted(unknown)} or example arity"
        if opts["max_examples"] == 0:
            return None
        parts = [opts["strategies"][p.arg] if p.arg in opts["strategies"] else DifferentialTester._annotated(p.annotation) for p in params]
        if missing := [p.arg for p, part in zip(params, parts) if part is None]:
            return f"no strategy for {missing}: annotate the original or pass options.strategies"
        return st.tuples(*[part for part in parts if part is not None])

    @staticmethod
    def _settings(examples: int) -> settings:
        return settings(max_examples=examples, database=None, deadline=None, phases=(Phase.generate, Phase.shrink), suppress_health_check=list(HealthCheck))

    @staticmethod
    def _cases(strategy: Strategy | None, opts: dict[str, Any]) -> tuple[list[Case], set[str]] | str:
        parsed = [[DifferentialTester._decoded.validate_python(x) for x in row] for row in opts["encoded_examples"]]
        examples = [tuple(row) for row in opts["examples"]] + [tuple(val if ok else object() for ok, val in row) for row in parsed]
        generated: list[DifferentialTester.Case] = []
        if strategy is not None:
            try:
                find(strategy, lambda case: bool(generated.append(case)), settings=DifferentialTester._settings(opts["max_examples"]), random=Random(opts["seed"]))
            except NoSuchExample:
                pass
            except HypothesisException as exc:
                return f"hypothesis could not generate cases: {type(exc).__name__}"
        keys = [(case, DifferentialTester._key(case)) for case in (*examples, *generated)]
        if any(key is None for _, key in keys):
            return "unsupported argument value (supported: None, bool, int, float, str, Fraction, list, tuple, dict[str, ...])"
        if any(key is not None and len(key) > 1 << 16 for _, key in keys):
            return "an argument case exceeds 65536 characters"
        return list({key: case for case, key in keys if key is not None}.values()), {key for _, key in keys[: len(examples)] if key is not None}

    @staticmethod
    def _evaluate(ctx: Context, cases: list[Case]) -> tuple[str, str | None, list[tuple[dict[str, Any], dict[str, Any]]]]:
        left = EvalPython(ctx[0], ctx[2], cases, ctx[3])
        if left["status"] != "ok":
            return left["status"], f"original: {left['reason']}", []
        right = EvalPython(ctx[1], ctx[2], cases, ctx[3])
        if right["status"] != "ok":
            return right["status"], f"candidate: {right['reason']}", []
        return "ok", None, list(zip(left["results"], right["results"]))

    @staticmethod
    def _differs(ctx: Context, key: str) -> bool:
        status, _, pairs = DifferentialTester._evaluate(ctx, [DifferentialTester._decoded.validate_python(json.loads(key))[1]])
        return status == "ok" and DifferentialTester._outcome_diff(*pairs[0]) is not None

    @staticmethod
    def _shrink(strategy: Strategy, ctx: Context, known: dict[str, bool], limits: tuple[int, int, int]) -> Case | None:
        seed, budget, examples = limits
        ticks = count()
        lookup: Callable[[str], bool] = lambda key: known[key] if key in known else next(ticks) < budget and DifferentialTester._differs(ctx, key)
        probe = cache(lookup)
        try:
            return find(strategy, lambda case: (key := DifferentialTester._key(case)) is not None and len(key) <= 1 << 16 and probe(key), settings=DifferentialTester._settings(examples), random=Random(seed))
        except HypothesisException:
            return None

    @staticmethod
    def _conclude(ctx: Context, rows: list[tuple[Case, dict[str, Any], dict[str, Any], str | None]], plan: tuple[Strategy | None, dict[str, Any], set[str]], full: dict[str, Any]) -> dict[str, Any]:
        strategy, opts, explicit = plan
        if not (bad := [row for row in rows if row[3] is not None]):
            return DifferentialTester._report("agree" if full["counts"]["agreed"] else "inconclusive", f"{len(rows)} cases agree" if full["counts"]["agreed"] else "no returned values were compared (no cases, or every case raised the same exception type)", full)
        case, shrunk = bad[0][0], False
        if strategy is not None and opts["max_shrinks"] > 0 and DifferentialTester._key(case) not in explicit:
            known = {key: row[3] is not None for row in rows if (key := DifferentialTester._key(row[0])) is not None}
            if (found := DifferentialTester._shrink(strategy, ctx, known, (opts["seed"], opts["max_shrinks"], opts["max_examples"]))) is not None:
                case, shrunk = found, True
        status, reason, pairs = DifferentialTester._evaluate(ctx, [case])
        if status != "ok":
            return DifferentialTester._report("infra" if status == "infra" else "inconclusive", f"counterexample replay {reason}", full)
        if (differing := DifferentialTester._outcome_diff(*pairs[0])) is None:
            return DifferentialTester._report("inconclusive", "counterexample agreed when replayed alone, so the targets may be stateful or nondeterministic", full)
        present: Callable[[Any], Any] = lambda v: v if (v is None or type(v) in (bool, int, str) or (type(v) is float and math.isfinite(v))) else DifferentialTester._encoded.validate_python(v)
        show: Callable[[dict[str, Any]], dict[str, Any]] = lambda out: {"ok": True, "value": present(out["value"])} if out["ok"] else out
        args, encoded_args = [present(arg) for arg in case], [DifferentialTester._encoded.validate_python(arg) for arg in case]
        return DifferentialTester._report("mismatch", f"outputs differ at {differing}", full | {"counterexample": {"args": args, "original": show(pairs[0][0]), "candidate": show(pairs[0][1]), "differing": differing, "shrunk": shrunk, "replay": {"encoded_examples": [encoded_args], "max_examples": 0}}})

    def __new__(cls, original: str, candidate: str, function_name: str = "solve", options: dict[str, Any] | None = None) -> dict[str, Any]:
        opts = cls._options(options)
        assert function_name.isidentifier() and max(len(original), len(candidate)) <= 1 << 20, "function_name must be an identifier and sources at most 1 MiB"
        info: dict[str, Any] = {"seed": opts["seed"]}
        if isinstance(strategy := cls._spec(original, function_name, opts), str):
            return cls._report("inconclusive", strategy, info)
        if isinstance(planned := cls._cases(strategy, opts), str):
            return cls._report("inconclusive", planned, info)
        cases, explicit, ctx = planned[0], planned[1], (original, candidate, function_name, opts["timeout"])
        rows: list[tuple[DifferentialTester.Case, dict[str, Any], dict[str, Any], str | None]] = []
        counts: Callable[[], dict[str, int]] = lambda: {"evaluated": len(rows), "agreed": sum(r[1]["ok"] and r[3] is None for r in rows), "both_raised": sum(not r[1]["ok"] and r[3] is None for r in rows), "mismatched": sum(r[3] is not None for r in rows)}
        for chunk in chunked(cases, 100):
            status, reason, pairs = cls._evaluate(ctx, chunk)
            if status != "ok":
                return cls._report("infra" if status == "infra" else "inconclusive", reason, info | {"counts": counts()})
            rows.extend((case, left, right, cls._outcome_diff(left, right)) for case, (left, right) in zip(chunk, pairs))
            if any(row[3] is not None for row in rows):
                break
        return cls._conclude(ctx, rows, (strategy, opts, explicit), info | {"counts": counts()})
