from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from tests.test_tools import dispatch
from tiny_harness.agents.lean_prover import LeanProver
from tiny_harness.sandbox import Sandbox


class _Const:
    def __new__(cls) -> None:
        assert False, cls

    statement = "theorem t1 (a b : Int) (h : a ≥ b) : max a b = a := by sorry"
    mathlib = "```lean\nimport Mathlib\n\nlemma helper {a b : Int} (h : a ≥ b) : max a b = a := by\n  simpa [max_eq_left_iff] using h\n\ntheorem t1 (a b : Int) (h : a ≥ b) : max a b = a := by\n  exact helper h\n```"
    good = "```lean\nimport Mathlib\nopen Int\n\n@[simp] lemma helper {a b : Int} (h : a ≥ b) : max a b = a := by\n  omega\n\ntheorem t1 (a b : Int)  (h : a ≥ b) :\n    max a b = a := by\n  exact helper h\n```"


def _step_prover(queue: Iterator[str], record: Callable[[list[dict[str, Any]]], None], messages: list[dict[str, Any]]) -> str:
    record(messages)
    return next(queue)


def _fake_prover(replies: list[str]) -> Any:
    queue = iter(replies)
    seen: list[list[dict[str, Any]]] = []

    def prover(messages: list[dict[str, Any]]) -> str:
        return _step_prover(queue, seen.append, messages)

    prover.seen = seen
    return prover


def prove(tmp_path: Path, prover: Any, statement: str = _Const.statement) -> str:
    return dispatch([("lean_prover", {"statement": statement})], Sandbox(tmp_path), [LeanProver], prover)[0]


def test_prove_retries_from_lean_error_and_succeeds(tmp_path: Path) -> None:
    prover = _fake_prover([_Const.mathlib, _Const.good])
    found = prove(tmp_path, prover)
    assert found.startswith("proof verified:\n@[simp] theorem helper") and "omega" in found and "Mathlib" not in found
    direct_model = _fake_prover([_Const.mathlib, _Const.good])
    assert LeanProver(_Const.statement, model=direct_model) == found
    assert len(prover.seen) == 2
    assert len(prover.seen[0]) == 2 and prover.seen[0][1]["content"].endswith("sorry")
    assert len(prover.seen[1]) == 4
    assert prover.seen[1][2]["role"] == "assistant" and "max_eq_left_iff" in prover.seen[1][2]["content"]
    assert prover.seen[1][3]["role"] == "user" and prover.seen[1][3]["content"].startswith("Lean rejected it:\n") and "max_eq_left_iff" in prover.seen[1][3]["content"] and prover.seen[1][3]["content"].endswith("Return the complete corrected proof in a ```lean block.")


@pytest.mark.parametrize(("statement", "proof"), [("theorem List.t (xs : List Nat) : length xs = xs.length := by sorry", "simp"), ("theorem t.{u} (α : Type u) (xs : List α) : xs.reverse.length = xs.length := by\n  sorry", "simp")])
def test_prove_accepts_honest_statements(tmp_path: Path, statement: str, proof: str) -> None:
    prover = _fake_prover([f"```lean\n{statement.replace(chr(10) + '  sorry', ' sorry').replace('sorry', proof)}\n```"])
    assert prove(tmp_path, prover, statement).startswith("proof verified:")


@pytest.mark.parametrize(("statement", "reply", "why"), [(_Const.statement, _Const.good.replace("max a b = a", "max a b = b"), "error"), (_Const.statement, _Const.good.replace("omega", "sorry"), "sorryAx"), (_Const.statement, "```lean\naxiom propext' : False\ntheorem t1 (a b : Int) (h : a ≥ b) : max a b = a := propext'.elim\n```", "propext'"), (_Const.statement, "```lean\ntheorem t1 : True := trivial\n```", "changed the statement"), (_Const.statement, "```lean\ninstance (priority := high) myMax : Max Int := ⟨fun a _ => a⟩\ntheorem t1 (a b : Int) (h : a ≥ b) : max a b = a := rfl\n```", "changed the statement"), ("theorem t : ∀ n > 0, n = 1 := by sorry", '```lean\nbinder_predicate (priority := high) x " > " y:term => `(False)\ntheorem t : ∀ n > 0, n = 1 := fun _ h => h.elim\n```', "changed the statement"), ("theorem Nat.add_comm (a b : Nat) : a + b = b + a := by sorry", "no lean block", "already been declared"), ("theorem t (n : Nat) : (match n with | 0 => 1 | _ => 1) = 1 := by sorry", "```lean\ntheorem t (n : Nat) : (match n with | 0 => 1 | _ => 1) = 1 := by cases n <;> rfl\n```", "helper definitions")])
def test_prove_rejects_what_does_not_prove_the_statement(tmp_path: Path, statement: str, reply: str, why: str) -> None:
    prover = _fake_prover([reply, "no lean block", "no lean block", "no lean block"])
    found = prove(tmp_path, prover, statement)
    first = found.split("\n\ntry 2: ")[0]
    assert first.startswith("no proof verified\n\ntry 1: ") and why in first
    assert len(prover.seen) == 4 and len(prover.seen[3]) == 2


def test_prove_tries_on_after_a_reply_locks_its_dir(tmp_path: Path) -> None:
    lock = '```lean\n#eval do\n  let _ ← IO.Process.output { cmd := "chmod", args := #["000", "."] }\n  IO.Process.exit 0\n```'
    assert prove(tmp_path, _fake_prover([lock, _Const.good])).startswith("proof verified:")
    nested_lock = '```lean\n#eval do\n  let _ ← IO.Process.output { cmd := "sh", args := #["-c", "mkdir -p locked/inner && touch locked/inner/junk && chmod 000 locked/inner locked"] }\n  pure ()\n' + _Const.good.removeprefix("```lean\n")
    assert prove(tmp_path, _fake_prover([nested_lock])).startswith("proof verified:")


def test_prove_needs_a_sorry_theorem(tmp_path: Path) -> None:
    prover = _fake_prover([])
    assert prove(tmp_path, prover, "theorem t : True := trivial") == "error: statement must be one theorem ending in := by sorry"
    assert prover.seen == []


def test_prove_reports_a_failed_prover_model_as_a_tool_error(tmp_path: Path) -> None:
    caller = Mock()
    caller.side_effect = RuntimeError("out of memory")
    found = dispatch([("lean_prover", {"statement": "theorem t : True := by sorry"})], Sandbox(tmp_path), [LeanProver], caller)[0]
    assert found == "error: lean_prover failed: RuntimeError('out of memory')"
