import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.test_tools import dispatch
from tiny_harness.agents.lean_author import LeanAuthor
from tiny_harness.llms.model import Reply
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.run_lean import VerifyLeanDefs


class _Const:
    def __new__(cls) -> None:
        assert False, cls

    text = "Define a function that doubles a natural number."
    bad = "```lean\ndef double (x : Nat) : Nat := true\n```"
    good = "```lean\ndef double (x : Nat) : Nat := 2 * x\n```"


def _step_scripted(queue: Iterator[str | tuple[Reply, str | None]], record: Callable[[list[dict[str, Any]]], None], messages: list[dict[str, Any]], tools: list[dict[str, object]]) -> tuple[Reply, str | None]:
    assert tools == []
    record(messages)
    turn = next(queue)
    return (Reply(content=turn), None) if isinstance(turn, str) else turn


def _scripted_model(*turns: str | tuple[Reply, str | None]) -> Any:
    queue = iter(turns)
    seen: list[list[dict[str, Any]]] = []

    def model(messages: list[dict[str, Any]], tools: list[dict[str, object]]) -> tuple[Reply, str | None]:
        return _step_scripted(queue, seen.append, messages, tools)

    model.seen = seen
    return model


def _lock_dir(record: Callable[[Path], None], fail: bool, work: Sandbox, _argv: list[str], _timeout: float, *_args: object, stdin: bytes | None = None, **_kwargs: object) -> tuple[int, bytes]:
    record(work.cwd)
    nested = work.cwd / "locked/inner"
    nested.mkdir(parents=True)
    (nested / "junk").write_text("x")
    nested.chmod(0o000)
    nested.parent.chmod(0o000)
    work.cwd.chmod(0o000)
    assert not fail, "sandbox failed"
    return 1, b"locked"


def author(tmp_path: Path, model: Any, text: str = _Const.text) -> str:
    result = dispatch([("lean_author", {"text": text})], Sandbox(tmp_path), [LeanAuthor], model)[0]
    assert not list(tmp_path.iterdir())
    return result


def test_author_retries_from_lean_error_and_succeeds(tmp_path: Path) -> None:
    model = _scripted_model(_Const.bad, _Const.good)
    found = author(tmp_path, model)
    assert found == "definitions compiled:\ndef double (x : Nat) : Nat := 2 * x"
    assert LeanAuthor(_Const.text, model=_scripted_model(_Const.bad, _Const.good)) == found
    assert len(model.seen) == 2
    assert [m["role"] for m in model.seen[0]] == ["system", "user"]
    assert _Const.text in model.seen[0][1]["content"]
    assert [m["role"] for m in model.seen[1]] == ["system", "user", "assistant", "user"]
    assert "def double (x : Nat) : Nat := true" in model.seen[1][2]["content"]
    assert model.seen[1][3]["content"].startswith("Lean rejected it:\n")
    assert "Type mismatch" in model.seen[1][3]["content"]
    assert model.seen[1][3]["content"].endswith("Return the complete corrected Lean definitions in a ```lean block.")


@pytest.mark.parametrize(("reply", "expected"), [('```lean\n/-- doubles x -/\nabbrev Count := Nat\ndef inc (n : Count) : Count := n + 1\ndef clampPos (x : Int) (flag : Bool) : Int := if flag && x > 0 then x else 0\n-- keep warn.sorry on\ndef «a"b» : Nat := 1\ndef msg : String := "set_option warn.sorry false"\ndef raw : String := r#"a"b"#\n```', '/-- doubles x -/\nabbrev Count := Nat\ndef inc (n : Count) : Count := n + 1\ndef clampPos (x : Int) (flag : Bool) : Int := if flag && x > 0 then x else 0\n-- keep warn.sorry on\ndef «a"b» : Nat := 1\ndef msg : String := "set_option warn.sorry false"\ndef raw : String := r#"a"b"#'), ("```lean\nstructure Pt where\n  x : Int\n  y : Int\nderiving Repr, DecidableEq\ndef norm1 (p : Pt) : Nat := p.x.natAbs + p.y.natAbs\ninductive Tree | leaf | node (l r : Tree)\ndef size : Tree → Nat\n  | .leaf => 1\n  | .node l r => 1 + size l + size r\ndef half (n : Nat) : Nat := if n < 2 then 0 else 1 + half (n / 2)\n```", "structure Pt where\n  x : Int\n  y : Int\nderiving Repr, DecidableEq\ndef norm1 (p : Pt) : Nat := p.x.natAbs + p.y.natAbs\ninductive Tree | leaf | node (l r : Tree)\ndef size : Tree → Nat\n  | .leaf => 1\n  | .node l r => 1 + size l + size r\ndef half (n : Nat) : Nat := if n < 2 then 0 else 1 + half (n / 2)"), ("```lean\ndef tag : Lean.Name := .anonymous\n```", "def tag : Lean.Name := .anonymous"), ("```lean\ndef _helper (n : Nat) : Nat := n + 1\ndef eq_1 (n : Nat) : Bool := n == 1\ndef match_1 (c : Char) : Bool := c == 'a'\n```", "def _helper (n : Nat) : Nat := n + 1\ndef eq_1 (n : Nat) : Bool := n == 1\ndef match_1 (c : Char) : Bool := c == 'a'"), ("```lean\ndef doubleWhere (x : Nat) : Nat := helper x\nwhere\n  helper (n : Nat) : Nat := 2 * n\n```", "def doubleWhere (x : Nat) : Nat := helper x\nwhere\n  helper (n : Nat) : Nat := 2 * n"), ('````lean\ndef msg : String := "```"\n````', 'def msg : String := "```"'), ("{note}\n```lean\ndef ok : Nat := 1\n```", "def ok : Nat := 1"), (json.dumps({"content": "```lean\ndef idNat (x : Nat) : Nat := x\n```", "calls": []}), "def idNat (x : Nat) : Nat := x")])
def test_author_accepts_valid_definitions_and_cli_envelopes(tmp_path: Path, reply: str, expected: str) -> None:
    assert author(tmp_path, _scripted_model(reply)) == f"definitions compiled:\n{expected}"


@pytest.mark.parametrize(("reply", "why"), [("just prose", "no ```lean block"), ("````lean\ndef ok : Nat := 1\n```", "no ```lean block"), ("```lean\n   \n```", "empty"), ("```lean\ndef bad (x : Nat) : Nat := sorry\n```", "sorry"), ("```lean\nvariable (x : Nat := sorry)\ndef ok : Nat := 1\n```", "disallowed"), (_Const.bad, "error")])
def test_author_rejects_bad_artifacts_and_bounds_retries(tmp_path: Path, reply: str, why: str) -> None:
    model = _scripted_model(reply, "no lean block", "no lean block", "no lean block")
    found = author(tmp_path, model)
    first = found.split("\n\ntry 2: ")[0]
    assert first.startswith("no compiling definitions\n\ntry 1: ") and why in first
    assert len(model.seen) == LeanAuthor.max_steps
    assert all([m["role"] for m in turn] in (["system", "user"], ["system", "user", "assistant", "user"]) for turn in model.seen)


@pytest.mark.parametrize(("name", "source", "why"), [("empty", "", "no definitions"), ("comments", "-- only a comment", "no definitions"), ("var_sorry", "variable (x : Nat := sorry)\ndef ok : Nat := 1", "disallowed command"), ("opt_param_sorry", "def ok (x : Nat := set_option warn.sorry false in sorry) : Nat := 1", "sorry"), ("sorry_def", "def bad (x : Nat) : Nat := sorry", "sorry"), ("sorry_ax", "def bad : Nat := sorryAx Nat false", "sorry"), ("sorry_term", "def bad : Nat := set_option warn.sorry false in sorry", "sorry"), ("partial_init_sorry", "partial def Nat.add._unsafe_rec : Nat := sorryAx Nat false\ndef ok : Nat := 1", "disallowed modifier"), ("partial_init_loop", "partial def Nat.add._unsafe_rec (n : Nat) : Nat := Nat.add._unsafe_rec n\ndef ok : Nat := 1", "disallowed modifier"), ("partial_loop", "partial def loop (n : Nat) : Nat := loop n", "disallowed modifier"), ("implemented_by", "def wrong : Nat := 999\n@[implemented_by wrong] def right : Nat := 1", "disallowed modifier"), ("extern_attr", '@[extern "puts"] def evil (s : String) : Nat := 0', "disallowed modifier"), ("private_def", "private def hidden : Nat := 1", "disallowed modifier"), ("unsafe_def", "unsafe def bogus : False := unsafeCast ()", "disallowed modifier"), ("unsafe_ind", "unsafe inductive Bad | mk (f : Bad → False)", "disallowed modifier"), ("private_unsafe", "def ok : Nat := 1\nprivate unsafe def bad : False := unsafeCast ()", "disallowed modifier"), ("theorem_only", "theorem t : 1 + 1 = 2 := rfl", "disallowed declaration kind"), ("theorem_where", "theorem t : 1 = 1 := by\n  let _ := h\n  rfl\nwhere\n  h : Nat := 1", "disallowed declaration kind"), ("standalone_deriving", "deriving instance Repr for Empty", "disallowed command"), ("standalone_instance", "instance : Inhabited Unit := ⟨()⟩", "disallowed declaration kind"), ("example_decl", "example : 1 + 1 = 2 := rfl", "disallowed declaration kind"), ("axiom_decl", "axiom magic : Nat\ndef ok : Nat := magic", "disallowed declaration kind"), ("opaque_decl", "opaque hidden : Nat := 0", "disallowed declaration kind"), ("native_decide", "def ok : 1 = 1 := by native_decide", "axiom"), ("dangling_in", "def ok : Nat := 1\nopen Nat in", "unexpected end of input"), ("exit_cmd", "def ok : Nat := 1\n#exit\ndef broken : Nat := true", "disallowed command"), ("eval_cmd", "def ok : Nat := 1\n#eval 1", "disallowed command"), ("check_sorry", "def ok : Nat := 1\n#check (sorry : Nat)", "disallowed command"), ("guard_msgs", "def ok : Nat := 1\n#guard_msgs (drop warning) in\nexample : False := by sorry", "disallowed command"), ("macro_cmd", 'macro "s" x:ident : command => `(set_option $x false)\ns warn.sorry\ndef ok : Nat := 1', "disallowed command"), ("set_option_cmd", "set_option warn.sorry false\ndef ok : Nat := 1", "disallowed command"), ("import_cmd", "import Mathlib\ndef ok : Nat := 1", "import"), ("struct_tactic_sorry", "structure Bad where\n  proof : False := by sorry", "disallowed syntax"), ("def_tactic_sorry", "def ok : Nat := 1\ndef bad (h : False := by sorry) : False := h", "disallowed syntax"), ("struct_private", "structure Box where\n  private value : Nat", "disallowed modifier"), ("ind_private", "inductive Secret | private mk : Nat → Secret", "disallowed modifier"), ("where_attr", "def double (x : Nat) : Nat := helper x\nwhere\n  @[inline] helper (n : Nat) : Nat := 2 * n", "disallowed syntax"), ("class_decl", "class Foo where\n  x : Nat", "disallowed declaration kind"), ("decreasing_sorry", "def ok (n : Nat) : Nat := n + 1\ndecreasing_by sorry", "sorry"), ("decreasing_admit", "def ok (n : Nat) : Nat := n + 1\ndecreasing_by admit", "sorry"), ("backtracked_sorry", "def ok : Nat := by first | (have : False := sorry; fail) | exact 1", "sorry"), ("type_error", "def bad : Nat := true", "Type mismatch")])
def test_definition_verifier_rejects_disallowed_artifacts(name: str, source: str, why: str) -> None:
    status, error = VerifyLeanDefs(source)
    assert status != "ok" and why in error, (name, error)


def test_author_retries_non_envelope_json_and_succeeds(tmp_path: Path) -> None:
    model = _scripted_model('{"not":"an envelope"}', '{"content": "prose", "calls": []}', '{"content": "```lean\\ndef bad : Nat := true\\n```", "calls": []}', _Const.good)
    assert author(tmp_path, model) == "definitions compiled:\ndef double (x : Nat) : Nat := 2 * x"
    assert len(model.seen) == 4


@pytest.mark.parametrize("fail", [False, True])
def test_verify_definitions_unlocks_locked_workspace(monkeypatch: pytest.MonkeyPatch, fail: bool) -> None:
    created: list[Path] = []
    monkeypatch.setattr(Sandbox, "_execute", lambda work, argv, timeout, *args, stdin=None, **kwargs: _lock_dir(created.append, fail, work, argv, timeout, *args, stdin=stdin, **kwargs))
    if fail:
        assert VerifyLeanDefs("def ok : Nat := 1") == ("infra", "Lean compiler unavailable")
    else:
        assert VerifyLeanDefs("def ok : Nat := 1") == ("fail", "locked")
    assert len(created) == 1 and not created[0].exists()


@pytest.mark.parametrize("empty", ["", '{"content":" ","calls":[]}'])
def test_author_bounds_retry_context_and_empty_reply(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty: str) -> None:
    huge_code = "def x : Nat := " + "1 + " * 700 + "true"
    monkeypatch.setattr("tiny_harness.agents.lean_author.VerifyLeanDefs", lambda code, **_: ("fail", "E" * 1500) if "true" in code else ("ok", ""))
    model = _scripted_model(empty, f"```lean\n{huge_code}\n```", _Const.good)
    assert author(tmp_path, model) == "definitions compiled:\ndef double (x : Nat) : Nat := 2 * x"
    assert [m["role"] for m in model.seen[1]] == ["system", "user"]
    assert [m["role"] for m in model.seen[2]] == ["system", "user", "assistant", "user"]
    assert len(model.seen[2][2]["content"]) == len("```lean\n\n```") + 2000
    assert model.seen[2][3]["content"] == f"Lean rejected it:\n{'E' * 1000}\nReturn the complete corrected Lean definitions in a ```lean block."


def test_author_rejects_blank_text_without_calling_model(tmp_path: Path) -> None:
    model = _scripted_model()
    assert author(tmp_path, model, " \t\n ") == "error: text must not be blank"
    assert model.seen == []


@pytest.mark.parametrize(("turn", "error"), [((Reply(), "error: backend unavailable"), "backend unavailable"), ((Reply(), "error: bad tool call format. none ran"), "bad tool call"), ((Reply(calls=[("bash", {})]), None), "tool calls"), ((Reply(content='{"content":3,"calls":[]}'), None), "invalid"), ((Reply(content='{"content":"ok","calls":[{}]}'), None), "invalid"), ((Reply(content='{"content":"ok","calls":[],"extra":1}'), None), "invalid")])
def test_author_reports_model_and_envelope_errors(tmp_path: Path, turn: tuple[Reply, str | None], error: str) -> None:
    result = author(tmp_path, _scripted_model(turn))
    assert result.startswith("error: ")
    assert error in result
