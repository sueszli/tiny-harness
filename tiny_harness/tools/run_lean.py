import math
import os
import re
import shutil
from inspect import cleandoc
from pathlib import Path
from secrets import token_hex
from time import monotonic
from typing import Annotated, Literal, overload

from lark import Lark, Tree, UnexpectedInput
from pydantic import BeforeValidator, Field, TypeAdapter

from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.tool import Tool


class CompileLean(Tool):
    type Status = Literal["ok", "fail", "timeout", "infra"]
    type Result = tuple[Status, str]

    _lex = Lark(
        cleandoc(r"""
        start: (code | literal | line | block)* (unclosed | unfinished)?
        code: CODE
        CODE.-1: /[^«"'r\/-]+|./s
        literal: RAW | STRING | CHAR | IDENT
        line: /--[^\n]*/
        block: "/-" (_TEXT | _inner)* "-/"
        _inner: "/-" (_TEXT | _inner)* "-/"
        unclosed: "/-" (_TEXT | _inner)* unclosed?
        unfinished: /"(?:[^"\\]|\\.)*\\?\Z/s
        _TEXT: /(?:[^\/-]+|\/(?!-)|-(?!\/))+/
        RAW.2: /\br(?P<hashes>\#*)".*?"(?P=hashes)/s
        STRING.2: /"(?:[^"\\]|\\.)*"/s
        CHAR.2: /(?<![\w'])'(?:\\[^\n][0-9a-fA-F{}]*|[^'\\\n])'/
        IDENT.2: /«[^»]*»/
        """),
        parser="lalr",
        propagate_positions=True,
    )

    @staticmethod
    def _tokens(source: str) -> list[tuple[str, str]]:
        parts = []
        for part in CompileLean._lex.parse(source).children:
            assert isinstance(part, Tree)
            parts.append((part.data, source[part.meta.start_pos : part.meta.end_pos]))
        return parts

    type Tokens = Annotated[list[tuple[str, str]], BeforeValidator(_tokens)]

    _diagnostic = Lark(
        cleandoc(r"""
        ?start: "[" INT " bytes cut, filter long command output]" -> truncated
              | _location "error" ("(" /[a-zA-Z0-9_.]+/ ")")? ":" _REST? -> error
              | _location "warning: declaration uses " _QUOTE "sorry" _QUOTE _REST? -> sorry
        _location: _PATH ":" INT ":" INT ": "
        _PATH: /.+?(?=:[0-9]+:[0-9]+: (?:error|warning: ))/
        _QUOTE: /[`']/
        _REST: /.+/
        %import common.INT
        """),
        parser="lalr",
    )

    @staticmethod
    def _diagnostics(output: bytes) -> set[str]:
        found: set[str] = set()
        if b"No space left on device" in output or b"Disk quota exceeded" in output:
            found.add("storage")
        if b"failed to create thread" in output or output.startswith(b"bwrap:") or b"\nbwrap:" in output:
            found.add("launch")
        for line in output.split(b"\n"):
            if b": error" in line or b": warning: declaration uses " in line or line.startswith(b"["):
                try:
                    found.add(CompileLean._diagnostic.parse(line.decode(errors="replace")).data)
                except UnexpectedInput:
                    continue
        return found

    type Diagnostics = Annotated[set[str], BeforeValidator(_diagnostics)]

    _description = "Compile Lean 4 in isolation. Core Lean and Velvet only, no Mathlib. Returns [status, output] where status is ok, fail, timeout, or infra. Never use sorry, admit or axioms."
    _default_timeout = 180
    _output_limit = 1 << 17

    def __new__(cls, source: str, timeout: Annotated[float, Field(strict=True, gt=0, le=600)] = _default_timeout) -> Result:
        assert type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0, "timeout must be positive and finite"
        keep = cls._output_limit
        try:
            with Sandbox(temporary=True) as sandbox:
                code, output = sandbox(["env", "LEAN_NUM_THREADS=1", "lean", "-j", "1", "--stdin"], timeout, keep, stdin=source.encode())
                cwd = sandbox.cwd
        except (AssertionError, OSError):
            return "infra", "Lean compiler unavailable"
        if code is None:
            return "timeout", f"lean timeout after {timeout}s"
        diagnostics = cls._diagnostics(output)
        if code not in (0, 1) or (code and "error" not in diagnostics and diagnostics & {"storage", "launch"}):
            return "infra", f"Lean compiler unavailable (exit {code})"
        if len(output) >= keep - 16 and "truncated" in diagnostics:
            return "fail", "lean output truncated"
        prefix = str(cwd)
        text = output.decode(errors="replace").replace(prefix + "/", "").replace(prefix, ".")
        if code or "sorry" in diagnostics:
            return "fail", text.strip()[:2000] or "lean elaboration failed"
        return "ok", text


class EvalLean(Tool):
    _description = "Evaluate one Lean 4 expression in the context of source in a fresh sandbox. Core Lean and Velvet only, no Mathlib. Returns [status, output] where status is ok, fail, timeout, or infra, and output on ok is only the reprStr of the expression."
    _default_timeout = 180

    _template = cleandoc(r"""
        #eval (match
        show _ from
        {expression}
        with
        | value => _root_.IO.println ("\n{start}\n" ++ _root_.reprStr value ++ "\n{end}") : _root_.IO _root_.Unit)
    """)

    @staticmethod
    def _extract(output: str, start: str, end: str) -> str | None:
        if output.count(start) != 1 or output.count(end) != 1:
            return None
        match = re.search(rf"(?:^|\n){re.escape(start)}\n(.*?)\n{re.escape(end)}\n", output, re.S)
        return None if match is None else match.group(1)

    def __new__(cls, source: str, expression: str, timeout: Annotated[float, Field(strict=True, gt=0, le=600)] = _default_timeout) -> CompileLean.Result:
        assert type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0, "timeout must be positive and finite"
        if type(expression) is not str or not expression.strip():
            return "fail", "expression must not be blank"
        if "\0" in expression:
            return "fail", "expression must not contain NUL bytes"
        token = token_hex(16)
        start, end = f"eval_lean_start_{token}", f"eval_lean_end_{token}"
        evaluation = cls._template.format(expression=expression, start=start, end=end)
        status, output = CompileLean(f"{source}\n{evaluation}\n", timeout)
        if status != "ok":
            return status, output
        result = cls._extract(output, start, end)
        if result is None:
            return "fail", "lean evaluation did not produce a valid result"
        return "ok", result


class VerifyLeanDefs(Tool):
    _description = "Verify standalone safe core Lean 4 definitions in isolation against Init with kernel replay. Only plain def, abbrev, structure, or inductive declarations; no imports, commands, modifiers, attributes, sorry, admit, or axioms. Returns [status, output] where status is ok, fail, timeout, or infra."
    _excluded_parameters = ("syntax",)
    type _Syntax = tuple[str, tuple[int, ...], tuple[str, ...]]
    _default_timeout = 180
    _verifier = cleandoc(r"""
        import Lean.Elab.Frontend
        import Lean.Replay
        import Lean.Util.CollectAxioms
        open Lean

        private def validateCmd (cmd : Syntax) : IO Unit := do
          unless cmd.isOfKind ``Parser.Command.declaration do
            throw <| .userError s!"disallowed command: {cmd.getKind}"
          let kind := cmd[1].getKind
          unless [``Parser.Command.definition, ``Parser.Command.abbrev, ``Parser.Command.structure, ``Parser.Command.inductive].contains kind do
            throw <| .userError s!"disallowed declaration kind: {kind}"
          if kind == ``Parser.Command.structure && !cmd[1][0].isOfKind ``Parser.Command.structureTk then
            throw <| .userError "disallowed declaration kind: class"
          for stx in cmd.topDown do
            let k := stx.getKind
            if [``Parser.Term.sorry, ``Parser.Tactic.tacticSorry, ``Parser.Tactic.tacticAdmit].contains k then
              throw <| .userError "artifact uses sorry"
            if k == ``Parser.Term.binderTactic || k == ``Parser.Term.attributes then
              throw <| .userError s!"disallowed syntax: {k}"
            if k == ``Parser.Command.declModifiers then
              if let some mod := (stx.getArgs.extract 1).find? (·.getNumArgs > 0) then
                throw <| .userError s!"disallowed modifier: {mod}"

        private def throwErrors (msgs : MessageLog) : IO Unit := do
          if msgs.hasErrors then
            throw <| .userError (String.intercalate "\n" (← msgs.toList.mapM (·.toString)))

        unsafe def verifySource (core : Environment) (source : String) (args : List String := []) : IO Unit := do
          let input := Parser.mkInputContext source "Defs.lean"
          let (header, start, msgs) ← Parser.parseHeader input
          throwErrors msgs
          unless header.raw.getArgs.all (·.getNumArgs == 0) do
            throw <| .userError "import and module headers are not allowed"
          let opts := Options.empty.setBool `autoImplicit false
          let mut state := start
          let mut messages := msgs
          let mut cmds := #[]
          repeat
            let (cmd, next, log) := Parser.parseCommand input { env := core, options := opts } state messages
            throwErrors log
            state := next
            messages := log
            if cmd.isOfKind ``Parser.Command.eoi then break
            validateCmd cmd
            cmds := cmds.push cmd
          let initial := Elab.Command.mkState core messages opts
          let elaborate := cmds.forM Elab.Frontend.elabCommandAtFrontend
          let (_, result) ← (elaborate.run { inputCtx := input }).run { commandState := initial, parserState := state, cmdPos := 0 }
          let validated := result.commandState
          throwErrors validated.messages
          if validated.messages.toList.any (·.kind == `hasSorry) then
            throw <| .userError "artifact uses sorry"
          let new := Std.HashMap.ofArray validated.env.constants.map₂.toArray
          let env ← core.toKernelEnv.replay new
          let mut hasDef := false
          for (name, info) in new do
            if let (.str _ "_unsafe_rec", .defnInfo d, some (.defnInfo p)) := (name, info, new[name.getPrefix]?) then
              if d.safety == .partial && p.safety == .safe && (env.find? name.getPrefix).isSome && !d.value.getUsedConstants.contains ``sorryAx then
                continue
            if info.isUnsafe || info.isPartial then
              throw <| .userError s!"it declares unsafe {name}"
            match info with
            | .axiomInfo _ => throw <| .userError s!"it declares axiom {name}"
            | .opaqueInfo _ => throw <| .userError s!"it declares opaque {name}"
            | .defnInfo _ | .inductInfo _ => hasDef := true
            | _ => pure ()
            unless (env.find? name).isSome do
              throw <| .userError s!"kernel did not replay {name}"
            let axioms := Id.run <| @collectAxioms Id _ ⟨pure (.ofKernelEnv env), fun _ => pure ()⟩ name
            unless axioms.all [``propext, ``Classical.choice, ``Quot.sound].contains do
              throw <| .userError s!"{name} uses the axioms {axioms}"
          unless hasDef do throw <| .userError "it declares no definitions"
          if args[1]? == some "--syntax" then
            IO.println (String.intercalate " " (cmds.toList.map fun cmd => toString cmd.getPos?.get!.byteIdx))
            let pos := fun p => input.fileMap.toPosition p
            for cmd in cmds do
              for stx in cmd.topDown do
                if let some r := stx.getRange? then
                  let a := pos r.start
                  let b := pos r.stop
                  IO.println s!"{a.line}:{a.column+1}-{b.line}:{b.column+1}"
          if let marker :: _ := args then IO.println marker

        unsafe def main (args : List String) : IO Unit := do
          let source ← (← IO.getStdin).readToEnd
          enableInitializersExecution
          let core ← importModules #[{ module := `Init }] {} (loadExts := true)
          verifySource core source args
    """)

    @staticmethod
    def _interpret_output(rc: int | None, out: bytes, cwd: Path, check: tuple[str, bool]) -> CompileLean.Result:
        marker, syntax = check
        if rc is None:
            return "timeout", "Lean timed out"
        diagnostics = TypeAdapter(CompileLean.Diagnostics).validate_python(out)
        if rc not in (0, 1) or (rc and "error" not in diagnostics and diagnostics & {"storage", "launch"}):
            return "infra", f"Lean compiler unavailable (exit {rc})"
        if "truncated" in diagnostics:
            return "fail", "Lean output truncated"
        prefix = str(cwd)
        text = out.decode(errors="replace").replace(prefix + "/", "").replace(prefix, ".").strip()
        if rc:
            return "fail", text or f"Lean failed with exit code {rc}"
        if syntax and text.endswith("\n" + marker):
            return "ok", text.removesuffix("\n" + marker)
        if text == marker and not syntax:
            return "ok", ""
        return "fail", text or f"Lean failed with exit code {rc}"

    @staticmethod
    def _verify(source: str, timeout: float, syntax: bool) -> CompileLean.Result:
        assert type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0, "timeout must be positive and finite"
        marker = token_hex(16)
        try:
            with Sandbox(temporary=True, timeout=timeout) as work:
                (work.cwd / "Verify.lean").write_text(VerifyLeanDefs._verifier, encoding="utf-8")
                rc, out = work(["lean", "--run", "Verify.lean", marker, *(["--syntax"] if syntax else [])], timeout, stdin=source.encode())
                cwd = work.cwd
        except (AssertionError, OSError):
            return "infra", "Lean compiler unavailable"
        return VerifyLeanDefs._interpret_output(rc, out, cwd, (marker, syntax))

    @staticmethod
    @overload
    def __new__(cls: type[Tool], source: str, timeout: float = 180, *, syntax: Literal[True]) -> _Syntax: ...

    @staticmethod
    @overload
    def __new__(cls: type[Tool], source: str, timeout: float = 180, *, syntax: Literal[False] = False) -> CompileLean.Result: ...

    def __new__(cls: type[Tool], source: str, timeout: Annotated[float, Field(strict=True, gt=0, le=600)] = _default_timeout, *, syntax: bool = False) -> CompileLean.Result | _Syntax:
        assert type(syntax) is bool, "syntax must be a bool"
        status, output = VerifyLeanDefs._verify(source, timeout, syntax)
        if not syntax:
            return status, output
        assert status != "infra", output
        if status != "ok":
            return output, (), ()
        starts, *ranges = output.splitlines()
        if not re.fullmatch(r"[0-9]+(?: [0-9]+)*", starts) or not ranges or not all(re.fullmatch(r"\d+:\d+-\d+:\d+", span) for span in ranges):
            return "invalid Lean syntax evidence", (), ()
        return "", tuple(map(int, starts.split())), tuple(dict.fromkeys(ranges))


class VerifyLeanTheorem(Tool):
    _description = "Verify a core Lean 4 proof against a goal specification in isolation using separate .olean compilation and kernel replay. Core Lean Init only. If name is given, verifies that exact theorem; otherwise verifies every declaration in goal with no unsafe, partial, or axiom declarations. Returns [status, output] where status is ok, fail, timeout, or infra."
    _default_timeout = 300
    _lean_command = ("env", "LEAN_NUM_THREADS=1", "lean", "-j", "1")
    _olean_template = cleandoc("""
        set_option autoImplicit false
        {source}
    """)
    _certificate_verifier = cleandoc("""
        import Lean.Replay
        import Lean.Util.CollectAxioms

        open Lean

        unsafe def main (args : List String) : IO Unit := do
          let target? := args.head?.map String.toName
          let (goal, _) ← readModuleData "Goal.olean"
          let (proof, _) ← readModuleData "Proof.olean"
          let mut declarations : Std.HashMap Name ConstantInfo := {}
          for info in proof.constants do
            if target?.isNone then
              if info.isUnsafe || info.isPartial then
                throw <| IO.userError s!"unsafe declaration: {info.name}"
              if info.isAxiom then
                throw <| IO.userError s!"unexpected axiom: {info.name}"
            declarations := declarations.insert info.name info
          let core ← importModules #[{ module := `Init }] {}
          let kernel ← core.toKernelEnv.replay declarations

          let targets ← match target? with
          | some name =>
            let some wanted := goal.constants.find? (·.name == name)
              | throw <| IO.userError s!"the statement declares no theorem {name}"
            unless wanted.type.getUsedConstants.all core.contains do
              throw <| IO.userError "the statement needs helper definitions, e.g. from match"
            let some (.thmInfo proved) := kernel.find? name
              | throw <| IO.userError s!"it wrote no theorem {name}"
            unless proved.toConstantVal == wanted.toConstantVal do
              throw <| IO.userError "it changed the statement"
            pure #[name]
          | none =>
            if goal.constants.isEmpty then
              throw <| IO.userError "goal declares no declarations"
            for wanted in goal.constants do
              let some actual := kernel.find? wanted.name
                | throw <| IO.userError s!"missing declaration: {wanted.name}"
              let same := match wanted, actual with
                | .defnInfo lhs, .defnInfo rhs => lhs == rhs
                | .axiomInfo lhs, .thmInfo rhs => lhs.toConstantVal == rhs.toConstantVal
                | .thmInfo lhs, .thmInfo rhs => lhs.toConstantVal == rhs.toConstantVal
                | _, _ => false
              unless same do
                throw <| IO.userError s!"changed declaration: {wanted.name}"
            pure proof.constNames
          let collect : CoreM (Array Name) := targets.flatMapM collectAxioms
          let (axioms, _) ← collect.toIO { fileName := "Proof.olean", fileMap := default } { env := .ofKernelEnv kernel }
          for axiomName in axioms do
            unless [``propext, ``Classical.choice, ``Quot.sound].contains axiomName do
              throw <| IO.userError s!"disallowed axiom: {axiomName}"
    """)

    @staticmethod
    def _validate_result(rc: int | None, out: bytes, cwd: Path) -> CompileLean.Result:
        if rc is None:
            return "timeout", "Lean timed out"
        diagnostics = TypeAdapter(CompileLean.Diagnostics).validate_python(out)
        if rc not in (0, 1) or (rc and "error" not in diagnostics and diagnostics & {"storage", "launch"}):
            return "infra", f"Lean compiler unavailable (exit {rc})"
        if "truncated" in diagnostics:
            return "fail", "Lean output truncated"
        if rc:
            prefix = str(cwd)
            text = out.decode(errors="replace").replace(prefix + "/", "").replace(prefix, ".").strip()
            return "fail", text or f"Lean failed with exit code {rc}"
        return "ok", ""

    @staticmethod
    def _compile_olean(source: str, target: Path, deadline: float, limit: float) -> CompileLean.Result:
        rem = deadline - monotonic()
        if rem <= 0:
            return "timeout", "Lean timed out"
        try:
            with Sandbox(temporary=True) as work:
                artifact = work.cwd / target.name
                stdin = (VerifyLeanTheorem._olean_template.format(source=source) + "\n").encode()
                argv = [*VerifyLeanTheorem._lean_command, "-o", str(artifact), "--stdin"]
                rc, out = work(argv, min(limit, rem), stdin=stdin, restore_permissions=True)
                status, msg = VerifyLeanTheorem._validate_result(rc, out, work.cwd)
                if status != "ok":
                    return status, msg
                if artifact.is_symlink() or not artifact.is_file() or not os.access(artifact, os.R_OK):
                    return "fail", f"invalid {target.name} artifact"
                shutil.copyfile(artifact, target)
        except (AssertionError, OSError):
            return "infra", "Lean compiler unavailable"
        return "ok", ""

    def __new__(cls, source: str, *, goal: str, name: str | None = None, timeout: Annotated[float, Field(strict=True, gt=0, le=600)] = _default_timeout) -> CompileLean.Result:
        assert type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0, "timeout must be positive and finite"
        assert name is None or (isinstance(name, str) and name.strip() and "\0" not in name), "name must not be blank"
        deadline = monotonic() + timeout
        try:
            with Sandbox(temporary=True, timeout=timeout) as work:
                status, msg = cls._compile_olean(source, work.cwd / "Proof.olean", deadline, 120 if name else 45)
                if status != "ok":
                    return status, msg
                status, msg = cls._compile_olean(goal, work.cwd / "Goal.olean", deadline, 300 if name else 45)
                if status != "ok":
                    return status, msg
                rem = deadline - monotonic()
                if rem <= 0:
                    return "timeout", "Lean timed out"
                (work.cwd / "Verify.lean").write_text(cls._certificate_verifier, encoding="utf-8")
                argv = [*cls._lean_command, "--run", "Verify.lean", *([name] if name else [])]
                work.deadline = deadline
                rc, out = work(argv, min(300 if name else 180, rem))
                cwd = work.cwd
        except (AssertionError, OSError):
            return "infra", "Lean compiler unavailable"
        return cls._validate_result(rc, out, cwd)
