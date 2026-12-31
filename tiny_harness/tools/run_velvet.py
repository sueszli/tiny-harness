import math
import os
import re
from collections.abc import Callable
from contextlib import AbstractContextManager
from inspect import cleandoc
from io import BytesIO
from secrets import token_hex
from time import monotonic
from typing import Annotated, Final, Literal, overload

from pydantic import AfterValidator, Field, StrictBool, StrictInt, TypeAdapter

from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.run_lean import CompileLean
from tiny_harness.tools.tool import Tool


class CompileVelvet(Tool):
    type Workspace = Callable[[dict[str, str]], AbstractContextManager[Sandbox]]

    _description = "Compile a Velvet .lean file in a fresh sandbox with Lean and Velvet. Validates compilation without verifying method contracts. Rejects sorry. Returns [status, output] where status is ok, fail, timeout, or infra."
    _excluded_parameters = ("artifact", "workspace")

    @staticmethod
    def _compile_module(source: str, *, timeout_seconds: float, workspace: Workspace | None = None) -> tuple[CompileLean.Result, bytes | None]:
        with workspace({"Program.lean": source}) if workspace is not None else Sandbox(temporary=True, prefix="run-velvet-") as compiled:
            if workspace is None:
                (compiled.cwd / "Program.lean").write_text(source, encoding="utf-8")
            code, output = compiled(["lean", "-o", "Program.olean", "Program.lean"], timeout_seconds, restore_permissions=True)
            if code is None:
                return ("timeout", "Lean timed out compiling Program.lean"), None
            diagnostics = TypeAdapter(CompileLean.Diagnostics).validate_python(output)
            if code not in (0, 1) or (code and "error" not in diagnostics and diagnostics & {"storage", "launch"}):
                return ("infra", f"Lean compiler unavailable (exit {code})"), None
            if not code and "truncated" in diagnostics:
                return ("infra", "Lean output truncated"), None
            prefix = str(compiled.cwd)
            text = output.decode(errors="replace").replace(prefix + "/", "").replace(prefix, ".")
            if code or "sorry" in diagnostics:
                return ("fail", text.strip() or f"Lean exited with code {code} compiling Program.lean"), None
            try:
                program = CompileVelvet._read_artifact(compiled)
            except (FileNotFoundError, PermissionError):
                return ("infra", "cannot read the generated Program.olean file"), None
            if program is None:
                return ("infra", "Lean did not produce a regular Program.olean file"), None
            return ("ok", text.strip()), program

    @staticmethod
    def _read_artifact(compiled: Sandbox) -> bytes | None:
        artifact = compiled.cwd / "Program.olean"
        if artifact.is_symlink() or not artifact.is_file() or not os.access(artifact, os.R_OK):
            return None
        return artifact.read_bytes()

    def __new__(cls, source: str, timeout: Annotated[float, Field(strict=True, gt=0, le=600)] = 120, *, artifact: BytesIO | None = None, workspace: Workspace | None = None) -> CompileLean.Result:
        assert type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0, "timeout must be positive and finite"
        try:
            result, program = cls._compile_module(source, timeout_seconds=timeout, workspace=workspace)
        except (AssertionError, OSError):
            return "infra", "Lean compiler unavailable"
        if artifact is not None and program is not None:
            artifact.write(program)
        return result


class VerifyVelvet(Tool):
    _description = "Compile a Velvet .lean file and verify the named method's contract in a fresh sandbox with Lean and Velvet. The contract proof is replayed in the Lean kernel using only propext, Classical.choice, and Quot.sound. Returns [status, output] where status is ok, fail, timeout, or infra."
    _excluded_parameters = ("artifact", "workspace")
    VERIFIER: Final = cleandoc(r"""
        import Lean
        import Lean.Replay
        import Lean.Util.CollectAxioms
        import Std
        import Velvet
        open Lean Meta

        unsafe def main (args : List String) : IO UInt32 := do
          let name := args.head!.toName
          let base ← importModules #[{ module := `Lean }, { module := `Std }, { module := `Velvet }] {}
          try
            let (program, _) ← readModuleData "Program.olean"
            let declarations : Std.HashMap Name ConstantInfo := .ofList (program.constNames.zip program.constants).toList
            let env ← base.toKernelEnv.replay declarations
            let proofName := name ++ `spec
            let some (.thmInfo proof) := env.find? proofName
              | throw <| .userError s!"no verified theorem {proofName}"
            let some (.defnInfo triple) := env.find? (name ++ `spec_triple)
              | throw <| .userError s!"no contract for method {name}"
            let verifyContract : MetaM Bool := do
              let levels ← triple.levelParams.mapM fun _ => mkFreshLevelMVar
              let expected ← lambdaTelescope (triple.value.instantiateLevelParams triple.levelParams levels) fun params body =>
                mkForallFVars params body
              let body := expected.getForallBody
              let program := body.getAppArgs[body.getAppNumArgs - 5]?
              return body.isAppOf ``Std.WP.Triple && program.any (fun e => e.getAppFn.isConstOf name) && (← isDefEq expected proof.type)
            let (valid, _) ← verifyContract.run'.toIO { fileName := "Verify.lean", fileMap := default } { env := .ofKernelEnv env }
            unless valid do throw <| .userError s!"{proofName} does not prove the Velvet contract of {name}"
            let axioms := Id.run <| @collectAxioms Id _ ⟨pure (.ofKernelEnv env), fun _ => pure ()⟩ proofName
            unless axioms.all [``propext, ``Classical.choice, ``Quot.sound].contains do
              throw <| .userError s!"the proof uses axioms {axioms}"
            return 0
          catch err =>
            IO.eprintln err
            return 2
    """)

    @staticmethod
    def _valid_name(name: object) -> bool:
        return type(name) is str and all(re.fullmatch(r"[^\W\d][\w'!?]*", part) for part in name.split("."))

    @staticmethod
    def _check_verify(code: int | None, output: bytes, method: str) -> CompileLean.Result:
        if code is None:
            return "timeout", f"Lean timed out verifying the contract of {method}"
        diagnostics = TypeAdapter(CompileLean.Diagnostics).validate_python(output)
        if code not in (0, 2) or (code and "error" not in diagnostics and "launch" in diagnostics):
            return "infra", f"Lean compiler unavailable (exit {code})"
        if "truncated" in diagnostics:
            return ("infra" if code == 0 else "fail"), "Lean output truncated"
        if code:
            return "fail", output.decode(errors="replace").strip() or f"Lean exited with code {code} verifying the contract of {method}"
        return "ok", ""

    def __new__(cls, source: str, method: str, timeout: Annotated[float, Field(strict=True, gt=0, le=600)] = 120, *, artifact: BytesIO | None = None, workspace: CompileVelvet.Workspace | None = None) -> CompileLean.Result:
        assert type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0, "timeout must be positive and finite"
        if not cls._valid_name(method):
            return "fail", "method must be a qualified Lean identifier"
        deadline = monotonic() + timeout
        compiled = BytesIO()
        status, message = CompileVelvet(source, timeout, artifact=compiled, workspace=workspace)
        if status != "ok":
            return status, message
        remaining = deadline - monotonic()
        if remaining <= 0:
            return "timeout", f"Lean timed out verifying the contract of {method}"
        try:
            with workspace({"Verify.lean": cls.VERIFIER}) if workspace is not None else Sandbox(temporary=True, prefix="run-velvet-") as work:
                if workspace is None:
                    (work.cwd / "Verify.lean").write_text(cls.VERIFIER, encoding="utf-8")
                (work.cwd / "Program.olean").write_bytes(compiled.getvalue())
                code, output = work(["lean", "--run", "Verify.lean", method], remaining)
        except (AssertionError, OSError):
            return "infra", "Lean compiler unavailable"
        status, message = cls._check_verify(code, output, method)
        if status == "ok" and artifact is not None:
            artifact.write(compiled.getvalue())
        return status, message


class EvalVelvet(Tool, tool_schema="_eval_method"):
    @staticmethod
    def _mask_comments(source: str) -> str:
        out: list[str] = []
        for kind, text in TypeAdapter(CompileLean.Tokens).validate_python(source):
            match kind:
                case "unclosed":
                    return "".join(out) + "/-"
                case "block" | "line":
                    text = "".join("\n" if c == "\n" else " " for c in text)
            out.append(text)
        return "".join(out)

    type Source = Annotated[str, AfterValidator(_mask_comments)]

    type SuiteResult = tuple[CompileLean.Status | Literal["compile_fail", "compile_timeout"], str]

    _description = "Evaluate a Velvet method on strict integer and boolean literal arguments in a fresh sandbox. Strips prove_correct so evaluation runs independently of proof correctness, verifies preconditions with standard axioms only, and returns machine-readable output only. Pass [] for a nullary method. Returns [status, output] where status is ok, fail, timeout, or infra."
    TEMPLATE: Final = (
        cleandoc(r"""
        import Lean.Util.CollectAxioms
        import Program
        open Velvet.Testing

        set_option linter.unusedSimpArgs false in
        private def inputDecision : testing_decision_type% {name} pre := by
          first
          | prepare_testing_decisions
            all_goals (try simp only [Named.mk, Lean.Order.ofProp_prop_eq, Lean.Order.meet_prop_eq_and])
            all_goals (infer_aux_decidable_with_heuristics; infer_instance)
            done
          | exact {name}.preDecidable

        open Lean in
        #eval show CoreM Unit from do
          let axioms ← collectAxioms ``inputDecision
          unless axioms.all [``propext, ``Classical.choice, ``Quot.sound].contains do
            throwError "precondition decision uses unsupported axioms"
          match inputDecision{arguments} with
          | .isFalse _ => {on_false}
          | .isTrue _ =>
            {on_true}
    """)
        + "\n"
    )
    _test_template = cleandoc("""
        import Velvet
        import Program
        namespace UnitTests
        {tests}
        end UnitTests
    """)
    _on_false = 'throwError "input does not meet the requires clauses of {method}"'
    _on_true = r'_root_.Lean.Core.liftIOCore <| _root_.IO.println ("{marker}\n" ++ _root_.reprStr ({name}{arguments}) ++ "\n{marker}")'

    @staticmethod
    def _quote_name(name: object) -> str | None:
        if type(name) is not str:
            return None
        parts = name.split(".")
        if not all(re.fullmatch(r"[^\W\d][\w'!?]*", part) for part in parts):
            return None
        return "_root_." + ".".join(f"«{part}»" for part in parts)

    @staticmethod
    def _strip_proofs(source: str) -> str:
        masked = EvalVelvet._mask_comments(source.replace("\r\n", "\n").replace("\r", "\n"))
        return re.sub(r"(?ms)^[ \t]*prove_correct\b.*?(?=^[ \t]*(?:method|def|abbrev|theorem|lemma|structure|inductive|namespace|section|end|open|variable|set_option|instance|class|mutual|attribute|prove_precondition_decidable_for)\b|\Z)", "", masked)

    @staticmethod
    def _parse_eval_output(code: int | None, output: bytes, method: str, marker: str) -> CompileLean.Result:
        if code is None:
            return "timeout", f"Lean timed out evaluating {method}"
        diagnostics = TypeAdapter(CompileLean.Diagnostics).validate_python(output)
        if code not in (0, 1) or (code and "error" not in diagnostics and diagnostics & {"storage", "launch"}):
            return "infra", f"Lean compiler unavailable (exit {code})"
        if "truncated" in diagnostics:
            return "fail", "Lean output truncated"
        text = output.decode(errors="replace")
        chunks = re.split(rf"^{marker}\n", text, flags=re.M)
        if code == 0 and len(chunks) == 3:
            return "ok", chunks[1].removesuffix("\n")
        diagnostic = "".join(chunks).strip()
        if code != 0:
            return "fail", diagnostic or f"Lean exited with code {code} evaluating {method}"
        return "fail", "\n".join(filter(None, ("Lean did not produce an evaluation result", diagnostic)))

    @staticmethod
    def _eval_method(source: str, method: str, args: tuple[StrictInt | StrictBool, ...], timeout: Annotated[float, Field(strict=True, gt=0, le=600)] = 120) -> CompileLean.Result:
        name = EvalVelvet._quote_name(method)
        if name is None:
            return "fail", "evaluation requires a qualified Lean identifier"
        if type(args) is not tuple or any(type(arg) not in (int, bool) for arg in args):
            return "fail", "evaluation args must be a tuple of integer and boolean literals"
        arguments = "".join(f" _root_.Bool.{str(arg).lower()}" if type(arg) is bool else f" ({arg:#x})" for arg in args)
        deadline = monotonic() + timeout
        program = BytesIO()
        status, msg = CompileVelvet(EvalVelvet._strip_proofs(source), timeout, artifact=program)
        if status != "ok":
            return status, msg
        rem = deadline - monotonic()
        if rem <= 0:
            return "timeout", f"Lean timed out evaluating {method}"
        marker = token_hex(16)
        evaluation = EvalVelvet.TEMPLATE.format(name=name, arguments=arguments, on_false=EvalVelvet._on_false.format(method=method), on_true=EvalVelvet._on_true.format(marker=marker, name=name, arguments=arguments))
        try:
            with Sandbox(temporary=True, prefix="run-velvet-") as work:
                (work.cwd / "Program.olean").write_bytes(program.getvalue())
                (work.cwd / "Eval.lean").write_text(evaluation, encoding="utf-8")
                code, output = work(["env", "LEAN_PATH=.", "lean", "Eval.lean"], rem)
        except (AssertionError, OSError):
            return "infra", "Lean compiler unavailable"
        return EvalVelvet._parse_eval_output(code, output, method, marker)

    @staticmethod
    def _parse_test_output(code: int | None, output: bytes, prefix: str) -> SuiteResult:
        if code is None:
            return "timeout", "Lean timed out running tests"
        diagnostics = TypeAdapter(CompileLean.Diagnostics).validate_python(output)
        storage_failure = code == 1 and "storage" in diagnostics
        launch_failure = code != 0 and "launch" in diagnostics
        if code not in (0, 1, 2) or storage_failure or launch_failure:
            return "infra", f"Lean compiler unavailable (exit {code})"
        if code in (0, 2) and "truncated" in diagnostics:
            return "infra", "Lean output truncated"
        text = output.decode(errors="replace").replace(prefix + "/", "").replace(prefix, ".").strip()
        if code or b"PANIC" in output:
            return "fail", text or f"Lean exited with code {code} running tests"
        return "ok", text

    @staticmethod
    def _eval_tests(source: str, tests: str, timeout: float) -> SuiteResult:
        assert type(tests) is str and tests.strip(), "tests must not be blank"
        program = BytesIO()
        status, msg = CompileVelvet(EvalVelvet._strip_proofs(source), timeout, artifact=program)
        if status == "fail":
            return "compile_fail", msg
        if status == "timeout":
            return "compile_timeout", msg
        if status == "infra":
            return "infra", msg
        script = EvalVelvet._test_template.format(tests=tests) + "\n"
        try:
            with Sandbox(temporary=True, prefix="run-velvet-") as work:
                (work.cwd / "Program.olean").write_bytes(program.getvalue())
                (work.cwd / "Tests.lean").write_text(script, encoding="utf-8")
                code, output = work(["env", "LEAN_PATH=.", "lean", "Tests.lean"], timeout)
                prefix = str(work.cwd)
        except (AssertionError, OSError):
            return "infra", "Lean compiler unavailable"
        return EvalVelvet._parse_test_output(code, output, prefix)

    @staticmethod
    @overload
    def __new__(cls: type[Tool], source: str, method: str, args: tuple[StrictInt | StrictBool, ...], timeout: float = 120) -> CompileLean.Result: ...

    @staticmethod
    @overload
    def __new__(cls: type[Tool], source: str, *, tests: str, timeout: float = 120) -> SuiteResult: ...

    def __new__(cls: type[Tool], source: str, method: str | None = None, args: tuple[StrictInt | StrictBool, ...] | None = None, timeout: float = 120, *, tests: str | None = None) -> CompileLean.Result | SuiteResult:
        assert type(timeout) in (int, float) and math.isfinite(timeout) and timeout > 0, "timeout must be positive and finite"
        if tests is not None:
            assert method is None and args is None, "tests cannot be combined with method or args"
            return EvalVelvet._eval_tests(source, tests, timeout)
        assert method is not None and args is not None, "method and args are required without tests"
        return EvalVelvet._eval_method(source, method, args, timeout)
