import importlib
import re
import time
from inspect import cleandoc
from typing import Annotated

from lark import Lark, UnexpectedInput
from pydantic import AfterValidator, BeforeValidator, TypeAdapter, ValidationError, ValidationInfo

from tiny_harness.agents.agent import Agent
from tiny_harness.llms.model import Model
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.edit import Edit
from tiny_harness.tools.read import Read
from tiny_harness.tools.run_lean import CompileLean
from tiny_harness.tools.run_velvet import CompileVelvet, EvalVelvet, VerifyVelvet
from tiny_harness.tools.write import Write


class VelvetAuthor(Agent):
    _description = "Write and verify a Velvet method for a programming prompt. Provide either a method name or a signature that declares the method name. With neither, the method name is solve. In signature mode, return null for a rejected candidate."
    _guidance = cleandoc("""
        Unrelated example of Velvet syntax (do not include it in Program.lean):
        ```lean
        import Velvet

        method syntaxExample (ignored : Int) returns (r : Int)
          requires ignored ≥ 0
          ensures r = 0
        do
          return 0

        prove_correct syntaxExample by
          velvet_vcgen [syntaxExample] with finish
        ```
    """)

    _declarations = r"method|prove_correct|import|def|theorem|lemma|example|axiom|unsafe|partial|native_decide|run_tac|sorryAx|syntax|macro\w*|elab\w*|notation|attribute|set_option|(?:builtin_)?initialize|instance|namespace|section|end|open|opaque|abbrev|structure|inductive|mutual|extern|implemented_by|panic|export|scoped|variable|universe|infix[lr]?|prefix|postfix|register_option|declare_syntax_cat"
    _unsupported = r"#(?!\[)|[«»`]|/-|-/|[^\S \t\n]"

    @staticmethod
    def _validate_fragment(text: str) -> str:
        forbidden = rf'["\\]|{VelvetAuthor._unsupported}|\b(?:{VelvetAuthor._declarations})\b'
        assert not re.search(forbidden, text), "unsupported Velvet fragment"
        assert all(not line.strip() or line.rstrip() == "do" or line.startswith((" ", "\t", "prove_correct")) for line in text.splitlines()[1:]), "unsupported Velvet fragment"
        return text

    type Fragment = Annotated[str, AfterValidator(_validate_fragment)]

    _header = Lark(
        cleandoc(r"""
        start: _IMPORT signature (CLAUSE | ":="? DO) _REST?
        signature: /method(?=\s)/ WORD+
        _IMPORT: /\s*import[ \t]+Velvet[ \t]*\n/
        WORD: /(?:(?!:=)\S)+/
        CLAUSE.2: /(?:requires|ensures)\b/
        DO.2: /do\b/
        _REST: /.+/s
        %ignore /\s+/
        """),
        parser="lalr",
        propagate_positions=True,
    )

    @staticmethod
    def _suffix(body: str, signature: str) -> str | None:
        try:
            header = next(VelvetAuthor._header.parse(body).find_data("signature")).meta
        except UnexpectedInput:
            return None
        if body[header.start_pos : header.end_pos].split() != signature.split():
            return None
        return body[header.end_pos :]

    @staticmethod
    def _parse_contract(body: str, info: ValidationInfo) -> str | None:
        signature = info.context
        assert isinstance(signature, str)
        text = VelvetAuthor._suffix(body, signature)
        if text is None:
            return None
        if not (split := re.search(r"(?<![\w'.])do(?![\w'])", text)):
            return None
        clauses = text[: split.start()].rstrip().removesuffix(":=").rstrip()
        if clauses.strip() and not re.match(r"\s+(?:requires|ensures)\b", clauses):
            return None
        return "\n".join([signature.strip(), *(line.rstrip() for line in clauses.splitlines() if line.strip())])

    type Contract = Annotated[str | None, BeforeValidator(_parse_contract)]

    _examples = Lark(
        cleandoc(r"""
        start: arguments "=" term+ ":=" "by" _PROOF?
        arguments: term+
        term: ATOM | "(" (term | "=")* ")"
        ATOM: /[^()\s=:]+/
        _PROOF: /.+/
        %ignore /[ \t]+/
        """),
        parser="lalr",
        propagate_positions=True,
    )

    @staticmethod
    def _parse_examples(tests: str, info: ValidationInfo) -> tuple[list[str], list[str]]:
        prefix = f"example : {info.context} "
        guards = [line for line in tests.splitlines() if line.startswith(prefix)]
        arguments = []
        for guard in guards:
            text = guard.removeprefix(prefix)
            try:
                tree = VelvetAuthor._examples.parse(text)
            except UnexpectedInput:
                continue
            span = next(tree.find_data("arguments")).meta
            arguments.append(text[span.start_pos : span.end_pos])
        return guards, arguments

    type Examples = Annotated[tuple[list[str], list[str]], BeforeValidator(_parse_examples)]

    @staticmethod
    def _parse_candidate(source: str, info: ValidationInfo) -> tuple[str, str | None]:
        candidate = TypeAdapter(EvalVelvet.Source).validate_python(source.replace("\r\n", "\n"))
        boundary = re.search(r"^[ \t]*prove_correct\b", candidate, re.M)
        body, proof = (candidate[: boundary.start()], candidate[boundary.start() :]) if boundary else (candidate, "")
        signature = info.context
        if signature is None:
            return body, None
        declaration = signature.split(maxsplit=2)
        text = VelvetAuthor._suffix(body, signature)
        assert text is not None, "missing or mismatched method signature"
        VelvetAuthor._validate_fragment(text)
        if proof:
            if not re.match(rf"prove_correct\s+{re.escape(declaration[1])}\s+by\b", proof):
                return body, None
            try:
                VelvetAuthor._validate_fragment(proof.removeprefix("prove_correct"))
            except AssertionError:
                return body, None
        return body, proof

    type Candidate = Annotated[tuple[str, str | None], BeforeValidator(_parse_candidate)]

    @staticmethod
    def _read_program(sandbox: Sandbox) -> tuple[str, str | None]:
        path = sandbox.cwd / "Program.lean"
        try:
            if path.is_symlink() or not path.is_file():
                return "", "writer did not leave a regular Program.lean file"
            limit = 10 << 20
            with path.open("rb") as artifact:
                data = artifact.read(limit + 1)
            if len(data) > limit:
                return "", "Program.lean is too large"
            return data.decode().replace("\r\n", "\n").replace("\r", "\n"), None
        except (FileNotFoundError, PermissionError):
            return "", "cannot read the generated Program.lean file"
        except UnicodeDecodeError:
            return "", "Program.lean is not UTF-8"

    @staticmethod
    def _write(prompt: str, method: str, *, model: Model) -> tuple[str | None, str | None]:
        assert VelvetAuthor.max_seconds > 0, "max_seconds must be positive"
        status, output = CompileLean(VerifyVelvet.VERIFIER + "\n", timeout=120)
        assert status == "ok", f"Lean could not elaborate the contract verifier ({status}): {output[-2000:]}"
        task = cleandoc("""
            {prompt}

            Write the solution in Program.lean with `import Velvet`. Declare `method {method}` with a `returns` clause and its contracts at top level without a namespace, given, or custom monad. Indent the contract clauses, then put `do` on its own line. Prove it with `prove_correct {method} by`, using `velvet_vcgen [{method}] with finish` if helpful. You may use compile_velvet (source), verify_velvet (source and method {method}), and eval_velvet (source, method {method}, and args) during editing. Pass the complete file source, not a path, and verify the final contract with verify_velvet. Each tool call has a 120-second limit. Do not use sorry or axioms.

            {guidance}
        """).format(prompt=prompt, method=method, guidance=VelvetAuthor._guidance)
        with Sandbox(temporary=True) as sandbox:
            stop_reason, timeout = VelvetAuthor._write_source(task, sandbox=sandbox, model=model, max_seconds=VelvetAuthor.max_seconds)
            if timeout is not None:
                return None, timeout
            source, error = VelvetAuthor._read_program(sandbox)
        if error is not None:
            return None, stop_reason + error
        if not source.strip():
            return None, stop_reason + "Program.lean is empty"
        return source, None

    @staticmethod
    def _write_source(task: str, *, sandbox: Sandbox, model: Model, max_seconds: float) -> tuple[str, str | None]:
        execution_loop = importlib.import_module("tiny_harness.main").ExecutionLoop
        stop_reason = ""
        deadline = time.monotonic() + max_seconds
        for step in execution_loop(model, task, sandbox, max_steps=12, tools=(Write, Read, Edit, CompileVelvet, VerifyVelvet, EvalVelvet)):
            calls = () if step.harness_error else zip(step.reply.calls, step.outputs, strict=True)
            for (name, _), output in calls:
                assert name == Read.name or not output.startswith(("error: sandbox failed to start:", "error: sandbox teardown did not finish", '["infra",')), output
            if step.error:
                stop_reason = f"{step.error}\n"
            if time.monotonic() > deadline:
                return stop_reason, "Program writing timed out"
        return stop_reason, None

    @staticmethod
    def _resolve_target(prompt: str, method: str | None, signature: str | None) -> tuple[str, str]:
        assert prompt.strip(), "prompt must not be blank"
        if signature is not None:
            assert method is None, "provide either method or signature"
            declaration = signature.split(maxsplit=2)
            assert len(declaration) >= 2 and declaration[0] == "method", "signature must declare a method name"
            method = declaration[1]
            prompt = f"{prompt}\n\nUse exactly this signature:\n{signature}"
        elif method is None:
            method = "solve"
        assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_']*", method), f"invalid method name: {method!r}"
        return prompt, method

    def __new__(cls, prompt: str, method: str | None = None, *, model: Model, signature: str | None = None) -> str | None:
        prompt, method = cls._resolve_target(prompt, method, signature)
        source, error = cls._write(prompt, method, model=model)
        if signature is not None:
            if source is None:
                return None
            try:
                body, proof = TypeAdapter(cls.Candidate).validate_python(source, context=signature)
            except ValidationError:
                return None
            if proof is None:
                return None
            status, output = VerifyVelvet(body + proof, method)
            assert status in ("ok", "fail", "timeout"), f"velvet infra error ({status}): {output}"
            return source if status == "ok" else None
        assert source is not None, error
        status, output = VerifyVelvet(source, method, workspace=Sandbox)
        assert status == "ok", output
        return source
