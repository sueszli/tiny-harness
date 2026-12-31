import json

from markdown_it import MarkdownIt

from tiny_harness.agents.agent import Agent
from tiny_harness.llms.model import Model
from tiny_harness.tools.run_lean import VerifyLeanDefs


class LeanAuthor(Agent):
    _description = "Formalize text as standalone core Lean 4 definitions. Return the first verified draft or diagnostics from four attempts. Verification checks safety and compilation, not semantic fidelity."
    max_steps = 4

    @staticmethod
    def _unwrap_reply(raw: str) -> str:
        if not raw.startswith("{"):
            return raw
        try:
            envelope = json.loads(raw)
        except (ValueError, RecursionError):
            envelope = None
        match envelope:
            case {"content": str(answer), "calls": []} if len(envelope) == 2:
                return answer.strip()
            case {"content": _} | {"calls": _}:
                assert False, "invalid model reply envelope"
        return raw

    @staticmethod
    def _extract_lean(raw: str) -> tuple[str, str]:
        tokens = MarkdownIt("zero").enable("fence").parse(raw + "\n") if "\0" not in raw else []
        blocks = [t.content for t in tokens if t.type == "fence" and t.info.strip().lower() in ("lean", "lean4") and t.map and t.map[1] - t.map[0] == t.content.count("\n") + 2]
        code = blocks[-1].strip() if blocks else ""
        if code:
            return code, ""
        return "", "Lean artifact is empty" if blocks else "reply contained no ```lean block"

    @staticmethod
    def _retry_messages(base: list[dict[str, str]], code: str, raw: str, error: str) -> list[dict[str, str]]:
        attempt = f"```lean\n{code[-2000:]}\n```" if code else raw[-2000:]
        if not attempt:
            return base.copy()
        return [*base, {"role": "assistant", "content": attempt}, {"role": "user", "content": f"Lean rejected it:\n{error[-1000:]}\nReturn the complete corrected Lean definitions in a ```lean block."}]

    def __new__(cls, text: str, *, model: Model) -> str:
        text = text.strip()
        assert text, "text must not be blank"
        prompt = "Formalize the text in one ```lean block. Use only standalone core Lean 4 def, abbrev, structure or inductive declarations. No imports, commands, modifiers, attributes, sorry, admit or axioms."
        base = [{"role": "system", "content": prompt}, {"role": "user", "content": text}]
        messages = base
        errors: list[str] = []
        for i in range(1, cls.max_steps + 1):
            reply, error = model(messages, [])
            assert error is None, error
            assert not reply.calls, "unexpected tool calls"
            raw = cls._unwrap_reply(reply.content.strip())
            code, error = cls._extract_lean(raw)
            if code:
                status, error = VerifyLeanDefs(code, timeout=300)
                assert status != "infra", error
                if status == "ok":
                    return f"definitions compiled:\n{code}"
            errors.append(f"try {i}: {error}")
            messages = cls._retry_messages(base, code, raw, error)
        return "no compiling definitions\n\n" + "\n\n".join(errors)
