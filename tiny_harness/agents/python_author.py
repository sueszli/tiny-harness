import json

from markdown_it import MarkdownIt

from tiny_harness.agents.agent import Agent
from tiny_harness.llms.model import Model
from tiny_harness.tools.run_python import RunPython


class PythonAuthor(Agent):
    _description = "Write standalone Python 3 code for a request and execute it in isolation. Return the first draft that executes cleanly or diagnostics from four attempts. Execution checks runtime success, not semantic fidelity."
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
    def _extract_python(raw: str) -> tuple[str, str]:
        tokens = MarkdownIt("zero").enable("fence").parse(raw + "\n") if "\0" not in raw else []
        blocks = [t.content for t in tokens if t.type == "fence" and t.info.strip().lower() in ("python", "python3", "py") and t.map and t.map[1] - t.map[0] == t.content.count("\n") + 2]
        code = blocks[-1].strip() if blocks else ""
        if code:
            return code, ""
        return "", "Python artifact is empty" if blocks else "reply contained no ```python block"

    @staticmethod
    def _retry_messages(base: list[dict[str, str]], code: str, raw: str, error: str) -> list[dict[str, str]]:
        attempt = f"```python\n{code[-2000:]}\n```" if code else raw[-2000:]
        if not attempt:
            return base.copy()
        return [*base, {"role": "assistant", "content": attempt}, {"role": "user", "content": f"Python rejected it:\n{error[-1000:]}\nReturn the complete corrected Python code in a ```python block."}]

    @staticmethod
    def _run_code(code: str) -> tuple[str, str]:
        status, output = RunPython(code)
        assert status != "infra", output or "Python runner unavailable"
        assert status in ("ok", "fail", "timeout"), f"unexpected Python runner status: {status!r}"
        if status == "ok":
            return status, ""
        fallback = "Python execution timed out" if status == "timeout" else "Python execution failed"
        return status, output.strip() or fallback

    def __new__(cls, text: str, *, model: Model) -> str:
        text = text.strip()
        assert text, "text must not be blank"
        prompt = "Write standalone Python 3 code for the request in one ```python block. Use only the Python standard library, with no external files or network, and make sure the script runs cleanly."
        base = [{"role": "system", "content": prompt}, {"role": "user", "content": text}]
        messages = base
        errors: list[str] = []
        for i in range(1, cls.max_steps + 1):
            reply, error = model(messages, [])
            assert error is None, error
            assert not reply.calls, "unexpected tool calls"
            raw = cls._unwrap_reply(reply.content.strip())
            code, error = cls._extract_python(raw)
            if code:
                status, error = cls._run_code(code)
                if status == "ok":
                    return f"python executed:\n{code}"
            errors.append(f"try {i}: {error}")
            messages = cls._retry_messages(base, code, raw, error)
        return "no runnable python\n\n" + "\n\n".join(errors)
