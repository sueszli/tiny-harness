from typing import Annotated

from pydantic import Field

from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.tool import Tool


class Bash(Tool):
    _excluded_parameters = ("_max_chars",)
    _description = "Run a shell command in the working directory, inside a sandbox with no network where only the working directory persists. Returns the exit code and the combined stdout and stderr. Background processes are killed when the command returns. Use it to run code, tests and other commands."

    def __new__(cls, command: str, timeout: Annotated[int, Field(gt=0, le=600, description="seconds, at most 600")] = 120, *, sandbox: Sandbox, _max_chars: int = 30000) -> str:
        code, output = sandbox(["bash", "-c", "--", command], timeout, _max_chars - 50)
        text = output.decode(errors="replace")
        if code is None:
            return "\n".join(filter(None, (f"error: timed out after {timeout} seconds", text)))
        return f"exit code {code}\n{text}"
