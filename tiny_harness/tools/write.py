from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.tool import Tool


class Write(Tool):
    _description = "Write content to a file. Creates parent directories and overwrites existing files. Use it only for new files or complete rewrites."

    def __new__(cls, path: str, content: str, *, sandbox: Sandbox) -> str:
        sandbox(path, content=content)
        return f"wrote {len(content)} characters to {path}"
