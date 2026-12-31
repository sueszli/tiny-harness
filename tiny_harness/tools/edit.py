from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.tool import Tool


class Edit(Tool):
    _description = "Replace old_text with new_text in a file. old_text must match exactly once, including whitespace. Use it for precise changes."

    def __new__(cls, path: str, old_text: str, new_text: str, *, sandbox: Sandbox) -> str:
        assert old_text, "old_text is empty. use write for whole files"
        text = sandbox(path)
        assert text.count(old_text) == 1, f"old_text matches {text.count(old_text)} times. need one match"
        sandbox(path, content=text.replace(old_text, new_text))
        return f"edited {path}"
