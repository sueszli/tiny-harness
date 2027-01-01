from collections.abc import Callable, Iterable
from typing import Annotated

from pydantic import Field

from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.tool import Tool


class Read(Tool):
    _description = "Read a UTF-8 text file up to 10 MiB. Returns up to limit lines starting at line offset (1-indexed)."

    _excluded_parameters = ("record_read", "_split_output")

    RecordRead = Callable[[str, list[str], Iterable[int]], None]

    @staticmethod
    def _slice(path: str, text: str, offset: int, limit: int, record_read: RecordRead | None, split_output: Callable[[str], tuple[str, str, str] | None] | None) -> str:
        lines = text.removesuffix("\n").split("\n") if text else []
        start = max(offset, 1) - 1
        assert start == 0 or start < len(lines), f"offset {offset} is past the last line {len(lines)}"
        end = min(len(lines), start + limit)
        shown = "\n".join(lines[start:end])
        if end < len(lines):
            shown += f"\n[{len(lines) - end} more lines, use offset={end + 1}]"
        if record_read is not None:
            covered: Iterable[int] = range(start + 1, end + 1)
            if split_output is not None and (parts := split_output(shown)) is not None:
                head, _, tail = parts
                tail_lines = max(tail.count("\n") - (end < len(lines)), 0)
                covered = (*range(start + 1, start + head.count("\n") + 1), *range(end - tail_lines + 1, end + 1))
            record_read(path, lines, covered)
        return shown

    def __new__(cls, path: str, offset: int = 1, limit: Annotated[int, Field(ge=1)] = 2000, *, sandbox: Sandbox, record_read: RecordRead | None = None, _split_output: Callable[[str], tuple[str, str, str] | None] | None = None) -> str:
        return Read._slice(path, sandbox(path), offset, limit, record_read, _split_output)
