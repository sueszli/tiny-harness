from typing import Annotated

from pydantic import StringConstraints

from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.tool import Tool


class Compact(Tool):
    _description = "Clear your context to free room, before it fills up. Afterwards you see only the system prompt, the task and your summary, nothing else from before. The files on disk stay as they are. Write the summary as a handoff note to yourself, since it is all you will have: the goal, the current state of the work and the files, what you tried that failed and why, and the next step. Afterwards, go on from the note. Do not quote tool call markup in the summary. Call compact alone, not together with other tools."

    def __new__(cls, summary: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20000)], *, sandbox: Sandbox) -> str:
        return f"Handoff note. Earlier context was compacted. Files are unchanged.\n\n{summary}"
