import importlib
from collections.abc import Callable
from functools import partial
from typing import ClassVar

from tiny_harness.llms import model as llm
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.tool import Tool


class Agent(Tool, abstract=True):
    report_key: ClassVar[str | None] = None
    complete_report_limit: ClassVar[int | None] = None
    tools: ClassVar[tuple[type[Tool], ...]] = ()
    max_steps: ClassVar[int]
    max_seconds: ClassVar[float] = 900

    _execute: ClassVar[Callable[[llm.Model, str, dict[str, str], str], str]]

    @staticmethod
    def _run(agent: type["Agent"], model: llm.Model, prompt: str, files: dict[str, str], system: str) -> str:
        execution_loop = importlib.import_module("tiny_harness.main").ExecutionLoop
        with Sandbox(files, prefix=f"{agent.name}-") as work:
            for step in execution_loop(model, prompt, work, agent.max_steps, agent.tools, system_prompt=system):
                assert not step.error, step.error
                if not step.outputs:
                    return str(step.reply)
        assert False, "No final reply"

    def __init_subclass__(cls, *, abstract: bool = False, name: str | None = None, tool_schema: str | None = None) -> None:
        super().__init_subclass__(abstract=abstract, name=name, tool_schema=tool_schema)
        if not abstract and "_execute" in cls.__annotations__:
            cls._execute = partial(Agent._run, cls)

    def __new__(cls, *args: object, **kwargs: object) -> object:
        assert False, f"{cls.__name__} must implement __new__"
