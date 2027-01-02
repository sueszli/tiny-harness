import importlib
import re
from pathlib import Path
from typing import ClassVar

from pydantic.experimental.arguments_schema import generate_arguments_schema
from pydantic.json_schema import GenerateJsonSchema
from pydantic_core import SchemaValidator


class Tool:
    name: ClassVar[str]
    spec: ClassVar[dict[str, object]]
    _description: ClassVar[str]
    _excluded_parameters: ClassVar[tuple[str, ...]] = ()
    validator: ClassVar[SchemaValidator]

    def __init_subclass__(cls, *, abstract: bool = False, name: str | None = None, tool_schema: str | None = None) -> None:
        super().__init_subclass__()
        if abstract:
            return
        constructor = vars(cls).get("__new__")
        assert isinstance(constructor, staticmethod) and not getattr(constructor, "__isabstractmethod__", False), f"{cls.__name__} must implement __new__"
        cls.name = name or re.sub(r"(?<!^)(?=[A-Z])", "_", cls.__name__).lower()
        hidden = ("sandbox", "model", *cls._excluded_parameters)
        entry = cls.__new__ if tool_schema is None else getattr(cls, tool_schema)
        schema = generate_arguments_schema(entry, parameters_callback=lambda i, arg, _: "skip" if (i == 0 and tool_schema is None) or arg in hidden else None)
        cls.validator = SchemaValidator(schema)
        cls.spec = {"type": "function", "function": {"name": cls.name, "description": cls._description, "parameters": GenerateJsonSchema().generate(schema) | {"additionalProperties": False}}}

    def __new__(cls, *args: object, **kwargs: object) -> object:
        assert False, f"{cls.__name__} must implement __new__"


def discover_tools() -> tuple[type[Tool], ...]:
    modules = sorted(f"tiny_harness.{path.parent.name}.{path.stem}" for path in Path(__file__).parents[1].glob("*/*.py") if path.name != "__init__.py" and path.parent.name != "utils")
    for module in modules:
        importlib.import_module(module)
    pending = Tool.__subclasses__()
    offered = set()
    while pending:
        tool = pending.pop()
        pending.extend(tool.__subclasses__())
        if "spec" in vars(tool) and tool.__module__ in modules and "<locals>" not in tool.__qualname__:
            offered.add(tool)
    return tuple(sorted(offered, key=lambda tool: tool.name))
