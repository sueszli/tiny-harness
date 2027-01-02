import importlib
import inspect
from abc import abstractmethod
from collections.abc import Callable
from pathlib import Path
from types import new_class
from typing import ClassVar
from unittest.mock import Mock

import pytest

from tests.test_tools import dispatch
from tiny_harness.agents.agent import Agent
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.read import Read


def _bound_new(_cls: type[Agent], prompt: str) -> str:
    return prompt


def _abstract_new(_cls: type[Agent]) -> str:
    return ""


def _record_sandbox(cls_name: str, text: str, sink: Callable[[Path], None]) -> str:
    with Sandbox(temporary=True, prefix=f"{cls_name}-") as work:
        sink(work.cwd)
        return text


class Echo(Agent):
    _description = "echo"

    def __new__(cls, *, model: Mock) -> str:
        return model()


class CustomAgent(Agent):
    _description = "echo"
    sink: ClassVar[Callable[[Path], None]] = lambda _path: None

    def __new__(cls, text: str) -> str:
        return _record_sandbox(cls.name, text, cls.sink)


class BaseAgent(Agent, abstract=True):
    _description = "base"

    def __new__(cls) -> None:
        return None


class ConcreteAgent(BaseAgent):
    def __new__(cls, prompt: str) -> str:
        return prompt


def test_dispatch_reports_agent_failures_and_propagates_interrupts() -> None:
    with Sandbox(temporary=True) as sandbox:
        model = Mock(side_effect=[RuntimeError("boom"), "ok", KeyboardInterrupt()])
        assert dispatch([("echo", {}), ("echo", {})], sandbox, [Echo], model) == ["error: echo failed: RuntimeError('boom')", "ok"]
        with pytest.raises(KeyboardInterrupt):
            dispatch([("echo", {})], sandbox, [Echo], model)


def test_workspace_holds_the_files_and_is_removed_even_when_locked() -> None:
    with Sandbox({"a.txt": "hello"}, prefix="lean_prover-") as work:
        assert work.cwd.name.startswith("lean_prover-") and Read("a.txt", sandbox=work) == "hello"
        assert work(["chmod", "000", "."], 5)[0] == 0
    assert not work.cwd.exists()


def test_agent_requires_constructor_at_class_definition() -> None:
    assert not hasattr(Agent, "spec")
    with pytest.raises(AssertionError, match="MissingAgent.*__new__"):
        new_class("MissingAgent", (Agent,), {}, lambda ns: ns.update({"_description": "missing constructor"}))
    with pytest.raises(AssertionError, match="BoundAgent.*__new__"):
        new_class("BoundAgent", (Agent,), {}, lambda ns: ns.update({"_description": "bound constructor", "__new__": classmethod(_bound_new)}))
    with pytest.raises(AssertionError, match="AbstractAgent.*__new__"):
        new_class("AbstractAgent", (Agent,), {}, lambda ns: ns.update({"__new__": abstractmethod(_abstract_new)}))


def test_custom_agent_keeps_its_name(monkeypatch: pytest.MonkeyPatch) -> None:
    paths: list[Path] = []
    monkeypatch.setattr(CustomAgent, "sink", paths.append)
    assert CustomAgent("first") == "first"
    assert CustomAgent("second") == "second"
    assert paths[0] != paths[1]
    assert all(path.name.startswith("custom_agent-") and not path.exists() for path in paths)


def test_abstract_agent_skips_schema() -> None:
    assert type(Agent) is type
    schema = ConcreteAgent.spec["function"]
    assert isinstance(schema, dict) and schema["description"] == "base"
    assert not hasattr(BaseAgent, "spec")
    with pytest.raises(AssertionError, match="MissingAgent.*__new__"):
        new_class("MissingAgent", (BaseAgent,), {})
    abstract_exec = new_class("AbstractExec", (Agent,), {"abstract": True}, lambda ns: ns.update({"__annotations__": {"_execute": object}}))
    concrete_exec = new_class("ConcreteExec", (Agent,), {}, lambda ns: ns.update({"_description": "exec", "__annotations__": {"_execute": object}, "__new__": lambda cls: "ok"}))
    assert "_execute" not in vars(abstract_exec) and callable(vars(concrete_exec).get("_execute"))


def test_single_agent_modules_use_pascal_case_class_names() -> None:
    agents_dir = Path(__file__).parents[1] / "tiny_harness" / "agents"
    checked: list[str] = []
    multi: list[str] = []
    for path in sorted(agents_dir.glob("*.py")):
        if path.name == "__init__.py":
            continue
        module = importlib.import_module(f"tiny_harness.agents.{path.stem}")
        subclasses = {value for value in vars(module).values() if inspect.isclass(value) and issubclass(value, Agent) and value is not Agent and value.__module__ == module.__name__}
        if len(subclasses) == 1:
            (cls,) = subclasses
            expected = "".join(part.capitalize() for part in path.stem.split("_"))
            assert cls.__name__ == expected, (path.name, cls.__name__, expected)
            assert getattr(module, expected, None) is cls, (path.name, expected)
            checked.append(path.stem)
        elif len(subclasses) > 1:
            multi.append(path.stem)
    assert {"lean_author", "lean_prover", "python_author", "velvet_author"} <= set(checked)
    assert not multi
