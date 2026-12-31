import ast
import subprocess
from collections.abc import Iterator
from inspect import cleandoc
from pathlib import Path

import pytest


def _class_nodes(owner: ast.ClassDef | ast.FunctionDef) -> Iterator[ast.AST]:
    pending: list[ast.AST] = list(owner.body)
    while pending:
        node = pending.pop()
        if not isinstance(node, ast.ClassDef):
            yield node
            pending.extend(ast.iter_child_nodes(node))


def _init_fields(init: ast.FunctionDef) -> dict[str, int]:
    fields: dict[str, int] = {}
    for statement in _class_nodes(init):
        if not isinstance(statement, (ast.Assign, ast.AnnAssign)) or statement.value is None:
            continue
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        for target in targets:
            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
                line = statement.end_lineno or statement.lineno
                fields[target.attr] = min(fields.get(target.attr, line), line)
    return fields


def _owner_declarations(owner: ast.ClassDef) -> tuple[set[str], dict[str, int], ast.FunctionDef | None]:
    declared = {node.name for node in owner.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    fields: dict[str, int] = {}
    init = None
    for node in owner.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            declared.update(target.id for target in targets if isinstance(target, ast.Name))
        if isinstance(node, ast.TypeAlias) and isinstance(node.name, ast.Name):
            declared.add(node.name.id)
        if isinstance(node, ast.FunctionDef) and node.name == "__init__":
            init = node
            fields = _init_fields(init)
    return declared, fields, init


def _check_attr(owner: ast.ClassDef, attr: ast.Attribute, info: tuple[set[str], dict[str, int], ast.FunctionDef | None]) -> tuple[int, str] | None:
    declared, fields, init = info
    match attr.value:
        case ast.Call(func=ast.Name(id="super")):
            return attr.lineno, f"{owner.name} accesses private base member {attr.attr}"
        case ast.Name(id=name) if name in ("self", "cls", owner.name):
            if attr.attr in declared:
                return None
            if name == "self" and attr.attr in fields and init is not None and (isinstance(attr.ctx, ast.Store) or not (init.lineno <= attr.lineno <= fields[attr.attr])):
                return None
            return attr.lineno, f"{owner.name} does not declare {attr.attr}"
    return None


def _violations(tree: ast.Module) -> Iterator[tuple[int, str]]:
    for owner in ast.walk(tree):
        if not isinstance(owner, ast.ClassDef):
            continue
        info = _owner_declarations(owner)
        for attr in _class_nodes(owner):
            if not isinstance(attr, ast.Attribute) or not attr.attr.startswith("_") or attr.attr.startswith("__"):
                continue
            violation = _check_attr(owner, attr, info)
            if violation is not None:
                yield violation


def test_no_inherited_private_access() -> None:
    root = Path(__file__).resolve().parents[1]
    files = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.py"], cwd=root, text=True)
    errors = []
    for name in files.split("\0"):
        path = root / name
        if path.is_file():
            errors.extend(f"{name}:{line}: {message}" for line, message in _violations(ast.parse(path.read_bytes(), name)))
    assert not errors, "\n".join(sorted(errors))


@pytest.mark.parametrize("access", ["self._work()", "cls._work()", "Child._work()", "super()._work()", "self._work", "cls._limit", "self._limit += 1", "self._work = self._work()", "self._work: int = self._work()", "self._work(); self._work = callback"])
def test_private_members_belong_to_the_declaring_class(access: str) -> None:
    tree = ast.parse(
        "\n"
        + cleandoc(f"""
            class Base:
                _limit = 1

                def _work(self):
                    return self._limit

            class Child(Base):
                def use(self):
                    {access}
        """)
        + "\n"
    )
    assert any(line == 10 and "Child" in message for line, message in _violations(tree))


def test_private_members_are_local_to_each_class() -> None:
    tree = ast.parse(
        "\n"
        + cleandoc("""
            class Owner:
                _limit: int

                def __init__(self):
                    self._callback = self._work
                    self._callback()
                    return Owner._limit

                def _work(self):
                    class Nested:
                        def use(self):
                            return self._work()
                    return super().__repr__()
        """)
        + "\n"
    )
    [(line, message)] = _violations(tree)
    assert line == 13 and "Nested" in message


def test_annotation_does_not_initialize_an_instance_field() -> None:
    tree = ast.parse(
        "\n"
        + cleandoc("""
            class Base:
                def _work(self):
                    pass

            class Child(Base):
                def __init__(self):
                    self._work: Callable
                    self._work()
        """)
        + "\n"
    )
    assert any(line == 9 and "_work" in message for line, message in _violations(tree))


def test_instance_field_does_not_declare_class_method() -> None:
    tree = ast.parse(
        "\n"
        + cleandoc("""
            class Base:
                @classmethod
                def _work(cls):
                    pass

            class Child(Base):
                def __init__(self, callback):
                    self._work = callback

                @classmethod
                def run(cls):
                    cls._work()
                    Child._work()
        """)
        + "\n"
    )
    assert [line for line, _ in sorted(_violations(tree))] == [13, 14]


def test_type_alias_is_local_to_declaring_class() -> None:
    tree = ast.parse(
        "\n"
        + cleandoc("""
            from __future__ import annotations

            class Owner:
                type _Alias = int

                @staticmethod
                def ok(value: Owner._Alias) -> Owner._Alias:
                    local: Owner._Alias = value
                    return local

            class Child(Owner):
                @staticmethod
                def bad(value: Child._Alias) -> int:
                    return value
        """)
        + "\n"
    )
    [(line, message)] = _violations(tree)
    assert line == 14 and "Child" in message and "_Alias" in message
