import inspect
import random
import re
from math import ceil
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError
from pydantic_core import ArgsKwargs

from tiny_harness.main import ExecutionLoop
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.read import Read
from tiny_harness.tools.tool import Tool, discover_tools
from tiny_harness.tools.write import Write


class ToolContractConst:
    HINT = re.compile(r"\n\[(\d+) more lines, use offset=(\d+)\]\Z")
    SHAPES = tuple((count, variant, trailing) for count in range(6) for variant in ("plain", "blank", "hint") for trailing in (False, True) if (variant == "plain" or count >= 3 or (variant == "hint" and count >= 2)) and (count > 0 or not trailing))
    WIDTHS = (1, 30, 2, 50, 5, 40, 3, 60, 8, 25)
    LINES = tuple(f"{index:02d}" + "x" * width for index, width in enumerate(WIDTHS, 1))
    WORDS = "river stone apple cloud window paper garden silver motor candle forest yellow bridge pocket letter summer engine marble violin lantern".split()

    def __new__(cls) -> None:
        pass


def text_sandbox(text: str) -> Any:
    return lambda _target: text


def test_tool_names_are_unique_and_ordered() -> None:
    names = [tool.name for tool in discover_tools()]
    assert names == sorted(set(names))


@pytest.mark.parametrize("entry", discover_tools(), ids=lambda entry: entry.name)
def test_spec_and_validator_agree(entry: type[Tool]) -> None:
    function = entry.spec["function"]
    assert isinstance(function, dict) and function["name"] == entry.name
    params = function["parameters"]
    Draft202012Validator.check_schema(params)
    properties = params.get("properties", {})
    assert params["type"] == "object" and params["additionalProperties"] is False
    assert not {"sandbox", "model"} & set(properties) and not any(name.startswith("_") for name in properties)
    required = set(params.get("required", []))
    assert required <= set(properties)
    try:
        entry.validator.validate_python(ArgsKwargs((), {}))
    except ValidationError as error:
        missing = {item["loc"][0] for item in error.errors() if item["type"].startswith("missing")}
    else:
        missing = set()
    assert missing == required


@pytest.mark.parametrize("entry", discover_tools(), ids=lambda entry: entry.name)
def test_validator_rejects_names_the_model_may_not_use(entry: type[Tool]) -> None:
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in inspect.signature(entry).parameters.values()):
        pytest.skip("takes arbitrary keywords")
    for name in ("__unknown", "sandbox", "model"):
        with pytest.raises(ValidationError) as raised:
            entry.validator.validate_python(ArgsKwargs((), {name: 1}))
        assert name in {str(part) for item in raised.value.errors() for part in item["loc"]}


def shape(count: int, variant: str, trailing: bool) -> tuple[list[str], str]:
    lines = [f"line {index}" for index in range(1, count + 1)]
    if variant == "blank":
        lines = ["" if index % 2 == 1 and index < count - 1 else line for index, line in enumerate(lines)]
    if variant == "hint":
        lines[0] = "[9 more lines, use offset=1]"
    return lines, "\n".join(lines) + ("\n" if trailing else "")


def _paginate_file(text: str, count: int, limit: int) -> tuple[list[str], int, list[int], list[list[str]]]:
    covered: list[int] = []
    seen_lines: list[list[str]] = []
    record = lambda _path, all_lines, numbers: (seen_lines.append(all_lines), covered.extend(numbers))
    rebuilt: list[str] = []
    offset, reads = 1, 0
    while True:
        output = Read("f.txt", offset, limit, sandbox=text_sandbox(text), record_read=record)
        reads += 1
        found = ToolContractConst.HINT.search(output)
        page = output[: found.start()] if found else output
        page_lines = page.split("\n") if count else []
        rebuilt += page_lines
        if not found:
            break
        assert int(found[2]) == offset + len(page_lines) and int(found[1]) == count - len(rebuilt)
        offset = int(found[2])
        assert reads <= count
    return rebuilt, reads, covered, seen_lines


@pytest.mark.parametrize(("count", "variant", "trailing"), ToolContractConst.SHAPES, ids=[f"{count}-{variant}-{'nl' if trailing else 'no-nl'}" for count, variant, trailing in ToolContractConst.SHAPES])
def test_following_the_hints_rebuilds_the_file_exactly(count: int, variant: str, trailing: bool) -> None:
    lines, text = shape(count, variant, trailing)
    for limit in range(1, 7):
        rebuilt, reads, covered, seen_lines = _paginate_file(text, count, limit)
        assert rebuilt == lines, limit
        assert reads == max(1, ceil(count / limit)), limit
        assert covered == list(range(1, count + 1)), limit
        assert len(seen_lines) == reads and all(received == lines for received in seen_lines)


@pytest.mark.parametrize("count", range(5))
def test_offset_boundaries(count: int) -> None:
    lines = [f"line {index}" for index in range(1, count + 1)]
    text = "\n".join(lines) + ("\n" if count else "")
    for offset in range(-2, count + 4):
        if offset > max(count, 1):
            with pytest.raises(AssertionError) as raised:
                Read("f.txt", offset, 1, sandbox=text_sandbox(text))
            assert str(raised.value) == f"offset {offset} is past the last line {count}"
            continue
        start = max(offset, 1)
        expected = lines[start - 1] if count else ""
        if start < count:
            expected += f"\n[{count - start} more lines, use offset={start + 1}]"
        assert Read("f.txt", offset, 1, sandbox=text_sandbox(text)) == expected


@pytest.mark.parametrize("limit", [20, 40, 60, 100])
def test_recorded_lines_appear_whole_in_the_clipped_output(monkeypatch: pytest.MonkeyPatch, limit: int) -> None:
    monkeypatch.setattr(ExecutionLoop, "_max_chars", limit)
    text = "\n".join(ToolContractConst.LINES) + "\n"
    clipped = 0
    for offset in range(1, 11):
        for page in range(1, 12):
            covered: list[int] = []
            (step,) = ExecutionLoop(None, [("read", {"path": "f.txt", "offset": offset, "limit": page})], text_sandbox(text), tools=[Read], record_read=lambda _path, _lines, numbers: covered.extend(numbers))
            (output,) = step.outputs
            assert not output.startswith("error:"), output
            clipped += "characters cut" in output
            assert covered == sorted(set(covered)) and set(covered) <= set(range(offset, min(offset + page, 11)))
            shown = output.split("\n")
            for number in covered:
                assert ToolContractConst.LINES[number - 1] in shown, (offset, page, number)
    assert clipped > 0


def read_all(text: str) -> tuple[list[str], list[int]]:
    covered: list[int] = []
    (step,) = ExecutionLoop(None, [("read", {"path": "log.txt", "offset": 1, "limit": 400})], text_sandbox(text + "\n"), tools=[Read], record_read=lambda _path, _lines, numbers: covered.extend(numbers))
    return step.outputs, covered


def test_every_compaction_fixture_file_is_read_whole() -> None:
    rng = random.Random(0)
    expected = total = 0
    for _ in range(20):
        lines = [" ".join(rng.choices(ToolContractConst.WORDS, k=6)) for _ in range(400)]
        secret = rng.randint(100, 999)
        lines[rng.randrange(len(lines))] = f"the secret of this file is {secret}"
        expected += secret
        text = "\n".join(lines)
        outputs, covered = read_all(text)
        assert outputs == [text] and covered == list(range(1, 401)) and len(text) < 30000
        found = re.findall(r"^the secret of this file is (\d+)$", text, re.M)
        assert found == [str(secret)]
        total += int(found[0])
    assert total == expected


def test_the_longest_possible_fixture_file_still_fits() -> None:
    line = " ".join([max(ToolContractConst.WORDS, key=len)] * 6)
    text = "\n".join([line] * 400)
    assert len(text) == 400 * len(line) + 399 and len(text) < 30000
    outputs, covered = read_all(text)
    assert outputs == [text] and covered == list(range(1, 401))


def test_write_reports_characters_not_bytes(tmp_path: Path) -> None:
    (step,) = ExecutionLoop(None, [("write", {"path": "a.txt", "content": "≥é"})], Sandbox(tmp_path), tools=[Write])
    assert step.outputs == ["wrote 2 characters to a.txt"] and (tmp_path / "a.txt").read_bytes() == "≥é".encode()
