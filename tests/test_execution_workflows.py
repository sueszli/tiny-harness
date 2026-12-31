import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.pdf_fixture import build_pdf
from tests.report_checks import assert_consecutive
from tiny_harness.llms.model import Reply
from tiny_harness.main import ExecutionLoop
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.tool import discover_tools


class _C:
    CASES_DIR = Path(__file__).parent / "lean_cases"

    def __new__(cls) -> None:
        return None


def _compact_step(messages: list[dict[str, Any]], sink: Callable[[list[dict[str, Any]]], None], next_reply: Callable[[], Reply]) -> tuple[Reply, None]:
    sink(messages)
    reply = next_reply()
    reply.usage = {"prompt_tokens": 1, "completion_tokens": 1}
    return reply, None


@pytest.mark.usefixtures("tmp_cwd")
def test_failed_edit_keeps_source_and_later_actions_run() -> None:
    calls = [("write", {"path": "src/list", "content": "red\nred sky\nblue\n"}), ("edit", {"path": "src/list", "old_text": "red", "new_text": "black"}), ("edit", {"path": "src/list", "old_text": "red sky", "new_text": "green"}), ("read", {"path": "src/list", "offset": 2, "limit": 1}), ("bash", {"command": "sort src/list > result && echo sorted >&2; exit 7"}), ("read", {"path": "result"})]
    with Sandbox(temporary=True) as sandbox:
        (step,) = ExecutionLoop(None, calls, sandbox)
        assert sandbox("src/list") == "red\ngreen\nblue\n"
    assert_consecutive("\n".join(output.rstrip() for output in step.outputs), "wrote 17 characters to src/list", "error: old_text matches 2 times. need one match", "edited src/list", "green", "[1 more lines, use offset=3]", "exit code 7", "sorted", "blue", "green", "red")


@pytest.mark.usefixtures("tmp_cwd")
def test_denied_batch_applies_nothing() -> None:
    with Sandbox(temporary=True) as sandbox:
        sandbox("note", content="original")
        (denied,) = ExecutionLoop(None, [("write", {"path": "note", "content": "changed"}), ("compact", {"summary": "updated note"})], sandbox)
        (read,) = ExecutionLoop(None, [("read", {"path": "note"})], sandbox)
    assert_consecutive("\n".join([*denied.outputs, *read.outputs]), "error: skipped because call 2 was denied", "error: call compact alone", "original")


@pytest.mark.usefixtures("tmp_cwd")
def test_dispatch_rejects_empty_calls_for_every_registered_tool() -> None:
    checked = []
    with Sandbox(temporary=True) as sandbox:
        for tool in discover_tools():
            schema = tool.spec["function"]["parameters"]
            (step,) = ExecutionLoop(None, [(tool.name, {})], sandbox)
            (error,) = step.outputs
            assert error.startswith("error: ") and error.endswith(": Missing required argument"), (tool.name, error)
            assert error.split(": ")[1] in schema["required"], (tool.name, error)
            checked.append(tool.name)
    assert checked == "bash compact compile_lean compile_velvet edit eval_lean eval_velvet lean_author lean_prover read velvet_author verify_lean_defs verify_lean_theorem verify_velvet write".split()


@pytest.mark.usefixtures("tmp_cwd")
def test_pdf_read_returns_text_and_matching_page_image() -> None:
    with Sandbox(temporary=True) as sandbox:
        (sandbox.cwd / "paper.pdf").write_bytes(build_pdf(["Other page", "Selected page"]))
        calls = [("read", {"path": "paper.pdf", "pages": "2", "render": True}), ("read", {"path": "paper.pdf", "pages": "3"})]
        (step,) = ExecutionLoop(SimpleNamespace(supports_images=True), calls, sandbox)
    (text, ((label, image),)), error = step.batch_outputs
    assert step.outputs == [text, error] and "Other page" not in text
    assert image.startswith(b"\x89PNG\r\n\x1a\n")
    assert_consecutive("\n".join([text, label, error]), "--- page 2 of 2 ---", "Selected page", "paper.pdf page 2 of 2", "error: page selection '3' is out of range 1-2")


@pytest.mark.usefixtures("tmp_cwd")
def test_velvet_and_lean_tools_share_a_sandbox_file() -> None:
    solution = (_C.CASES_DIR / "compile_velvet_requires.lean").read_text()
    body, _, _ = solution.partition("prove_correct")
    candidate = {"source": body, "method": "positiveDouble"}
    with Sandbox(temporary=True) as sandbox:
        sandbox("Program.lean", content=body)
        (before,) = ExecutionLoop(None, [("compile_lean", {"source": body}), ("compile_velvet", {"source": body}), ("verify_velvet", candidate), ("eval_velvet", {**candidate, "args": [6]})], sandbox)
        sandbox("Program.lean", content=solution)
        (after,) = ExecutionLoop(None, [("verify_velvet", {**candidate, "source": solution})], sandbox)
        results = [*before.outputs, *after.outputs]
        assert sandbox("Program.lean") == solution
    assert len(results) == 5
    assert results[0] == '["ok", ""]'
    assert results[1] == '["ok", ""]'
    assert re.fullmatch(r'\["fail", ".*no verified theorem positiveDouble\.spec.*"\]', results[2]), results[2]
    assert results[3] == '["ok", "some 12"]'
    assert results[4] == '["ok", ""]'


@pytest.mark.usefixtures("tmp_cwd")
def test_compact_hands_off_and_files_survive() -> None:
    replies = iter([Reply(calls=[("write", {"path": "note", "content": "restored from disk"})]), Reply(calls=[("compact", {"summary": "  read note  "})]), Reply(calls=[("read", {"path": "note"})]), Reply(content="done")])
    history: list[list[dict[str, Any]]] = []

    def model(messages: list[dict[str, Any]], _tools: list[dict[str, object]]) -> tuple[Reply, None]:
        return _compact_step(messages, history.append, lambda: next(replies))

    with Sandbox(temporary=True) as sandbox:
        write, compact, read, done = ExecutionLoop(model, "save and recover", sandbox, system_prompt="test")
        assert write.outputs == ["wrote 18 characters to note"]
        assert compact.compacted and len(history[1]) == 4
        assert history[2] == [*history[0], {"role": "user", "content": compact.outputs[0]}]
        assert history[3][-1] == {"role": "tool", "content": "restored from disk"}
        assert done.reply.content == "done" and not done.error
    handoff = "\n".join([*compact.outputs, *read.outputs])
    assert "Handoff note. Earlier context was compacted. Files are unchanged." in handoff
    assert_consecutive(handoff, "read note", "restored from disk")
