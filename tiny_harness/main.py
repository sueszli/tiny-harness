import importlib
import inspect
import json
from collections.abc import Callable, Collection, Iterator
from functools import partial
from pathlib import Path
from typing import Any, Self

import click
from pydantic import ValidationError
from pydantic_core import ArgsKwargs

from tiny_harness.agents.agent import Agent
from tiny_harness.llms.model import Model, Reply
from tiny_harness.llms.vllm import Goedel8B, Qwen9B, Qwen27B
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.compact import Compact
from tiny_harness.tools.read import Read
from tiny_harness.tools.tool import Tool, discover_tools


class _Step:
    reply: Reply
    outputs: list[str]
    error: str | None
    compacted: bool
    harness_error: bool
    batch_outputs: list[str | tuple[str, tuple[tuple[str, bytes], ...]]]

    @staticmethod
    def _format(self: "_Step") -> str:
        lines = ["", "--- thinking", self.reply.reasoning, "--- answer", self.reply.content]
        names = ["harness"] if self.harness_error else [f"{name}({arguments})" for name, arguments in self.reply.calls]
        for name, output in zip(names, self.outputs):
            lines += [f"--- {name}", output]
        lines += ["--- compacted"] * self.compacted + [f"--- stopped: {self.error}"] * bool(self.error)
        return "\n".join(lines)

    __str__: Callable[[Self], str] = lambda self: _Step._format(self)

    def __new__(cls, reply: Reply, outputs: list[str], error: str | None = None, compacted: bool = False, harness_error: bool = False, batch_outputs: list[str | tuple[str, tuple[tuple[str, bytes], ...]]] | None = None) -> Self:
        step = object.__new__(cls)
        step.reply = reply
        step.outputs = outputs
        step.error = error
        step.compacted = compacted
        step.harness_error = harness_error
        step.batch_outputs = [] if batch_outputs is None else batch_outputs
        return step


class ExecutionLoop:
    _max_chars = 30000

    type _Call = tuple[str, dict[str, object]]
    type _Output = str | tuple[str, tuple[tuple[str, bytes], ...]]

    @staticmethod
    def _bind(entry: type[Tool], arguments: dict[str, object], sandbox: Sandbox, model: object = None, **context: object) -> Callable[[], object]:
        try:
            args, kwargs = entry.validator.validate_python(ArgsKwargs((), arguments))
        except ValidationError as e:
            issue = e.errors()[0]
            assert False, f"{'.'.join(map(str, issue['loc']))}: {issue['msg']}"
        params = inspect.signature(entry).parameters
        if "sandbox" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            kwargs["sandbox"] = sandbox
        if (param := params.get("model")) is not None:
            assert model is not None or param.default is not inspect.Parameter.empty, f"{entry.name} needs a model"
            if model is not None:
                kwargs["model"] = model
        if issubclass(entry, Read):
            kwargs.update((key, value) for key, value in context.items() if key in params and key not in kwargs)
        if "_split_output" in params:
            kwargs["_split_output"] = ExecutionLoop._split_output
        if "_max_chars" in params:
            kwargs["_max_chars"] = ExecutionLoop._max_chars
        return partial(entry, *args, **kwargs)

    @staticmethod
    def _split_output(text: str) -> tuple[str, str, str] | None:
        cut = len(text) - ExecutionLoop._max_chars
        marker = f"\n[{cut} characters cut, read files in parts with offset and limit, filter long command output]\n"
        if cut <= len(marker):
            return None
        return text[: ExecutionLoop._max_chars // 2], marker, text[len(text) - (ExecutionLoop._max_chars + 1) // 2 :]

    @staticmethod
    def _clip_output(text: str) -> str:
        if (parts := ExecutionLoop._split_output(text)) is None:
            return text
        return "".join(parts)

    @staticmethod
    def _run_call(name: str, entry: type[Tool], action: Callable[[], object]) -> _Output:
        print(f"tool {name}", flush=True)
        agent_errors = Exception if issubclass(entry, Agent) else ()
        try:
            result = action()
            if isinstance(result, dict) and issubclass(entry, Agent) and entry.report_key is not None:
                result = result[entry.report_key]
            if isinstance(result, str) and issubclass(entry, Agent) and entry.complete_report_limit is not None:
                assert len(result) <= entry.complete_report_limit, f"report exceeds {entry.complete_report_limit} characters, narrow the target"
                return result
            if isinstance(result, tuple) and not issubclass(entry, Agent) and len(result) == 2 and isinstance(result[0], str) and isinstance(result[1], tuple):
                text, images = result
                clipped = ExecutionLoop._clip_output(text)
                return (clipped, images) if images else clipped
            return ExecutionLoop._clip_output(result if isinstance(result, str) else json.dumps(result, ensure_ascii=False))
        except AssertionError as e:
            message = str(e)
            if issubclass(entry, Agent) and message.startswith("error: "):
                message = f"{name} failed: {message.removeprefix('error: ')}"
            return f"error: {ExecutionLoop._clip_output(message)}"
        except agent_errors as e:
            return f"error: {name} failed: {ExecutionLoop._clip_output(repr(e))}"

    @staticmethod
    def _call_tools(calls: list[_Call], sandbox: Sandbox, tools: Collection[type[Tool]], model: object = None, *, record_read: Read.RecordRead | None = None) -> list[_Output]:
        offered = {tool.name: tool for tool in tools}
        actions: list[Callable[[], object]] = []
        for i, (name, arguments) in enumerate(calls):
            try:
                assert name in offered, f"tool {name!r} was not offered"
                assert name != "compact" or len(calls) == 1, "call compact alone"
                actions.append(ExecutionLoop._bind(offered[name], arguments, sandbox, model, record_read=record_read))
            except AssertionError as e:
                outputs: list[ExecutionLoop._Output] = [f"error: skipped because call {i + 1} was denied"] * len(calls)
                outputs[i] = f"error: {ExecutionLoop._clip_output(str(e))}"
                return outputs
        return [ExecutionLoop._run_call(name, offered[name], action) for (name, _), action in zip(calls, actions)]

    @staticmethod
    def _update_history(messages: list[dict[str, Any]], reply: Reply, err: str | None, outputs: list[_Output], tools: Collection[type[Tool]]) -> tuple[_Step, list[dict[str, Any]]]:
        assert not err or err.startswith(("error: bad tool call", "error: reply cut off", "error: context full")), err
        if err and err.startswith("error: context full"):
            replies = [i for i, message in enumerate(messages) if message["role"] == "assistant"]
            if Compact not in tools or not replies or messages[-1]["content"] == err:
                return _Step(reply, [err], f"context full at {reply.usage['prompt_tokens']} tokens", harness_error=True), messages
            return _Step(reply, [err], harness_error=True), [*messages[: replies[-1]], {"role": "user", "content": err}]
        texts = [output if isinstance(output, str) else output[0] for output in outputs]
        if not err and [name for name, _ in reply.calls] == [Compact.name] and len(texts) == 1 and not texts[0].startswith("error:"):
            return _Step(reply, texts, compacted=True), [*messages[:2], {"role": "user", "content": texts[0]}]
        step = _Step(reply, [err], harness_error=True) if err else _Step(reply, texts)
        tokens = reply.usage["prompt_tokens"] + reply.usage["completion_tokens"]
        assistant: dict[str, Any] = {"role": "assistant", "content": reply.content, "reasoning": reply.reasoning, "tokens": tokens}
        if not err:
            results = [{"role": "tool", "content": output} if isinstance(output, str) else {"role": "tool", "content": output[0], "images": output[1]} for output in outputs]
            return step, [*messages, assistant, *results]
        if err.startswith("error: reply cut off"):
            assistant.update(content="", reasoning="", tokens=reply.usage["prompt_tokens"])
        return step, [*messages, assistant, {"role": "tool", "content": err}]

    def __new__(cls, model: Model | None, task: str | list[_Call], sandbox: Sandbox, max_steps: int = 100, tools: Collection[type[Tool]] = discover_tools(), system_prompt: str | None = None, *, record_read: Read.RecordRead | None = None) -> Iterator[_Step]:
        if max_steps <= 0:
            yield _Step(Reply(), [], f"stopped after {max_steps} steps")
            return
        if isinstance(task, list):
            outputs = cls._call_tools(task, sandbox, tools, model, record_read=record_read)
            yield _Step(Reply(calls=task), [item if isinstance(item, str) else item[0] for item in outputs], batch_outputs=outputs)
            return
        assert model is not None, "text tasks require a model"
        specs = [tool.spec for tool in tools]
        if system_prompt is None:
            system_prompt = "You are an expert coding assistant. You work in the current directory and help by reading files, running commands, editing code and writing new files.\n\nGuidelines:\n- The last message of each turn ends with context: N of M tokens, counted at the previous turn. Past M, your last reply or its results are dropped\n- Be concise in your responses\n- Text reads and edits are capped at 10 MiB, returned tool output at 30,000 characters, and each file written on disk at 64 MiB\n- Do not install packages. Name missing ones in your final answer\n- No git config or history rewrites. Local commits are fine\n- A rejected batch ran none of its calls. Change your approach, do not work around it, and report it if it blocks the task"
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}, {"role": "user", "content": task}]
        for _ in range(max_steps):
            reply, err = model(messages, specs)
            step, messages = cls._update_history(messages, reply, err, [] if err else cls._call_tools(reply.calls, sandbox, tools, model, record_read=record_read), tools)
            yield step
            if step.error or not step.outputs:
                return
        yield _Step(Reply(), [], f"stopped after {max_steps} steps")


def _model_choice() -> Callable[[Any], Any]:
    models = Model.discover_models()
    resolve: Callable[[click.Context, click.Parameter, str | None], type[Model] | None] = lambda _ctx, _param, value: None if value is None else models[value]
    return click.option("--model", type=click.Choice(tuple(models)), default=None, callback=resolve)


def _build_model(model: type[Model], model_id: str | None, reasoning_effort: str | None) -> Model:
    config: dict[str, Any] = {}
    if model_id is not None:
        assert not issubclass(model, (Qwen9B, Qwen27B, Goedel8B)), f"--model-id is not supported for pinned model {model.name}"
        config["model"] = model_id
    if reasoning_effort is not None:
        config["reasoning_effort"] = reasoning_effort
    chosen = model(**config)
    assert isinstance(chosen, Model)
    return chosen


def _run_ocr(pdf: Path, output: Path | None, text_only: bool, model_cfg: tuple[type[Model] | None, str | None, str | None]) -> None:
    model, model_id, reasoning_effort = model_cfg
    pdf_ocr: Any = importlib.import_module("tiny_harness.utils.ocr").PdfOcr
    if model is None:
        assert model_id is None and reasoning_effort is None, "--model-id and --reasoning-effort require --model with --ocr"
        click.echo(str(pdf_ocr(pdf, output, text_only=text_only)))
        return
    assert model.supports_images or issubclass(model, (Qwen9B, Qwen27B)), f"model {model.name} does not support images"
    with _build_model(model, model_id, reasoning_effort) as chosen:
        click.echo(str(pdf_ocr(pdf, output, reviewer=chosen, text_only=text_only)))


@click.command(name="python -m tiny_harness.main", context_settings={"help_option_names": ["-h", "--help"]})
@click.argument("task", type=str, required=False, default=None)
@click.option("--ocr", type=click.Path(path_type=Path), default=None)
@click.option("-o", "--output", type=click.Path(path_type=Path), default=None)
@click.option("--text-only", is_flag=True, default=False)
@_model_choice()
@click.option("--model-id", type=str, default=None)
@click.option("--reasoning-effort", type=str, default=None)
@click.option("--system-prompt", type=str, default=None)
def main(task: str | None, ocr: Path | None, output: Path | None, text_only: bool, model: type[Model] | None, model_id: str | None, reasoning_effort: str | None, system_prompt: str | None) -> None:
    if ocr is not None:
        assert task is None, "cannot combine task with --ocr"
        assert system_prompt is None, "--system-prompt is not supported with --ocr"
        _run_ocr(ocr, output, text_only, (model, model_id, reasoning_effort))
        return
    assert task is not None, "provide a task or --ocr PDF"
    assert output is None and not text_only, "--output and --text-only require --ocr"
    chosen = _build_model(Qwen9B if model is None else model, model_id, reasoning_effort)
    with Sandbox(temporary=True, prefix="harness-") as sandbox:
        print(f"working in {sandbox.cwd}", flush=True)
        for step in ExecutionLoop(chosen, task, sandbox, system_prompt=system_prompt):
            print(step, flush=True)


if __name__ == "__main__":
    main(prog_name=main.name, standalone_mode=False)
