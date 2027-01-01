import inspect
import json
import math
import os
import re
import select
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable, Generator
from contextlib import ExitStack, suppress
from pathlib import Path
from subprocess import Popen
from typing import IO, Annotated, Any, ClassVar, Literal, Self, overload, override

import jsonyx
from jsonschema import Draft202012Validator, SchemaError, ValidationError
from pydantic import Field, TypeAdapter
from referencing import Registry
from referencing.exceptions import Unresolvable

from tiny_harness.tools.tool import discover_tools


class Reply:
    type Error = Literal["length", "malformed", "schema"]

    def __init__(self, reasoning: str = "", content: str = "", calls: list[tuple[str, dict[str, object]]] | None = None, usage: dict[str, Any] | None = None, model: str | None = None, error: Error | None = None) -> None:
        self.reasoning = reasoning
        self.content = content
        self.calls: list[tuple[str, dict[str, object]]] = [] if calls is None else calls
        self.usage: dict[str, Any] = {} if usage is None else usage
        self.model: str | None = model.strip() or None if isinstance(model, str) else None
        self.error = error

    def __str__(self) -> str:
        text = self.content.strip()
        try:
            envelope = json.loads(text)
        except RecursionError:
            return ""
        except ValueError:
            return text
        match envelope:
            case {"content": str(answer), "calls": []} if len(envelope) == 2:
                return answer.strip()
            case {"content": _} | {"calls": _}:
                return ""
        return text

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Reply) and (self.reasoning, self.content, self.calls, self.usage, self.model, self.error) == (other.reasoning, other.content, other.calls, other.usage, other.model, other.error)


class Model:
    SampleCount = Annotated[int, Field(strict=True, ge=1, le=16)]
    type Sample = tuple[str | None, str, int | None]

    max_prompt_tokens: int
    name: ClassVar[str]
    supports_images: bool = False
    closed: bool = False

    _reply = "Reply as the assistant to the last message of the conversation below."
    plain_prefix = _reply + "\n\n"
    context_full_error: ClassVar[str] = "error: context full. your last reply was dropped. call compact alone"
    cut_off_error: ClassVar[str] = "error: reply cut off. think less"
    bad_calls_error: ClassVar[str] = "error: bad tool call format. none ran"
    _chat_prompt = f"You are the model of a coding harness. You cannot run commands or read or edit files. The harness runs the tools you call and sends their outputs back as tool messages. {_reply} Every tool call is approved, so never ask for approval. Put your answer in content. Never call the tools below yourself. Put the tool calls to run, in order, in calls, each with the tool name and its arguments as a JSON object encoded as a string. Leave calls empty when you are done."
    _schema: ClassVar[dict[str, Any]] = {"type": "object", "properties": {"content": {"type": "string"}, "calls": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "arguments": {"type": "string"}}, "required": ["name", "arguments"], "additionalProperties": False}}}, "required": ["content", "calls"], "additionalProperties": False}

    _supports_schema: ClassVar[bool] = True
    _strict_calls = False
    _batch = Draft202012Validator(_schema)
    _object = TypeAdapter(dict[str, Any])
    _models: ClassVar[dict[str, type["Model"]]] = {}

    @staticmethod
    def _check_schema(response_grammar: object) -> None:
        assert isinstance(response_grammar, dict), "invalid response grammar: schema must be an object"
        try:
            parsed = json.loads(json.dumps(response_grammar, allow_nan=False))
        except (TypeError, ValueError, RecursionError) as e:
            assert False, f"invalid response grammar: {e}"
        assert parsed == response_grammar, "invalid response grammar: schema must use JSON types and string keys"
        draft = "https://json-schema.org/draft/2020-12/schema"
        assert "$schema" not in response_grammar or response_grammar["$schema"] in (draft, f"{draft}#"), f"invalid response grammar: unsupported $schema {response_grammar['$schema']!r}"
        try:
            Draft202012Validator.check_schema(response_grammar)
        except SchemaError as e:
            assert False, f"invalid response grammar: {e.message}"
        except RecursionError as e:
            assert False, f"invalid response grammar: {e}"

    @staticmethod
    def _validate_reply(reply: Reply, schema: dict[str, Any]) -> tuple[Reply, str | None]:
        prefix = "error: reply violates response grammar: "
        try:
            value = jsonyx.loads(reply.content)
        except (jsonyx.JSONSyntaxError, ValueError, RecursionError) as e:
            return Reply(reply.reasoning, reply.content, reply.calls, reply.usage, reply.model, "malformed"), f"{prefix}invalid json: {e}"
        try:
            Draft202012Validator(schema, registry=Registry()).validate(value)
        except ValidationError as e:
            detail = e.message
        except (Unresolvable, RecursionError) as e:
            detail = str(e)
        else:
            return reply, None
        return Reply(reply.reasoning, reply.content, reply.calls, reply.usage, reply.model, "schema"), prefix + detail

    @staticmethod
    def _from_prompt(model_type: type["Model"], /, prompt: str | list[dict[str, Any]], tools: list[dict[str, object]] | None = None, *, response_grammar: dict[str, Any] | None = None, **config: Any) -> tuple[Reply, str | None]:
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        with model_type(**config) as model:
            return model(messages, tools if tools is not None else [], response_grammar=response_grammar)

    @staticmethod
    def _tokens(instructions: str) -> int:
        return len(instructions.encode()) // 3

    @staticmethod
    def _plain(messages: list[dict[str, Any]], max_prompt_tokens: int) -> tuple[str, int]:
        instructions = Model.plain_prefix + json.dumps(messages)
        tokens = Model._tokens(instructions)
        assert tokens <= max_prompt_tokens, "prompt too long"
        return instructions, tokens

    def _metered(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        tokens = next((message.get("tokens") for message in reversed(messages) if message["role"] == "assistant"), None)
        if tokens is None:
            return messages
        return [*messages[:-1], {**messages[-1], "content": f"{messages[-1]['content']}\n\ncontext: {tokens} of {self.max_prompt_tokens} tokens"}]

    @staticmethod
    def _request(instructions: str, tokens: int, metered: list[dict[str, Any]], response_grammar: dict[str, Any], /) -> tuple[Reply, str | None]:
        assert False, "Model subclasses must implement __call__"

    @staticmethod
    def _complete(instructions: str, tokens: int, /) -> "Model.Sample":
        assert False, "Model subclasses must implement plain text completion"

    def _sample(self, requests: list[tuple[str, int]]) -> list["Model.Sample"]:
        if self._complete is Model._complete:
            return [(self._complete_text([{"role": "user", "content": text}]), "stop", None) for text, _ in requests]
        assert not self.closed, f"{self.name} client is closed"
        prompts = [Model._plain([{"role": "user", "content": text}], self.max_prompt_tokens) for text, _ in requests]
        return [self._complete(*prompt) for prompt in prompts]

    def _complete_text(self, messages: list[dict[str, Any]]) -> str:
        assert not self.closed, f"{self.name} client is closed"
        text, _, _ = self._complete(*Model._plain(messages, self.max_prompt_tokens))
        assert text is not None, f"{self.name} failed: reply cut off"
        return text

    @staticmethod
    def _parse_calls(reply: Reply, strict: bool) -> tuple[Reply, str | None]:
        decode = Model._object.validate_json if strict else json.loads
        try:
            batch = decode(reply.content)
            if strict:
                Model._batch.validate(batch)
            parsed = [(c["name"], decode(c["arguments"])) for c in batch["calls"]]
        except (ValidationError, ValueError, TypeError, KeyError, RecursionError):
            parsed = None
        if parsed is None or any(not isinstance(name, str) or (strict and not name) or not isinstance(arguments, dict) for name, arguments in parsed):
            return reply, Model.bad_calls_error
        return Reply(reply.reasoning, reply.content, parsed, reply.usage, reply.model, reply.error), None

    def _respond(self, messages: list[dict[str, Any]], tools: list[dict[str, object]], *, response_grammar: dict[str, Any] | None = None) -> tuple[Reply, str | None]:
        assert not self.closed, f"{self.name} client is closed"
        history = [{k: v for k, v in message.items() if k not in ("reasoning", "tokens", "images")} for message in messages]
        schema = self._schema if response_grammar is None else response_grammar
        prompt = self._chat_prompt if response_grammar is None else self._reply
        if not self._supports_schema:
            prompt = f"{prompt} Return only raw JSON matching this schema.\nJSON schema: {json.dumps(schema)}"
        elif response_grammar is not None:
            prompt = f"{prompt} Return only raw JSON matching the required schema."
        payload = {"tools": tools, "messages": history} if response_grammar is None else history
        instructions = f"{prompt}\n\n{json.dumps(payload)}"
        reply, err = self._request(instructions, Model._tokens(instructions), messages, schema)
        if err is not None:
            return reply, err
        if response_grammar is not None:
            return Reply(reply.reasoning, reply.content.strip(), reply.calls, reply.usage, reply.model, reply.error), None
        return Model._parse_calls(reply, self._strict_calls)

    @staticmethod
    def discover_models() -> dict[str, type["Model"]]:
        discover_tools()
        return dict(sorted(Model._models.items()))

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    @overload
    def __call__(self, messages: list[dict[str, Any]], tools: list[dict[str, object]], *, response_grammar: dict[str, Any] | None = None) -> tuple[Reply, str | None]: ...

    @overload
    def __call__(self, messages: list[dict[str, Any]]) -> str: ...

    @overload
    def __call__(self, *, requests: list[tuple[str, int]]) -> list["Model.Sample"]: ...

    def __call__(self, messages: list[dict[str, Any]] | None = None, tools: list[dict[str, object]] | None = None, *, response_grammar: dict[str, Any] | None = None, requests: list[tuple[str, int]] | None = None) -> tuple[Reply, str | None] | str | list["Model.Sample"]:
        if requests is not None:
            assert messages is None and tools is None and response_grammar is None, "requests must be used alone"
            return self._sample(requests)
        assert messages is not None, "messages are required"
        if tools is None:
            assert response_grammar is None, "response_grammar requires a tools list"
            return self._complete_text(messages)
        if response_grammar is not None:
            assert not tools, "response_grammar cannot be used with tools"
            self._check_schema(response_grammar)
        reply, err = self._respond(self._metered(messages), tools, response_grammar=response_grammar)
        if response_grammar is None or err is not None:
            return reply, err
        return self._validate_reply(reply, response_grammar)

    def __init_subclass__(cls, *, abstract: bool = False) -> None:
        super().__init_subclass__()
        if abstract:
            return
        cls.name = re.sub(r"(?<=[a-z])(?=[A-Z])", "-", cls.__name__).lower()
        Model._models[cls.name] = cls

    @overload
    def __new__(cls, prompt: str | list[dict[str, Any]], tools: list[dict[str, object]] | None = None, *, response_grammar: dict[str, Any] | None = None, **config: Any) -> tuple[Reply, str | None]: ...

    @overload
    def __new__(cls, *args: Any, **config: Any) -> Self: ...

    def __new__(cls, *args: Any, **kwargs: Any) -> Self | tuple[Reply, str | None]:
        if (args[0] if args else kwargs.get("prompt")) is None:
            return object.__new__(cls)
        parameters = list(inspect.signature(cls.__init__).parameters.values())[1:]
        if any(p.name == "prompt" or p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL) for p in parameters):
            return object.__new__(cls)
        return Model._from_prompt(cls, *args, **kwargs)


class HarnessWrapper(Model, abstract=True):
    default_model: ClassVar[str]
    default_reasoning_effort: ClassVar[str | None] = None
    binary: ClassVar[str]
    context_window: int
    reserve = 32768
    _context_windows: ClassVar[dict[str, int]] = {}
    _reserves: ClassVar[dict[str, int]] = {}
    model: str
    reasoning_effort: str | None
    timeout: float = 1800
    max_output: int = 16 << 20
    base_env: ClassVar[tuple[str, ...]] = ("PATH", "TZ", "LANG", "LC_ALL", "LC_CTYPE", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS", "CURL_CA_BUNDLE", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "no_proxy", "all_proxy")
    auth_env: ClassVar[tuple[str, ...]] = ()
    _supports_schema: ClassVar[bool]
    _usage_key: ClassVar[str] = "output_tokens"
    _grammar_parse_error: ClassVar[bool] = False
    _state_spec: ClassVar[tuple[str, tuple[str, ...], str] | None] = None
    _image_tokens: ClassVar[int] = 2000
    _max_images: ClassVar[int] = 16
    _max_image_bytes: ClassVar[int] = 20 << 20

    def _stdout_bounds(self, instructions: str) -> tuple[int, Callable[[bytes], bytes]]:
        return self.max_output, bytes

    @staticmethod
    def _state_env(home: Path) -> tuple[dict[str, str], list[tuple[str, tuple[str, ...], str, Path]]]:
        return {}, []

    def _command(self, _tmp: str, _instructions: str, _schema: str | None, /) -> tuple[list[str], str | None]:
        assert False, f"{self.binary} must implement _command"

    def _parse(self, _events: list[dict[str, Any]], _stdout: str, _structured: bool = False, /) -> tuple[Reply, dict[str, Any] | None]:
        assert False, f"{self.binary} must implement _parse"

    def _isolated(self, stack: ExitStack) -> tuple[Path, Path, dict[str, str]]:
        base = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=f"{self.binary}-"))).resolve()
        cwd, home, tmpdir = base / "cwd", base / "home", base / "tmp"
        for directory in (cwd, home, tmpdir):
            directory.mkdir(mode=0o700)
        return cwd, tmpdir, self._env(cwd, home, tmpdir)

    @override
    def _complete(self, instructions: str, _tokens: int, /) -> Model.Sample:
        reply, err = self._execute_cli(instructions, None)
        assert err is None, err
        tokens = reply.usage.get("completion_tokens")
        assert tokens is None or (type(tokens) is int and tokens >= 0), f"{self.binary} failed: invalid usage"
        return (reply.content, "stop", tokens)

    @staticmethod
    def _kill_group(process: Popen[bytes]) -> None:
        if process.returncode is not None:
            return
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()

    @staticmethod
    def _poll_events(poll: select.poll, remaining: dict[int, int], out_fd: int, buffers: tuple[bytearray, bytearray, int, Callable[[bytes], bytes]], wait: float) -> tuple[dict[int, int], bool, bool]:
        out, err, max_output, filter_chunk = buffers
        updated = dict(remaining)
        events = poll.poll(max(0, min(wait * 1000, 50)))
        for fd, _ in events:
            chunk = os.read(fd, min(65536, updated[fd] + 1))
            data = filter_chunk(chunk) if fd == out_fd else chunk
            updated[fd] -= len(chunk)
            out.extend(data) if fd == out_fd else (err.extend(data), err.__delitem__(slice(None, -4096)))
            if updated[fd] < 0 or len(out) > max_output:
                return updated, True, bool(events)
            if not chunk:
                poll.unregister(fd)
                del updated[fd]
        return updated, False, bool(events)

    def _reap_if_exited(self, process: Popen[bytes], has_remaining: bool, deadline: float) -> tuple[bool, float]:
        if process.returncode is not None or not os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
            return False, deadline
        assert time.monotonic() < deadline, f"{self.binary} failed: timed out after {self.timeout} seconds"
        HarnessWrapper._kill_group(process)
        return not has_remaining, min(deadline, time.monotonic() + 1)

    def _run(self, stack: ExitStack, command: list[str], cwd: Path, env: dict[str, str], deadline: float, *, stdin: int | IO[bytes], bounds: tuple[int, Callable[[bytes], bytes]]) -> tuple[int | None, bytearray, bytearray]:
        input_limit, filter_chunk = bounds
        process = stack.enter_context(Popen(command, cwd=str(cwd), stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, env=env))
        stack.callback(HarnessWrapper._kill_group, process)
        assert process.stdout is not None and process.stderr is not None
        out_fd, err_fd = process.stdout.fileno(), process.stderr.fileno()
        out, err = bytearray(), bytearray()
        remaining = {out_fd: input_limit, err_fd: self.max_output}
        poll = select.poll()
        for fd in remaining:
            poll.register(fd, select.POLLIN)
        while remaining or process.returncode is None:
            done, deadline = self._reap_if_exited(process, bool(remaining), deadline)
            if done:
                break
            wait = deadline - time.monotonic()
            remaining, overflow, had_events = HarnessWrapper._poll_events(poll, remaining, out_fd, (out, err, self.max_output, filter_chunk), wait)
            if overflow:
                return None, out, err
            if wait <= 0 and (process.returncode is None or not had_events):
                assert process.returncode is not None and out_fd not in remaining, f"{self.binary} failed: timed out after {self.timeout} seconds"
                break
        return process.returncode, out, err

    def _prepare_state(self, home: Path) -> dict[str, str]:
        env: dict[str, str] = {}
        links: list[tuple[str, tuple[str, ...], str, Path]] = []
        if self._state_spec is not None:
            rel_dir, env_vars, auth_file = self._state_spec
            state_dir = home / rel_dir
            state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            env.update({var: str(state_dir) for var in env_vars})
            links.append((f"~/{rel_dir}", env_vars, auth_file, state_dir / auth_file))
        extra, extra_links = self._state_env(home)
        for default, names, filename, dst in (*links, *extra_links):
            raw = next((value for name in names if (value := os.environ.get(name, "").strip())), default)
            path = Path(raw).expanduser().absolute() / filename
            if path.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                dst.symlink_to(path)
        return env | extra

    def _env(self, cwd: Path, home: Path, tmpdir: Path) -> dict[str, str]:
        xdg = {"XDG_CONFIG_HOME": home / ".config", "XDG_DATA_HOME": home / ".local" / "share", "XDG_STATE_HOME": home / ".local" / "state", "XDG_CACHE_HOME": home / ".cache"}
        for directory in xdg.values():
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        env = {key: value for key in (*self.base_env, *self.auth_env) if (value := os.environ.get(key)) is not None}
        paths: list[str] = []
        for entry in os.get_exec_path(env):
            with suppress(FileNotFoundError):
                paths.append(entry if os.path.isabs(entry) else str(Path(entry).absolute()))
        env["PATH"] = os.pathsep.join(paths) or os.devnull
        env.setdefault("LANG", "C.UTF-8")
        env.update({"HOME": str(home), "TMPDIR": str(tmpdir), "TERM": "dumb", "GIT_CEILING_DIRECTORIES": str(cwd.parent), "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_TERMINAL_PROMPT": "0", "GIT_DISCOVERY_ACROSS_FILESYSTEM": "0", **{key: str(path) for key, path in xdg.items()}})
        return env | self._prepare_state(home)

    @staticmethod
    def _cli_events(stdout: str) -> list[dict[str, Any]]:
        return [jsonyx.loads(line) for line in stdout.split("\n") if line.lstrip().startswith("{")]

    def _cli_usage(self, event: dict[str, Any]) -> dict[str, Any]:
        usage = event.get("usage")
        tokens = usage.get(self._usage_key) if isinstance(usage, dict) else None
        assert type(tokens) is int and tokens >= 0, f"{self.binary} failed: invalid usage"
        return {"completion_tokens": tokens}

    def _finish_cli(self, code: int | None, out: bytearray, err: bytearray, structured: bool) -> tuple[Reply, str | None]:
        if code is None:
            return Reply(error="length"), f"{self.binary} failed: output exceeded {self.max_output} bytes"
        stdout, stderr = out.decode("utf-8", errors="replace"), err.decode("utf-8", errors="replace")
        assert code == 0, f"{self.binary} failed: {stdout[-500:]}{stderr[-500:]}"
        parse_errors = (jsonyx.JSONSyntaxError, ValueError) if self._grammar_parse_error else ()
        try:
            events = HarnessWrapper._cli_events(stdout)
        except parse_errors as error:
            assert False, f"reply violates response grammar: {error}" if structured else str(error)
        reply, usage_event = self._parse(events, stdout, structured)
        usage = self._cli_usage(usage_event) if usage_event is not None else reply.usage
        return Reply(reply.reasoning, reply.content, reply.calls, usage, reply.model, reply.error), self.cut_off_error if reply.error == "length" else None

    @staticmethod
    def _collect_images(metered: list[dict[str, Any]]) -> tuple[tuple[str, bytes], ...]:
        images: list[tuple[str, bytes]] = []
        for message in metered:
            for item in message.get("images", ()):
                assert isinstance(item, tuple) and len(item) == 2, "invalid PNG image attachment"
                label, png = item
                assert isinstance(label, str) and isinstance(png, bytes) and png.startswith(b"\x89PNG\r\n\x1a\n"), "invalid PNG image attachment"
                images.append((label, png))
        return tuple(images)

    @staticmethod
    def _stage_images(tmpdir: Path, images: tuple[tuple[str, bytes], ...]) -> list[tuple[str, Path]]:
        if not images:
            return []
        img_dir = tmpdir / "images"
        img_dir.mkdir(mode=0o700)
        staged: list[tuple[str, Path]] = []
        for index, (label, png) in enumerate(images, start=1):
            path = img_dir / f"image-{index}.png"
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(png)
            staged.append((label, path))
        return staged

    def _attach_images(self, command: list[str], instructions: str, images: list[tuple[str, Path]]) -> tuple[list[str], str]:
        assert not images, f"{self.binary} does not support images"
        return command, instructions

    @staticmethod
    def _rpc_session(_ctx: tuple[Path, dict[str, str], str, str | None], _images: tuple[tuple[str, bytes], ...], /) -> tuple[list[str], Generator[tuple[bytes, bool, tuple[Reply, str | None] | None], bytes | None, None]] | None:
        return None

    @staticmethod
    def _rpc_close_in(poll: select.poll, stdin: IO[bytes], in_fd: int, flags: tuple[bool, bool]) -> tuple[bool, bool]:
        in_open, in_reg = flags
        if in_reg:
            poll.unregister(in_fd)
        if in_open:
            with suppress(OSError):
                stdin.close()
        return False, False

    @staticmethod
    def _rpc_queue_in(handles: tuple[select.poll, IO[bytes], int], in_state: tuple[bytes, int, bool, bool, bool], data: bytes, want_close: bool) -> tuple[bytes, int, bool, bool, bool]:
        poll, stdin, in_fd = handles
        pending, offset, close_in, in_open, in_reg = in_state
        close_in = close_in or want_close
        if data and in_open:
            pending = pending[offset:] + data
            offset = 0
            if not in_reg:
                poll.register(in_fd, select.POLLOUT)
                in_reg = True
        if close_in and in_open and offset >= len(pending):
            in_open, in_reg = HarnessWrapper._rpc_close_in(poll, stdin, in_fd, (in_open, in_reg))
        return pending, offset, close_in, in_open, in_reg

    @staticmethod
    def _rpc_flush_in(handles: tuple[select.poll, IO[bytes], int], state: tuple[bytes, int, bool, bool, bool], revents: int) -> tuple[bytes, int, bool, bool, bool]:
        poll, stdin, in_fd = handles
        pending, offset, close_in, in_open, in_reg = state
        if not in_open:
            return state
        if revents & (select.POLLERR | select.POLLHUP | select.POLLNVAL):
            in_open, in_reg = HarnessWrapper._rpc_close_in(poll, stdin, in_fd, (in_open, in_reg))
            return b"", 0, close_in, in_open, in_reg
        try:
            written = os.write(in_fd, memoryview(pending)[offset : offset + 65536])
        except BlockingIOError:
            return state
        except BrokenPipeError:
            in_open, in_reg = HarnessWrapper._rpc_close_in(poll, stdin, in_fd, (in_open, in_reg))
            return b"", 0, close_in, in_open, in_reg
        offset += written
        if offset < len(pending):
            return pending, offset, close_in, in_open, in_reg
        if close_in:
            in_open, in_reg = HarnessWrapper._rpc_close_in(poll, stdin, in_fd, (in_open, in_reg))
            return b"", 0, True, in_open, in_reg
        poll.unregister(in_fd)
        return b"", 0, False, in_open, False

    @staticmethod
    def _rpc_feed_lines(driver: Generator[tuple[bytes, bool, tuple[Reply, str | None] | None], bytes | None, None], buf: bytes, in_state: tuple[bytes, int, bool, bool, bool], handles: tuple[select.poll, IO[bytes], int]) -> tuple[bytes, tuple[bytes, int, bool, bool, bool]]:
        current, state = buf, in_state
        while (nl := current.find(b"\n")) != -1:
            line, current = current[: nl + 1], current[nl + 1 :]
            data, want_close, _ = driver.send(line)
            state = HarnessWrapper._rpc_queue_in(handles, state, data, want_close)
        return current, state

    @staticmethod
    def _rpc_read_out(driver: Generator[tuple[bytes, bool, tuple[Reply, str | None] | None], bytes | None, None], chunk: bytes, out_state: tuple[bytes, bytes, tuple[bytes, int, bool, bool, bool]], handles: tuple[select.poll, IO[bytes], int]) -> tuple[bytes, bytes, tuple[bytes, int, bool, bool, bool]]:
        out_buf, out_tail, in_state = out_state
        if not chunk:
            if out_buf:
                data, want_close, _ = driver.send(out_buf)
                in_state = HarnessWrapper._rpc_queue_in(handles, in_state, data, want_close)
            return b"", out_tail, in_state
        out_tail = (out_tail + chunk)[-500:]
        out_buf, in_state = HarnessWrapper._rpc_feed_lines(driver, out_buf + chunk, in_state, handles)
        return out_buf, out_tail, in_state

    @staticmethod
    def _rpc_step(handles: tuple[select.poll, IO[bytes], int, int], driver: Generator[tuple[bytes, bool, tuple[Reply, str | None] | None], bytes | None, None], state: tuple[dict[int, int], bytes, bytes, bytes, tuple[bytes, int, bool, bool, bool]], wait: float) -> tuple[tuple[dict[int, int], bytes, bytes, bytes, tuple[bytes, int, bool, bool, bool]], bool, bool]:
        poll, stdin, in_fd, out_fd = handles
        remaining, out_buf, out_tail, err, in_state = state
        updated = dict(remaining)
        events = poll.poll(max(0, min(wait * 1000, 50)))
        for fd, revents in events:
            if fd == in_fd:
                in_state = HarnessWrapper._rpc_flush_in((poll, stdin, in_fd), in_state, revents)
                continue
            chunk = os.read(fd, min(65536, updated[fd] + 1))
            updated[fd] -= len(chunk)
            if updated[fd] < 0:
                return (updated, out_buf, out_tail, err, in_state), True, True
            if not chunk:
                poll.unregister(fd)
                del updated[fd]
            if fd == out_fd:
                out_buf, out_tail, in_state = HarnessWrapper._rpc_read_out(driver, chunk, (out_buf, out_tail, in_state), (poll, stdin, in_fd))
            else:
                err = (err + chunk)[-4096:]
        return (updated, out_buf, out_tail, err, in_state), False, bool(events)

    def _finish_rpc(self, code: int | None, tails: tuple[bytes, bytes], driver: Generator[tuple[bytes, bool, tuple[Reply, str | None] | None], bytes | None, None]) -> tuple[Reply, str | None]:
        stdout, stderr = tails[0].decode("utf-8", errors="replace"), tails[1].decode("utf-8", errors="replace")
        assert code == 0, f"{self.binary} failed: {stdout}{stderr[-500:]}"
        _, _, final = driver.send(None)
        assert final is not None, f"{self.binary} failed: missing response"
        reply, err_msg = final
        return reply, self.cut_off_error if reply.error == "length" else err_msg

    def _run_rpc(self, stack: ExitStack, run_ctx: tuple[Path, dict[str, str], float], session: tuple[list[str], Generator[tuple[bytes, bool, tuple[Reply, str | None] | None], bytes | None, None]]) -> tuple[Reply, str | None]:
        (cwd, env, deadline), (command, driver) = run_ctx, session
        process = stack.enter_context(Popen(command, cwd=str(cwd), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, env=env))
        stack.callback(HarnessWrapper._kill_group, process)
        assert process.stdin is not None and process.stdout is not None and process.stderr is not None
        in_fd, out_fd, err_fd = process.stdin.fileno(), process.stdout.fileno(), process.stderr.fileno()
        os.set_blocking(in_fd, False)
        poll = select.poll()
        poll.register(out_fd, select.POLLIN)
        poll.register(err_fd, select.POLLIN)
        in_state = HarnessWrapper._rpc_queue_in((poll, process.stdin, in_fd), (b"", 0, False, True, False), *next(driver)[:2])
        state: tuple[dict[int, int], bytes, bytes, bytes, tuple[bytes, int, bool, bool, bool]] = ({out_fd: self.max_output, err_fd: self.max_output}, b"", b"", b"", in_state)
        while state[0] or process.returncode is None:
            done, deadline = self._reap_if_exited(process, bool(state[0]), deadline)
            if done:
                break
            wait = deadline - time.monotonic()
            state, overflow, had_events = HarnessWrapper._rpc_step((poll, process.stdin, in_fd, out_fd), driver, state, wait)
            if overflow:
                return Reply(error="length"), f"{self.binary} failed: output exceeded {self.max_output} bytes"
            if wait <= 0 and (process.returncode is None or not had_events):
                assert process.returncode is not None and out_fd not in state[0], f"{self.binary} failed: timed out after {self.timeout} seconds"
                break
        return self._finish_rpc(process.returncode, (state[2], state[3]), driver)

    def _execute_cli(self, instructions: str, schema: str | None, images: tuple[tuple[str, bytes], ...] = ()) -> tuple[Reply, str | None]:
        assert type(self.max_output) is int and self.max_output > 0, f"{self.binary} failed: invalid output limit"
        with ExitStack() as stack:
            cwd, tmpdir, env = self._isolated(stack)
            if (session := self._rpc_session((cwd, env, instructions, schema), images)) is not None:
                return self._run_rpc(stack, (cwd, env, time.monotonic() + self.timeout), session)
            command, stdin = self._command(str(cwd), instructions, schema)
            command, final_instructions = self._attach_images(command, instructions, HarnessWrapper._stage_images(tmpdir, images))
            if stdin is None:
                (cwd / "instructions.md").write_text(final_instructions)
            if schema is not None and self._supports_schema:
                (cwd / "schema.json").write_text(schema)
            stdin_arg: int | IO[bytes] = subprocess.DEVNULL
            if stdin is not None:
                stdin_file = stack.enter_context(tempfile.TemporaryFile(dir=tmpdir))
                stdin_file.write(stdin.encode("utf-8"))
                stdin_file.seek(0)
                stdin_arg = stdin_file
            code, out, err = self._run(stack, command, cwd, env, time.monotonic() + self.timeout, stdin=stdin_arg, bounds=self._stdout_bounds(final_instructions))
        return self._finish_cli(code, out, err, schema is not None)

    @override
    def _request(self, instructions: str, tokens: int, metered: list[dict[str, Any]], response_grammar: dict[str, Any], /) -> tuple[Reply, str | None]:
        schema = json.dumps(response_grammar)
        try:
            images = HarnessWrapper._collect_images(metered) if self.supports_images else ()
            total = tokens + self._image_tokens * len(images)
            if total > self.max_prompt_tokens or len(images) > self._max_images or sum(len(png) for _, png in images) > self._max_image_bytes:
                return Reply(usage={"prompt_tokens": max(total, self.max_prompt_tokens + 1), "completion_tokens": 0}), self.context_full_error
            reply, err = self._execute_cli(instructions, schema, images)
        except (AssertionError, jsonyx.JSONSyntaxError, ValueError, KeyError, TypeError, OSError, RecursionError) as e:
            return Reply(usage={"prompt_tokens": tokens, "completion_tokens": 0}), f"error: {str(e)[:1000]}"
        usage = {"completion_tokens": 0, **reply.usage, "prompt_tokens": total}
        if err is not None and not err.startswith("error: "):
            err = f"error: {err[:1000]}"
        return Reply(reply.reasoning, reply.content, reply.calls, usage, reply.model, reply.error), err

    @staticmethod
    def _nonempty(value: object, label: str) -> str:
        assert isinstance(value, str), f"{label} must be a non-empty string"
        text = value.strip()
        assert text and not text.startswith("-") and all("!" <= c <= "~" for c in text), f"{label} is invalid"
        return text

    def __init__(self, *, model: str | None = None, reasoning_effort: str | None = None, timeout: float | None = None, max_output: int | None = None) -> None:
        assert shutil.which(self.binary), f"{self.binary} is not installed"
        selected = self.default_model if model is None else HarnessWrapper._nonempty(model, f"{self.binary} model")
        effort = self.default_reasoning_effort if reasoning_effort is None else HarnessWrapper._nonempty(reasoning_effort, f"{self.binary} reasoning_effort")
        self.timeout = self.timeout if timeout is None else timeout
        self.max_output = self.max_output if max_output is None else max_output
        assert type(self.timeout) in (int, float) and math.isfinite(self.timeout) and self.timeout > 0, f"{self.binary} failed: invalid timeout"
        assert type(self.max_output) is int and self.max_output > 0, f"{self.binary} failed: invalid output limit"
        self.model = selected
        self.reasoning_effort = effort
        self.context_window = self._context_windows.get(selected, self.context_window)
        self.reserve = self._reserves.get(selected, self.reserve)
        self.max_prompt_tokens = self.context_window - self.reserve
