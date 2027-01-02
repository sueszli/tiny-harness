import json
import os
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, ClassVar, override

import jsonyx
from boltons.iterutils import research

from tiny_harness.llms.model import HarnessWrapper, Reply


class Pi(HarnessWrapper):
    supports_images: bool = True
    binary = "pi"
    default_model = "gpt-6.3-astra"
    default_reasoning_effort = "low"
    context_window = 272000
    _context_windows: ClassVar[dict[str, int]] = {"gpt-6.3-astra": 1_050_000}
    _reserves: ClassVar[dict[str, int]] = {"gpt-6.3-astra": 128_000}
    _provider = "openai"
    _input_limit = 16 * 1024 * 1024
    auth_env = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID")
    _supports_schema = False
    _usage_key: ClassVar[str] = "output"
    _catalogs: ClassVar[dict[tuple[str, str], tuple[str, str]]] = {("openai", "gpt-6.3-astra"): ("openai-responses", "https://api.openai.com/v1")}
    _state_spec = (".pi/agent", ("PI_CODING_AGENT_DIR",), "auth.json")

    @staticmethod
    def _is_tool(_path: object, _key: object, node: Any) -> bool:
        return isinstance(node, dict) and (str(node.get("type", "")).lower().startswith("tool") or node.get("role") == "toolResult" or node.get("stopReason") == "toolUse")

    @staticmethod
    def _uses_tool(value: Any) -> bool:
        return bool(research([value], Pi._is_tool, reraise=True))

    @staticmethod
    def _filter_line(line: bytes, limit: int) -> bytes:
        try:
            event = jsonyx.loads(line)
        except (jsonyx.JSONSyntaxError, ValueError, RecursionError):
            return line
        assert not Pi._uses_tool(event), "pi failed: it used its own tools"
        match event:
            case {"type": "message_start" | "message_end", "message": {"role": "user"}} | {"type": "agent_end", "messages": list()}:
                return b""
            case {"type": "message_update" | "message_start" | "turn_end"} if len(line) <= limit:
                return b""
        return line

    @staticmethod
    def _filter_stdout_chunk(pending: bytes, output_limit: int, line_limit: int, chunk: bytes) -> tuple[bytes, bytes]:
        kept = bytearray()
        buf = pending
        for part in chunk.splitlines(keepends=True) if chunk else [b""]:
            buf += part
            if len(buf) > line_limit:
                return buf, buf
            if part and not part.endswith((b"\n", b"\r")):
                continue
            kept.extend(Pi._filter_line(buf, output_limit))
            buf = b""
        return buf, bytes(kept)

    @staticmethod
    def _line_filter(output_limit: int, line_limit: int) -> Generator[bytes, bytes, None]:
        pending = b""
        out = b""
        while True:
            chunk = yield out
            pending, out = Pi._filter_stdout_chunk(pending, output_limit, line_limit, chunk)

    @override
    def _stdout_bounds(self, instructions: str, images: tuple[tuple[str, bytes], ...]) -> tuple[int, Callable[[bytes], bytes]]:
        image_echo = sum(4 * ((len(png) + 2) // 3) + 512 for _, png in images)
        line_limit = self.max_output + len(json.dumps(instructions)) + image_echo + 1024
        input_limit = max(self._input_limit, self.max_output) + 3 * image_echo
        filt = Pi._line_filter(self.max_output, line_limit)
        next(filt)
        return input_limit, filt.send

    @override
    def _state_env(self, home: Path) -> tuple[dict[str, str], list[tuple[str, tuple[str, ...], str, Path]]]:
        if (catalog := self._catalogs.get((self._provider, self.model))) is not None:
            api, base_url = catalog
            model = {"id": self.model, "reasoning": True, "contextWindow": self.context_window, "maxTokens": self.reserve, "input": ["text", "image"]}
            (home / ".pi" / "agent" / "models.json").write_text(json.dumps({"providers": {self._provider: {"api": api, "baseUrl": base_url, "models": [model]}}}))
        return {}, []

    @override
    def _attach_images(self, command: list[str], instructions: str, images: list[tuple[str, Path]]) -> tuple[list[str], str]:
        if not images:
            return command, instructions
        manifest = "Attached images (in order):\n" + "\n".join(f"{index}. {json.dumps(label)}" for index, (label, _) in enumerate(images, start=1))
        labels = images[0][1].parent / "labels.txt"
        with os.fdopen(os.open(labels, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as handle:
            handle.write(manifest)
        return [*command, f"@{labels}", *[f"@{path}" for _, path in images]], f"{instructions}\n\n{manifest}"

    @override
    def _command(self, tmp: str, instructions: str, schema: str | None) -> tuple[list[str], str | None]:
        thinking = ["--thinking", self.reasoning_effort] if self.reasoning_effort is not None else []
        return [self.binary, "-p", "--mode", "json", "--provider", self._provider, "--model", self.model, *thinking, "--no-tools", "--no-extensions", "--no-mcp", "--no-session", "--no-skills", "--no-context-files", "--no-prompt-templates"], instructions

    @override
    def _parse(self, events: list[dict[str, Any]], stdout: str, structured: bool = False) -> tuple[Reply, dict[str, Any] | None]:
        assert not Pi._uses_tool(events), "pi failed: it used its own tools"
        messages = [event.get("message") for event in events if event.get("type") == "message_end"]
        assert all(isinstance(msg, dict) for msg in messages), "pi failed: invalid message_end"
        out = next((msg for msg in reversed(messages) if isinstance(msg, dict) and msg.get("role") == "assistant"), None)
        assert out, f"pi failed: {stdout[-500:]}"
        stop_reason = out.get("stopReason")
        assert isinstance(stop_reason, str), f"pi failed: {stdout[-500:]}"
        cut = structured and stop_reason == "length"
        assert cut or stop_reason == "stop", f"pi failed: {out.get('errorMessage') or stop_reason}"
        content = out.get("content")
        blocks: dict[str, list[str]] = {"thinking": [], "text": []}
        if not (cut and content is None):
            assert isinstance(content, list), "pi failed: invalid message content"
            for block in content:
                assert isinstance(block, dict), "pi failed: invalid content block"
                if (tag := block.get("type")) in ("text", "thinking"):
                    assert isinstance(block.get(tag), str), f"pi failed: invalid {tag} block"
                    blocks[tag].append(block[tag])
        usage_event = None if cut and out.get("usage") is None else out
        return Reply("\n\n".join(blocks["thinking"]), "".join(blocks["text"]), [], {}, out.get("responseModel"), "length" if cut else None), usage_event
