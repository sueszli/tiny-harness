import json
from pathlib import Path
from typing import Any, ClassVar, override

from tiny_harness.llms.model import HarnessWrapper, Reply


class Codex(HarnessWrapper):
    supports_images: bool = True
    binary = "codex"
    default_model = "gpt-6-luna"
    default_reasoning_effort = "xhigh"
    context_window = 272000
    _context_windows: ClassVar[dict[str, int]] = {"gpt-6-luna": 272000, "gpt-6.2-astra": 272000, "gpt-6.2-sol": 500000, "gpt-6.1-terra": 500000}
    auth_env = ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID")
    tools = ("apps", "browser_use", "browser_use_external", "code_mode", "code_mode_host", "code_mode_only", "computer_use", "goals", "hooks", "image_generation", "multi_agent", "multi_agent_v2", "plugins", "shell_tool", "sleep_tool", "tool_suggest", "unified_exec", "view_image")
    _items = ("reasoning", "agent_message", "todo_list", "error")
    _state_spec = (".codex", ("CODEX_HOME",), "auth.json")

    def _model_catalog(self, tmp: str) -> str:
        catalog = Path(tmp).parent / "tmp" / "model_catalog.json"
        levels = [{"effort": self.reasoning_effort, "description": self.reasoning_effort}] if self.reasoning_effort is not None else []
        model: dict[str, Any] = {"slug": self.model, "display_name": self.model, "default_reasoning_level": self.reasoning_effort, "supported_reasoning_levels": levels, "shell_type": "disabled", "visibility": "list", "supported_in_api": True, "priority": 1, "base_instructions": "", "supports_reasoning_summaries": False, "support_verbosity": False, "truncation_policy": {"mode": "tokens", "limit": 10000}, "supports_parallel_tool_calls": False, "context_window": self.context_window, "effective_context_window_percent": 95, "experimental_supported_tools": [], "input_modalities": ["text", "image"], "tool_mode": "direct", "multi_agent_version": "disabled", "apply_patch_tool_type": None, "supports_search_tool": False, "supports_image_detail_original": True}
        catalog.write_text(json.dumps({"models": [model]}), encoding="utf-8")
        return str(catalog)

    @override
    def _attach_images(self, command: list[str], instructions: str, images: list[tuple[str, Path]]) -> tuple[list[str], str]:
        if not images:
            return command, instructions
        flags = [arg for _, path in images for arg in ("--image", str(path))]
        manifest = "\n".join(f"{index}. {label}" for index, (label, _) in enumerate(images, start=1))
        return [*command[:-1], *flags, "--", command[-1]], f"{instructions}\n\nAttached images (in order):\n{manifest}"

    @override
    def _command(self, tmp: str, instructions: str, schema: str | None) -> tuple[list[str], str | None]:
        disable = [flag for feature in Codex.tools for flag in ("--disable", feature)]
        effort = ["-c", f"model_reasoning_effort={json.dumps(self.reasoning_effort)}"] if self.reasoning_effort is not None else []
        catalog = self._model_catalog(tmp)
        command = [self.binary, "exec", "--json", "--ephemeral", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check", "--no-subagents", *disable, "-c", 'web_search="disabled"', "-s", "read-only", "-c", 'approval_policy="never"', "-c", "include_permissions_instructions=false", "-c", "include_environment_context=false", "-m", self.model, *effort, "-c", f"model_catalog_json={json.dumps(catalog)}", "-c", f"model_instructions_file={json.dumps(f'{tmp}/instructions.md')}"]
        return [*command, *(["--output-schema", f"{tmp}/schema.json"] if schema is not None else []), "Reply as your instructions say."], None

    @staticmethod
    def _handle_event(event: dict[str, Any], has_completions: bool) -> tuple[str | None, str | None, bool, dict[str, Any] | None]:
        match event:
            case {"type": "item.completed", "item": {"type": "reasoning", "text": str(text)}}:
                return text, None, False, None
            case {"type": "item.completed", "item": {"type": "agent_message", "text": str(text)}}:
                assert not has_completions, "codex failed: agent message after turn.completed"
                return None, text, False, None
            case {"type": "item.completed", "item": {"type": "reasoning" | "agent_message" as kind}}:
                assert False, f"codex failed: invalid {kind} item"
            case {"type": "item.started" | "item.updated" | "item.completed", "item": {"type": str(kind)}}:
                assert kind in Codex._items, f"codex failed: it used its own tools: {[kind]}"
            case {"type": "item.started" | "item.updated" | "item.completed"}:
                assert False, "codex failed: invalid item"
            case {"type": "turn.failed"}:
                return None, None, True, None
            case {"type": "turn.completed"}:
                return None, None, False, event
        return None, None, False, None

    @override
    def _parse(self, events: list[dict[str, Any]], stdout: str, _structured: bool = False) -> tuple[Reply, dict[str, Any] | None]:
        failed = False
        completions: list[dict[str, Any]] = []
        reasoning: list[str] = []
        message = ""
        for event in events:
            thought, text, is_failed, done = Codex._handle_event(event, bool(completions))
            if thought is not None:
                reasoning.append(thought)
            if text is not None:
                message = text
            failed = failed or is_failed
            if done is not None:
                completions.append(done)
        assert not failed and len(completions) == 1, f"codex failed: {stdout[-500:]}"
        done = completions[0]
        return Reply("\n\n".join(reasoning), message, [], {}, done.get("model")), done
