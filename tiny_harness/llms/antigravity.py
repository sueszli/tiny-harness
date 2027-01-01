import json
import os
from pathlib import Path
from typing import Any, ClassVar, override

from tiny_harness.llms.model import HarnessWrapper, Reply


class Antigravity(HarnessWrapper):
    binary = "agy"
    default_model = "gemini-4-neon"
    context_window = 65536
    _default_effort: ClassVar[str] = "low"
    _efforts: ClassVar[tuple[str, ...]] = ("low", "medium", "high", "xhigh")
    auth_env = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", "GOOGLE_GEMINI_BASE_URL", "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE", "AGY_ADC_AUTH")
    _deny = json.dumps({"toolPermission": "strict", "permissions": {"deny": ["command(*)", "read_file(*)", "write_file(*)", "read_url(*)", "execute_url(*)", "mcp(*)"]}})
    _steps = ("user_input", "agent_response", "finish")
    _state_spec = (".gemini/antigravity-cli", ("ANTIGRAVITY_APP_DATA_DIR", "JETSKI_APP_DATA_DIR"), "antigravity-oauth-token")

    @staticmethod
    def _check(value: object, label: str) -> str:
        assert isinstance(value, str), f"{label} must be a non-empty string"
        text = value.strip()
        assert text and not text.startswith("-") and all("!" <= c <= "~" for c in text), f"{label} is invalid"
        return text

    @staticmethod
    def _resolve_model(model: object, reasoning_effort: object) -> tuple[str, str | None]:
        effort = None if reasoning_effort is None else Antigravity._check(reasoning_effort, "agy reasoning_effort")
        if model is None:
            resolved = Antigravity._default_effort if effort is None else effort
            return f"{Antigravity.default_model}-{resolved}", resolved
        selected = Antigravity._check(model, "agy model")
        suffix = next((level for level in Antigravity._efforts if selected.endswith(f"-{level}")), None)
        if suffix is not None:
            assert effort is None or effort == suffix, f"conflicting agy reasoning_effort {effort!r} for model {selected!r}"
            return selected, suffix
        return (f"{selected}-{effort}" if effort is not None else selected), effort

    @override
    def _state_env(self, home: Path) -> tuple[dict[str, str], list[tuple[str, tuple[str, ...], str, Path]]]:
        extra: dict[str, str] = {}
        links: list[tuple[str, tuple[str, ...], str, Path]] = []
        if any(os.environ.get(var, "").strip().lower() in ("1", "true", "on", "yes") for var in ("AGY_ADC_AUTH", "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE")):
            gcloud_default = str(Path(xdg, "gcloud")) if (xdg := os.environ.get("XDG_CONFIG_HOME", "").strip()) else "~/.config/gcloud"
            gcloud_dst = home / ".config" / "gcloud"
            links.append((gcloud_default, ("CLOUDSDK_CONFIG",), "application_default_credentials.json", gcloud_dst / "application_default_credentials.json"))
            extra["CLOUDSDK_CONFIG"] = str(gcloud_dst)
        if adc := os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip():
            extra["GOOGLE_APPLICATION_CREDENTIALS"] = str(Path(adc).expanduser().absolute())
        return extra, links

    @override
    def _command(self, tmp: str, instructions: str, schema: str | None) -> tuple[list[str], str | None]:
        command = [self.binary, "-p=", "--input-format", "stream-json", "--model", self.model, "--output-format", "stream-json", "--sandbox", "--disable-slash-commands", "--settings", self._deny]
        return [*command, *(["--json-schema", f"{tmp}/schema.json"] if schema is not None else [])], json.dumps({"event": "user", "message": {"content": instructions}}) + "\n"

    @override
    def _parse(self, events: list[dict[str, Any]], stdout: str, _structured: bool = False) -> tuple[Reply, dict[str, Any] | None]:
        results: list[dict[str, Any]] = []
        for event in events:
            match event:
                case {"event": "step_update", "step_update": {"step_type": str(step)}}:
                    assert step in self._steps, f"antigravity failed: it used its own tools: {[step]}"
                case {"event": "step_update"}:
                    assert False, "antigravity failed: invalid step_update"
                case {"event": "result", "result": dict(result)}:
                    results.append(result)
                case {"event": "result"}:
                    assert False, "antigravity failed: invalid result"
        assert len(results) == 1, f"antigravity failed: {stdout[-500:]}"
        out = results[0]
        assert out.get("status") == "SUCCESS", f"antigravity failed: {stdout[-500:]}"
        response = out.get("response")
        assert isinstance(response, str), "antigravity failed: invalid response"
        return Reply("", response, [], {}, out.get("model")), out

    @override
    def __init__(self, *, model: str | None = None, reasoning_effort: str | None = None, timeout: float | None = None, max_output: int | None = None) -> None:
        combined, effort = Antigravity._resolve_model(model, reasoning_effort)
        super().__init__(model=combined, reasoning_effort=effort, timeout=timeout, max_output=max_output)
