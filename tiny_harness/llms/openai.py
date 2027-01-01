import base64
import os
import re
from typing import Any, ClassVar, cast, get_args, override

from httpx2 import HTTPError, InvalidURL
from openai import APIStatusError, Omit, OpenAIError, omit
from openai import OpenAI as OpenAIClient
from openai.types.responses import Response, ResponseInputContentParam, ResponseInputParam, ResponseOutputMessage, ResponseOutputRefusal, ResponseOutputText, ResponseReasoningItem, ResponseTextConfigParam
from openai.types.shared import ReasoningEffort
from openai.types.shared_params import Reasoning

from tiny_harness.llms.model import Model, Reply


class Openai(Model):
    supports_images: ClassVar[bool] = True
    _image_tokens: ClassVar[int] = 2000
    _max_images: ClassVar[int] = 16
    _max_image_bytes: ClassVar[int] = 20 << 20
    _pinned = False
    default_model = "gpt-5.4"
    _context = 272000
    _reserve = 32768
    _reasoning: ClassVar[Reasoning] = {"effort": "xhigh"}
    _efforts: ClassVar[tuple[str, ...]] = tuple(value for option in get_args(ReasoningEffort) for value in ((option,) if isinstance(option, str) else get_args(option)) if isinstance(value, str))
    _strict_calls = True
    reasoning_effort: ReasoningEffort

    @staticmethod
    def _api_key() -> str:
        token = os.environ.get("OPENAI_API_KEY", "").strip()
        assert token, "OPENAI_API_KEY is not set"
        assert all("!" <= c <= "~" for c in token), "OPENAI_API_KEY is invalid"
        return token

    @staticmethod
    def _validate_model(model: object) -> str:
        assert isinstance(model, str), "OpenAI model must be a non-empty string"
        selected = model.strip()
        assert selected, "OpenAI model must be a non-empty string"
        return selected

    @staticmethod
    def _validate_effort(effort: object) -> ReasoningEffort:
        assert isinstance(effort, str) and effort in Openai._efforts, f"invalid OpenAI reasoning_effort {effort!r}; expected one of {', '.join(Openai._efforts)}"
        return cast(ReasoningEffort, effort)

    @staticmethod
    def _model_matches(expected: str, reported: str | None) -> bool:
        if reported == expected:
            return True
        if not reported or re.search(r"-\d{4}-\d{2}-\d{2}$", expected):
            return False
        return re.fullmatch(re.escape(expected) + r"-\d{4}-\d{2}-\d{2}", reported) is not None

    def _resolve_env_effort(self, reasoning_effort: ReasoningEffort, is_default: bool) -> ReasoningEffort:
        if reasoning_effort is not None:
            return Openai._validate_effort(reasoning_effort)
        env_effort = os.environ.get("OPENAI_REASONING_EFFORT", "").strip()
        if env_effort:
            return Openai._validate_effort(env_effort)
        return self._reasoning.get("effort") if is_default else None

    def _resolve_config(self, model: str | None, reasoning_effort: ReasoningEffort, max_output_tokens: int | None) -> tuple[str, ReasoningEffort, int | None, int, bool]:
        assert not self._pinned or (model is None and reasoning_effort is None), "pinned OpenAI preset does not accept model or reasoning_effort"
        reserve = self._reserve
        if max_output_tokens is not None:
            assert type(max_output_tokens) is int and 0 < max_output_tokens <= reserve, "invalid OpenAI max_output_tokens"
            reserve = max_output_tokens
        if self._pinned:
            return self.default_model, self._reasoning.get("effort"), reserve, reserve, True
        if model is not None:
            effort = None if reasoning_effort is None else Openai._validate_effort(reasoning_effort)
            return Openai._validate_model(model), effort, reserve, reserve, True
        override_model = os.environ.get("OPENAI_MODEL", "").strip()
        selected = override_model or self.default_model
        is_default = selected == self.default_model
        effort = self._resolve_env_effort(reasoning_effort, is_default)
        cap = reserve if max_output_tokens is not None or is_default else None
        return selected, effort, cap, reserve, False

    def _error(self, error: Exception) -> str:
        body = (str(error) or type(error).__name__).removeprefix("openai failed:").strip() or type(error).__name__
        return f"openai failed: {body.replace(self._token, '[redacted]')}"[:1000]

    @override
    def _complete(self, instructions: str, _tokens: int, /) -> Model.Sample:
        text, usage, cut_off, _, err = self._send(instructions, instructions, None)
        assert err is None, err
        out_tokens = None if usage is None else usage["completion_tokens"]
        return (None if cut_off else text, "length" if cut_off else "stop", out_tokens)

    @staticmethod
    def _parse_output(output: list[Any], status: str | None) -> tuple[list[str], bool]:
        texts: list[str] = []
        refusals: list[str] = []
        saw_final = False
        for item in output:
            if isinstance(item, ResponseReasoningItem):
                continue
            assert isinstance(item, ResponseOutputMessage), f"openai failed: unexpected output item {type(item).__name__}"
            assert item.role == "assistant" and item.phase in (None, "commentary", "final_answer"), "openai failed: invalid response"
            assert status != "completed" or item.status == "completed", "openai failed: incomplete message"
            blocks: object = item.content
            assert isinstance(blocks, list), "openai failed: invalid response"
            is_final = item.phase in (None, "final_answer")
            for block in blocks:
                match block:
                    case ResponseOutputText(text=str(part)):
                        if is_final:
                            texts.append(part)
                            saw_final = True
                    case ResponseOutputRefusal(refusal=str(refusal)):
                        refusals.append(refusal)
                    case _:
                        assert False, f"openai failed: unexpected output content {type(block).__name__}"
        assert not refusals, f"openai failed: refused: {' '.join(refusals)}"
        return texts, saw_final

    @staticmethod
    def _parse(response: object) -> tuple[str, dict[str, Any] | None, bool, str | None]:
        assert isinstance(response, Response), "openai failed: invalid response"
        assert response.error is None, f"openai failed: {response.error.message or response.error.code or 'unknown error'}"
        output: object = response.output
        assert isinstance(output, list), "openai failed: invalid response"
        texts, saw_final = Openai._parse_output(output, response.status)
        counts: dict[str, Any] | None = None
        if response.usage is not None:
            in_tokens: object = response.usage.input_tokens
            out_tokens: object = response.usage.output_tokens
            assert type(in_tokens) is int and in_tokens >= 0 and type(out_tokens) is int and out_tokens >= 0, "openai failed: invalid usage"
            counts = {"prompt_tokens": in_tokens, "completion_tokens": out_tokens}
        raw_model: object = getattr(response, "model", None)
        model = raw_model.strip() or None if isinstance(raw_model, str) else None
        if response.status == "incomplete":
            reason = response.incomplete_details.reason if response.incomplete_details is not None else None
            assert reason == "max_output_tokens", f"openai failed: incomplete ({reason or 'unknown'})"
            return "".join(texts), counts, True, model
        assert response.status == "completed", f"openai failed: {response.status or 'unknown status'}"
        assert saw_final, "openai failed: empty response"
        return "".join(texts), counts, False, model

    def _send(self, instructions: str, payload: str | ResponseInputParam, text_format: ResponseTextConfigParam | None) -> tuple[str, dict[str, Any] | None, bool, str | None, str | None]:
        assert not self.closed, "openai client is closed"
        try:
            max_tokens = self._max_output_tokens if self._max_output_tokens is not None else omit
            reasoning: Reasoning | Omit = {"effort": self.reasoning_effort} if self.reasoning_effort is not None else omit
            response = self._client.responses.create(model=self.model, input=payload, max_output_tokens=max_tokens, reasoning=reasoning, text=text_format if text_format is not None else omit, store=False)
            text, usage, cut_off, model = Openai._parse(response)
            if self._pinned:
                assert Openai._model_matches(self.model, model), "missing or unexpected OpenAI response model"
            if self.sample_log is not None:
                list.append(self.sample_log, {"input": instructions, "model": model, "usage": usage, "reasoning_effort": self.reasoning_effort})
            return text, usage, cut_off, model, None
        except APIStatusError as e:
            if text_format is not None and (e.code == "context_length_exceeded" or e.status_code == 413):
                return "", {"prompt_tokens": self.max_prompt_tokens + 1, "completion_tokens": 0}, False, None, self.context_full_error
            return "", None, False, None, self._error(e)
        except (AssertionError, OpenAIError, HTTPError, InvalidURL, OSError, ValueError, TypeError, AttributeError) as e:
            return "", None, False, None, self._error(e)

    @override
    def _request(self, instructions: str, tokens: int, metered: list[dict[str, Any]], response_grammar: dict[str, Any], /) -> tuple[Reply, str | None]:
        text_format: ResponseTextConfigParam = {"format": {"type": "json_schema", "name": "reply", "schema": response_grammar, "strict": True}}
        images = [(label, png) for message in metered for label, png in message.get("images", ())]
        tokens += self._image_tokens * len(images)
        if tokens > self.max_prompt_tokens or len(images) > self._max_images or sum(len(png) for _, png in images) > self._max_image_bytes:
            return Reply(usage={"prompt_tokens": max(tokens, self.max_prompt_tokens + 1), "completion_tokens": 0}), self.context_full_error
        payload: str | ResponseInputParam = instructions
        if images:
            parts: list[ResponseInputContentParam] = [{"type": "input_text", "text": instructions}]
            for label, png in images:
                parts.append({"type": "input_text", "text": f"Rendered image: {label}"})
                parts.append({"type": "input_image", "image_url": f"data:image/png;base64,{base64.b64encode(png).decode('ascii')}", "detail": "auto"})
            payload = [{"role": "user", "content": parts}]
        text, usage, cut_off, model, err = self._send(instructions, payload, text_format)
        usage = {"prompt_tokens": tokens, "completion_tokens": 0} if usage is None else usage
        if err is not None:
            return Reply(usage=usage), err if err.startswith("error: ") else f"error: {err}"
        if cut_off:
            return Reply("", text, [], usage, model, "length"), self.cut_off_error
        return Reply("", text, [], usage, model), None

    @override
    def __exit__(self, *_: object) -> None:
        if self.closed:
            return
        self.closed = True
        self._client.close()

    def __init__(self, *, model: str | None = None, reasoning_effort: ReasoningEffort = None, max_output_tokens: int | None = None, max_retries: int | None = None, sample_log: list[dict[str, Any]] | None = None) -> None:
        selected, effort, max_tokens, reserve, pinned = self._resolve_config(model, reasoning_effort, max_output_tokens)
        if max_retries is not None:
            assert type(max_retries) is int and max_retries >= 0, "invalid OpenAI max_retries"
        token = Openai._api_key()
        client = OpenAIClient(api_key=token, timeout=1800.0, base_url="https://api.openai.com/v1" if pinned else None)
        if max_retries is not None:
            client.max_retries = max_retries
        self.sample_log = sample_log
        self._max_output_tokens = max_tokens
        self._pinned = pinned
        self._token = token
        self.model = selected
        self.reasoning_effort = effort
        self.max_prompt_tokens = self._context - reserve
        self._client = client


class OpenaiAstraLow(Openai, abstract=True):
    _pinned = True
    default_model = "gpt-6.3-astra"
    _reasoning: ClassVar[Reasoning] = {"effort": "low"}
    reasoning_effort = _reasoning["effort"]
