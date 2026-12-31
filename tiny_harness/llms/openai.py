import base64
import os
import re
from typing import Any, ClassVar, override

from httpx2 import HTTPError, InvalidURL
from openai import APIStatusError, OpenAIError, omit
from openai import OpenAI as OpenAIClient
from openai.types.responses import Response, ResponseInputContentParam, ResponseInputParam, ResponseOutputMessage, ResponseOutputRefusal, ResponseOutputText, ResponseReasoningItem, ResponseTextConfigParam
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
    _strict_calls = True

    @staticmethod
    def _api_key() -> str:
        token = os.environ.get("OPENAI_API_KEY", "").strip()
        assert token, "OPENAI_API_KEY is not set"
        assert all("!" <= c <= "~" for c in token), "OPENAI_API_KEY is invalid"
        return token

    @staticmethod
    def _model_matches(expected: str, reported: str | None) -> bool:
        if reported == expected:
            return True
        if not reported or not expected.startswith("gpt-"):
            return False
        return re.fullmatch(re.escape(expected) + r"-\d{4}-\d{2}-\d{2}", reported) is not None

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
            default = self.model == self.default_model
            response = self._client.responses.create(model=self.model, input=payload, max_output_tokens=self._reserve if default else omit, reasoning=self._reasoning if default else omit, text=text_format if text_format is not None else omit, store=False)
            text, usage, cut_off, model = Openai._parse(response)
            if self._pinned:
                assert Openai._model_matches(self.model, model), "missing or unexpected OpenAI response model"
            if self.sample_log is not None:
                list.append(self.sample_log, {"input": instructions, "model": model, "usage": usage, "reasoning_effort": self._reasoning.get("effort")})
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

    def __init__(self, *, max_output_tokens: int | None = None, max_retries: int | None = None, sample_log: list[dict[str, Any]] | None = None) -> None:
        reserve = self._reserve
        if max_output_tokens is not None:
            assert 0 < max_output_tokens <= reserve
            reserve = max_output_tokens
        token = Openai._api_key()
        override_model = "" if self._pinned else os.environ.get("OPENAI_MODEL", "").strip()
        client = OpenAIClient(api_key=token, timeout=1800.0, base_url="https://api.openai.com/v1" if self._pinned else None)
        if max_retries is not None:
            assert max_retries >= 0
            client.max_retries = max_retries
        self.sample_log = sample_log
        self._reserve = reserve
        self._token = token
        self.model = override_model or self.default_model
        self.max_prompt_tokens = self._context - reserve
        self._client = client


class OpenaiAstraLow(Openai, abstract=True):
    _pinned = True
    default_model = "gpt-6.3-astra"
    _reasoning: ClassVar[Reasoning] = {"effort": "low"}
    reasoning_effort = _reasoning["effort"]
