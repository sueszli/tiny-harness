import asyncio
import atexit
import io
import json
import math
import os
import threading
from contextlib import ExitStack
from typing import Any, ClassVar, Literal, cast, override
from uuid import uuid4

from anyio.from_thread import start_blocking_portal
from PIL import Image
from vllm import AsyncEngineArgs, SamplingParams
from vllm.entrypoints.chat_utils import ChatCompletionMessageParam
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.inputs import TokensPrompt
from vllm.outputs import RequestOutput
from vllm.platforms import current_platform
from vllm.reasoning import ReasoningParserManager
from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams
from vllm.tool_parsers import ToolParserManager
from vllm.tool_parsers.utils import Tool as VllmTool
from vllm.v1.engine.async_llm import AsyncLLM

from tiny_harness.llms.model import Model, Reply


class _Checkpoint:
    alias: ClassVar[str]
    repo: ClassVar[str]
    revision: ClassVar[str]
    max_model_len: ClassVar[int]
    max_tokens: ClassVar[int]
    max_num_seqs: ClassVar[int | None] = None
    max_images: ClassVar[int] = 0
    gpu_memory_utilization: ClassVar[float] = 0.92
    enforce_eager: ClassVar[bool] = False
    strip_think: ClassVar[bool] = True


class _Qwen9B(_Checkpoint):
    alias = "qwen9b"
    repo = "RedHatAI/Qwen3.5-9B-quantized.w8a8"
    revision = "4257ccf0e5c6f87246fd96ea2e4fb16817101558"
    max_model_len = 32768
    max_tokens = 8192
    max_num_seqs = 8
    max_images = 4
    gpu_memory_utilization = 0.85
    enforce_eager = True


class _Qwen27B(_Checkpoint):
    alias = "qwen27b"
    repo = "Qwen/Qwen3.8-27B"
    revision = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
    max_model_len = 262144
    max_tokens = 32768
    max_images = 8


class _Goedel8B(_Checkpoint):
    alias = "goedel8b"
    repo = "Goedel-LM/Goedel-Code-Prover-8B"
    revision = "858f3b5e04bf24aca3a1a113ea1889a4de9ed4ef"
    max_model_len = 8192
    max_tokens = 4096
    max_num_seqs = 1
    gpu_memory_utilization = 0.88
    enforce_eager = True
    strip_think = False


class VLLM(Model):
    default_model: ClassVar[str] = _Qwen9B.alias
    repo: str
    revision: str
    model: str
    reasoning_effort: Literal["on", "off"] = "on"
    enable_thinking: bool = True
    supports_images: bool = False
    _max_images: int = 0
    _strip_think: bool | None = None

    @staticmethod
    def _checkpoint(model: object) -> type[_Checkpoint]:
        checkpoints: tuple[type[_Checkpoint], ...] = (_Qwen9B, _Qwen27B, _Goedel8B)
        name = VLLM.default_model if model is None else model
        assert isinstance(name, str), "vLLM model must be a non-empty string"
        selected = name.strip()
        assert selected, "vLLM model must be a non-empty string"
        for checkpoint in checkpoints:
            if selected in (checkpoint.alias, checkpoint.repo):
                return checkpoint
        assert False, f"unknown vLLM model {model!r}; expected one of {', '.join(c.alias for c in checkpoints)} or canonical repo ID"

    @staticmethod
    def _resolve_thinking(reasoning_effort: object, enable_thinking: object) -> tuple[bool, Literal["on", "off"]]:
        assert reasoning_effort is None or (isinstance(reasoning_effort, str) and reasoning_effort in ("on", "off")), f"invalid vLLM reasoning_effort {reasoning_effort!r}; expected 'on' or 'off'"
        assert enable_thinking is None or type(enable_thinking) is bool, "invalid vLLM enable_thinking"
        if reasoning_effort is not None:
            thinking = reasoning_effort == "on"
            assert enable_thinking is None or enable_thinking is thinking, "conflicting vLLM reasoning_effort and enable_thinking"
        else:
            thinking = True if enable_thinking is None else enable_thinking
        return thinking, "on" if thinking else "off"

    def _loaded_model(self) -> str | None:
        config = getattr(self.engine, "model_config", None) or getattr(getattr(self.engine, "vllm_config", None), "model_config", None)
        model, revision = (raw.strip() or None if isinstance(raw, str) else None for raw in (getattr(config, "model", None), getattr(config, "revision", None)))
        return f"{model}@{revision}" if model and revision else model

    async def _sample_batch(self, requests: list[tuple[str, int]], prompts: dict[str, list[int]]) -> list[Model.Sample]:
        tasks: list[asyncio.Task[Model.Sample]] = []
        try:
            for text, seed in requests:
                tasks.append(asyncio.create_task(self._sample_tokens(prompts[text], seed)))
            return await asyncio.gather(*tasks)
        finally:
            pending = [task for task in tasks if not task.done()]
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

    def _stop_engine(self) -> None:
        if threading.current_thread() is self.thread:
            self.engine.shutdown()
        else:
            self.portal.call(self.engine.shutdown)

    def _close_portal(self, cleanup: ExitStack) -> None:
        if threading.current_thread() is self.thread:
            threading.Thread(target=cleanup.close).start()
        else:
            cleanup.close()

    @staticmethod
    def _vision_tokens(width: int, height: int) -> int:
        factor, min_px, max_px = 32, 65536, 16777216
        h, w = round(height / factor) * factor, round(width / factor) * factor
        if h * w > max_px:
            beta = math.sqrt((height * width) / max_px)
            h, w = max(factor, math.floor(height / beta / factor) * factor), max(factor, math.floor(width / beta / factor) * factor)
        elif h * w < min_px:
            beta = math.sqrt(min_px / (height * width))
            h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
        return (h // factor) * (w // factor)

    async def _generate(self, prompt: list[int], params: SamplingParams, images: list[Image.Image] | None = None) -> RequestOutput:
        request = TokensPrompt(prompt_token_ids=prompt, multi_modal_data={"image": images}) if images else TokensPrompt(prompt_token_ids=prompt)
        return [out async for out in self.engine.generate(request, params, uuid4().hex)][-1]

    @staticmethod
    def _scrub(text: str, image_count: int) -> str:
        return text.replace("<|image_pad|>", "<|image_pad |>").replace("<|video_pad|>", "<|video_pad |>") if image_count else text

    @staticmethod
    def _render_message(message: dict[str, Any], supports_images: bool, image_count: int) -> dict[str, Any]:
        item = {key: value for key, value in message.items() if key != "images"}
        if "reasoning" in item:
            item["reasoning_content"] = VLLM._scrub(item["reasoning"], image_count)
        if supports_images and (images := message.get("images")):
            parts: list[dict[str, str]] = [{"type": "text", "text": VLLM._scrub(item["content"], image_count)}]
            for label, _ in images:
                parts.append({"type": "text", "text": f"\nRendered image: {VLLM._scrub(label, image_count)}\n"})
                parts.append({"type": "image"})
            item["content"] = parts
        elif image_count and isinstance(item.get("content"), str):
            item["content"] = VLLM._scrub(item["content"], image_count)
        return item

    def _tokenize(self, messages: list[dict[str, Any]], tools: list[dict[str, object]]) -> list[int]:
        self._ready()
        image_count = sum(len(message.get("images", ())) for message in messages) if self.supports_images else 0
        rendered = [VLLM._render_message(message, self.supports_images, image_count) for message in messages]
        tokenizer = self.engine.get_tokenizer()
        template = cast(list[ChatCompletionMessageParam], rendered)
        if self.enable_thinking:
            tokens = tokenizer.apply_chat_template(template, tools=tools, add_generation_prompt=True, tokenize=True, return_dict=False, enable_thinking=True, reasoning_effort="xhigh")
        else:
            tokens = tokenizer.apply_chat_template(template, tools=tools, add_generation_prompt=True, tokenize=True, return_dict=False, enable_thinking=False)
        assert isinstance(tokens, list)
        if image_count:
            assert tokens.count(tokenizer.convert_tokens_to_ids("<|image_pad|>")) == image_count, "multimodal image placeholder count mismatch"
        return tokens

    async def _sample_tokens(self, prompt: list[int], seed: int) -> Model.Sample:
        params = SamplingParams(temperature=1.0, top_p=0.95, top_k=20, seed=seed, max_tokens=self.token_budget, output_kind=RequestOutputKind.FINAL_ONLY)
        result = (await self._generate(prompt, params)).outputs[0]
        finish = result.finish_reason
        assert finish in ("stop", "length"), finish
        tokens = len(result.token_ids)
        if finish != "stop":
            return (None, finish, tokens)
        assert self._strip_think is not None, f"sample does not support {type(self).__name__}"
        if not self._strip_think or not self.enable_thinking:
            return (result.text, finish, tokens)
        *reasoning, answer = result.text.split("</think>")
        malformed = not reasoning or "<think>" in answer
        if malformed or any("<think>" in part.lstrip().removeprefix("<think>") for part in reasoning):
            return (None, finish, tokens)
        return (answer, finish, tokens)

    def _ready(self) -> None:
        assert not self.closed, "vllm engine is closed"

    @override
    def _sample(self, requests: list[tuple[str, int]]) -> list[Model.Sample]:
        self._ready()
        assert self._strip_think is not None, f"sample does not support {type(self).__name__}"
        prompts: dict[str, list[int]] = {}
        for text in dict.fromkeys(text for text, _ in requests):
            prompt = self._tokenize([{"role": "user", "content": text}], [])
            assert len(prompt) <= self.max_prompt_tokens, f"prompt too long: {len(prompt)} > {self.max_prompt_tokens}"
            prompts[text] = prompt
        return self.portal.call(self._sample_batch, requests, prompts)

    @override
    def _complete_text(self, messages: list[dict[str, Any]]) -> str:
        prompt = self._tokenize(messages, [])
        assert len(prompt) <= self.max_prompt_tokens, f"prompt too long: {len(prompt)} > {self.max_prompt_tokens}"
        params = SamplingParams(output_kind=RequestOutputKind.FINAL_ONLY, max_tokens=self.token_budget, temperature=0.6, top_p=0.95)
        return self.portal.call(self._generate, prompt, params).outputs[0].text

    @staticmethod
    def _decode_images(raw_images: list[bytes]) -> tuple[list[Image.Image], int]:
        images: list[Image.Image] = []
        for png in raw_images:
            with Image.open(io.BytesIO(png)) as img:
                images.append(img.convert("RGB"))
        return images, sum(VLLM._vision_tokens(img.width, img.height) - 1 for img in images)

    def _parse_tool_reply(self, tokenizer: Any, request: ChatCompletionRequest, parts: tuple[str, str, str, dict[str, Any], str]) -> tuple[Reply, str | None]:
        text, reasoning, content, usage, finish_reason = parts
        extracted = ToolParserManager.get_tool_parser("qwen3_coder")(tokenizer, cast(list[VllmTool], request.tools)).extract_tool_calls(content, request)
        calls = [(call.function.name, json.loads(call.function.arguments)) for call in extracted.tool_calls]
        leftover = extracted.content if extracted.tool_calls else content
        dangling = bool(calls) and "<tool_call>" in content.rpartition("</tool_call>")[2]
        n_args = sum(len(arguments) for _, arguments in calls)
        mismatch = content.count("<function=") != len(calls) or content.count("</tool_call>") != len(calls) or content.count("<parameter=") != n_args or content.count("</parameter>") != n_args
        unclosed = self.enable_thinking and "</think>" not in text and "<tool_call>" not in text
        cut = finish_reason == "length" or unclosed
        reply = Reply(reasoning.strip(), content.strip(), calls, usage, self._loaded_model(), "length" if cut else None)
        if cut:
            return reply, self.cut_off_error
        if "<tool_call>" in (leftover or "") or dangling or mismatch:
            return reply, self.bad_calls_error
        return reply, None

    def _parse_reply(self, out: RequestOutput, prompt_len: int, meta: tuple[list[dict[str, object]], dict[str, Any] | None, bool]) -> tuple[Reply, str | None]:
        tools, response_grammar, has_images = meta
        completion = out.outputs[0]
        assert completion.finish_reason in ("stop", "length")
        text = completion.text
        tokenizer = self.engine.get_tokenizer()
        request = ChatCompletionRequest.model_validate({"messages": [], "tools": tools or None})
        reasoning, content = ReasoningParserManager.get_reasoning_parser("qwen3")(tokenizer).extract_reasoning(text, request) if self.enable_thinking else ("", text)
        content = content or ""
        prompt_tokens = len(out.prompt_token_ids) if has_images and out.prompt_token_ids is not None else prompt_len
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": len(completion.token_ids)}
        if response_grammar is not None:
            cut = completion.finish_reason == "length" or (self.enable_thinking and "</think>" not in text)
            return Reply((reasoning or "").strip(), content.strip(), [], usage, self._loaded_model(), "length" if cut else None), self.cut_off_error if cut else None
        return self._parse_tool_reply(tokenizer, request, (text, reasoning or "", content, usage, completion.finish_reason))

    @override
    def _respond(self, messages: list[dict[str, Any]], tools: list[dict[str, object]], *, response_grammar: dict[str, Any] | None = None) -> tuple[Reply, str | None]:
        self._ready()
        raw_images = [png for message in messages for _, png in message.get("images", ())] if self.supports_images else []
        if len(raw_images) > self._max_images:
            return Reply(usage={"prompt_tokens": self.max_prompt_tokens + 1, "completion_tokens": 0}), self.context_full_error
        prompt = self._tokenize(messages, tools)
        images, added_image_tokens = VLLM._decode_images(raw_images)
        if len(prompt) + added_image_tokens > self.max_prompt_tokens:
            return Reply(usage={"prompt_tokens": len(prompt) + added_image_tokens, "completion_tokens": 0}), self.context_full_error
        structured = StructuredOutputsParams(json=response_grammar) if response_grammar is not None else None
        params = SamplingParams(output_kind=RequestOutputKind.FINAL_ONLY, max_tokens=self.token_budget, temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, structured_outputs=structured)
        try:
            out = self.portal.call(self._generate, prompt, params, images or None)
        except ValueError as e:
            assert images and any(phrase in str(e).lower() for phrase in ("at most", "limit", "maximum model length", "max_model_len", "prompt length", "context length", "too long")), str(e)
            return Reply(usage={"prompt_tokens": max(len(prompt) + added_image_tokens, self.max_prompt_tokens + 1), "completion_tokens": 0}), self.context_full_error
        return self._parse_reply(out, len(prompt), (tools, response_grammar, bool(images)))

    @staticmethod
    def _resolve_config(cfg: type[_Checkpoint], limits: tuple[int | None, int | None, int | None]) -> tuple[bool, int, int, int | None, int]:
        cpu = current_platform.is_cpu()
        tokens, context, sequences = (2048, 8192, 1) if cpu else (cfg.max_tokens, cfg.max_model_len, cfg.max_num_seqs)
        raw = "1" if cpu else os.environ.get("TINY_HARNESS_GPU_POOL", "1")
        assert raw.isascii() and raw.isdigit() and raw[0] != "0", f"invalid TINY_HARNESS_GPU_POOL: {raw!r}"
        dp_size = int(raw)
        max_tokens, max_model_len, max_num_seqs = limits
        token_budget = tokens if max_tokens is None else max_tokens
        resolved_len = context if max_model_len is None else max_model_len
        resolved_seqs = sequences if max_num_seqs is None else max_num_seqs
        assert type(token_budget) is int and type(resolved_len) is int and 0 < token_budget < resolved_len
        assert resolved_seqs is None or (type(resolved_seqs) is int and resolved_seqs > 0)
        if dp_size > 1:
            resolved_seqs = min(2, resolved_seqs or 2)
        return cpu, token_budget, resolved_len, resolved_seqs, dp_size

    @staticmethod
    def _engine_options(cpu: bool, thinking: bool, cfg: type[_Checkpoint]) -> dict[str, Any]:
        mm_opts: dict[str, Any] = {"limit_mm_per_prompt": {"image": cfg.max_images, "video": 0}} if cfg.max_images > 0 and not cpu else {}
        return ({"dtype": "bfloat16", "language_model_only": True, "kv_cache_memory_bytes": 2 * 1024**3} if cpu else {"gpu_memory_utilization": cfg.gpu_memory_utilization, **mm_opts}) | ({"reasoning_parser": "qwen3"} if thinking else {})

    @override
    def __exit__(self, *_: object) -> None:
        with self._close_lock:
            if self.closed:
                return
            self.closed = True
        self._stack.close()

    def __init__(self, *, model: str | None = None, reasoning_effort: Literal["on", "off"] | None = None, max_tokens: int | None = None, max_model_len: int | None = None, max_num_seqs: int | None = None, enable_thinking: bool | None = None) -> None:
        cfg = VLLM._checkpoint(model)
        thinking, effort = VLLM._resolve_thinking(reasoning_effort, enable_thinking)
        cpu, token_budget, resolved_len, resolved_seqs, dp_size = VLLM._resolve_config(cfg, (max_tokens, max_model_len, max_num_seqs))
        os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        self.repo, self.revision, self.model = cfg.repo, cfg.revision, cfg.repo
        self.reasoning_effort, self.enable_thinking = effort, thinking
        self.supports_images, self._max_images, self._strip_think = cfg.max_images > 0 and not cpu, cfg.max_images, cfg.strip_think
        self.token_budget, self.max_prompt_tokens = token_budget, resolved_len - token_budget
        self._close_lock = threading.Lock()
        with ExitStack() as stack:
            portal = stack.enter_context(start_blocking_portal())
            stack.callback(portal.call, portal.stop, True)
            self.portal, self.thread, self.loop = portal, portal.call(threading.current_thread), portal.call(asyncio.get_running_loop)
            stack.callback(self._close_portal, stack.pop_all())
            self.engine = AsyncLLM.from_engine_args(AsyncEngineArgs(model=self.repo, revision=self.revision, max_model_len=resolved_len, seed=41, max_num_seqs=resolved_seqs, data_parallel_size=dp_size, enforce_eager=cpu or cfg.enforce_eager, disable_log_stats=True, **VLLM._engine_options(cpu, thinking, cfg)))
            stack.callback(self._stop_engine)
            atexit.register(self.__exit__)
            stack.callback(atexit.unregister, self.__exit__)
            self._stack = stack.pop_all()
