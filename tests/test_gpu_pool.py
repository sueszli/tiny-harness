import asyncio
import importlib.util
import threading
import tomllib
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from anyio.from_thread import BlockingPortal, start_blocking_portal
from transformers import AutoTokenizer

from tiny_harness.llms import vllm
from tiny_harness.llms.model import Model
from tiny_harness.llms.vllm import Goedel8B, Qwen9B, Qwen27B
from tiny_harness.tools.tool import discover_tools


def _default_tokenize(messages: list[dict[str, Any]], **_: Any) -> list[int]:
    text = str(messages[-1]["content"])
    return [0] * 100000 if text == "too-long" else [len(text)]


async def _default_generate(_prompt: dict[str, list[int]], params: Any, _request_id: str) -> AsyncIterator[SimpleNamespace]:
    text = "t</think>ok" if params.seed is not None else "t</think>done"
    yield SimpleNamespace(outputs=[SimpleNamespace(text=text, token_ids=[1, 2], finish_reason="stop")])


def _run_shutdown(tag: str, on_event: Callable[[str], None], on_shutdown: Callable[[], None] | None) -> None:
    on_event(f"{tag}:shutdown:{asyncio.get_running_loop() is not None}")
    if on_shutdown is not None:
        on_shutdown()


def _make_stub_engine(args: SimpleNamespace, cfg: tuple[Any, Callable[..., AsyncIterator[SimpleNamespace]] | None, Callable[[], None] | None, tuple[Callable[[SimpleNamespace], None], Callable[[str], None]]]) -> SimpleNamespace:
    tokenizer, generate, on_shutdown, (on_arg, on_event) = cfg
    on_arg(args)
    tag = args.model.split("/")[0]
    tok = tokenizer if tokenizer is not None else SimpleNamespace(apply_chat_template=_default_tokenize)
    gen = generate if generate is not None else _default_generate
    return SimpleNamespace(generate=gen, get_tokenizer=lambda: tok, shutdown=lambda: _run_shutdown(tag, on_event, on_shutdown))


def _record_register(cb: Callable[[], None], on_atexit_event: Callable[[str], None], on_cb: Callable[[Callable[[], None]], None]) -> None:
    on_atexit_event("register")
    on_cb(cb)


def _stub_engine(monkeypatch: pytest.MonkeyPatch, *, generate: Callable[..., AsyncIterator[SimpleNamespace]] | None = None, tokenizer: Any = None, on_shutdown: Callable[[], None] | None = None) -> SimpleNamespace:
    seen_args: list[SimpleNamespace] = []
    atexit_events: list[str] = []
    events: list[str] = []
    atexit_callbacks: list[Callable[[], None]] = []
    monkeypatch.setattr(vllm, "AsyncEngineArgs", SimpleNamespace)
    monkeypatch.setattr(vllm.AsyncLLM, "from_engine_args", lambda args: _make_stub_engine(args, (tokenizer, generate, on_shutdown, (seen_args.append, events.append))))
    monkeypatch.setattr(vllm.atexit, "register", lambda cb: _record_register(cb, atexit_events.append, atexit_callbacks.append))
    monkeypatch.setattr(vllm.atexit, "unregister", lambda _cb: atexit_events.append("unregister"))
    return SimpleNamespace(args=seen_args, atexit_events=atexit_events, events=events, atexit_callbacks=atexit_callbacks)


def test_vllm_discovery_and_package_layout() -> None:
    assert importlib.util.find_spec("tiny_harness.llms.local") is None
    assert importlib.util.find_spec("tiny_harness.llms.pool") is None
    models = Model.discover_models()
    assert not hasattr(Model, "Choice")
    assert models["qwen9b"] is Qwen9B and models["qwen27b"] is Qwen27B and models["goedel8b"] is Goedel8B and "vllm" not in models
    assert "model-pool" not in models and "qwen-pool" not in models
    assert discover_tools()
    assert hasattr(Model, "__enter__") and hasattr(Model, "__exit__") and hasattr(Model, "__call__")
    assert Qwen9B.__enter__ is Model.__enter__ and Qwen9B.__exit__ is not Model.__exit__ and not hasattr(Qwen9B, "Backend")
    assert importlib.util.find_spec("tiny_harness.llms") is not None
    packages = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["tool"]["setuptools"]["packages"]
    if isinstance(packages, dict):
        find = packages["find"]
        assert find.get("namespaces") is True and {"tiny_harness", "tiny_harness.*"} <= set(find["include"]) and "tiny_harness.llms.local" not in find["include"]
    else:
        assert "tiny_harness.llms" in packages and "tiny_harness.llms.local" not in packages


@pytest.mark.parametrize(("model_cls", "env_pool", "kwargs", "expected_dp", "expected_seqs", "expected_prompt_tokens"), [(Qwen9B, None, {}, 1, 8, 24576), (Qwen27B, None, {}, 1, None, 229376), (Goedel8B, None, {}, 1, 1, 4096), (Qwen9B, None, {"max_tokens": 28672, "max_num_seqs": 4}, 1, 4, 4096), (Qwen9B, "1", {}, 1, 8, 24576), (Qwen27B, "1", {}, 1, None, 229376), (Goedel8B, "1", {}, 1, 1, 4096), (Qwen9B, "2", {}, 2, 2, 24576), (Qwen27B, "2", {}, 2, 2, 229376), (Goedel8B, "2", {}, 2, 1, 4096), (Qwen9B, "2", {"max_tokens": 28672}, 2, 2, 4096), (Qwen9B, "2", {"max_num_seqs": 1}, 2, 1, 24576), (Qwen9B, "2", {"max_num_seqs": 8}, 2, 2, 24576), (Qwen9B, "4", {}, 4, 2, 24576), (Qwen27B, "4", {"max_tokens": 65536}, 4, 2, 196608)])
def test_vllm_dp_size_and_max_num_seqs_cap_for_local_and_pooled(monkeypatch: pytest.MonkeyPatch, model_cls: type[Qwen9B | Qwen27B | Goedel8B], env_pool: str | None, kwargs: dict[str, int], expected_dp: int, expected_seqs: int | None, expected_prompt_tokens: int) -> None:
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(vllm.current_platform, "is_cpu", lambda: False)
    if env_pool is None:
        monkeypatch.delenv("TINY_HARNESS_GPU_POOL", raising=False)
    else:
        monkeypatch.setenv("TINY_HARNESS_GPU_POOL", env_pool)
    stub = _stub_engine(monkeypatch)
    with model_cls(**kwargs) as model:
        assert isinstance(model, model_cls) and model.max_prompt_tokens == expected_prompt_tokens
        [args] = stub.args
        assert (args.model, args.revision, args.data_parallel_size, args.max_num_seqs, args.seed, args.disable_log_stats) == (model_cls.repo, model_cls.revision, expected_dp, expected_seqs, 41, True)
        assert (args.gpu_memory_utilization, args.enforce_eager) == {Qwen9B: (0.85, True), Qwen27B: (0.92, False), Goedel8B: (0.88, True)}[model_cls]


@pytest.mark.parametrize(("model_cls", "repo", "revision"), [(Qwen9B, "RedHatAI/Qwen3.5-9B-quantized.w8a8", "4257ccf0e5c6f87246fd96ea2e4fb16817101558"), (Qwen27B, "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"), (Goedel8B, "Goedel-LM/Goedel-Code-Prover-8B", "858f3b5e04bf24aca3a1a113ea1889a4de9ed4ef")])
def test_cpu_models(monkeypatch: pytest.MonkeyPatch, model_cls: type[Qwen9B | Qwen27B | Goedel8B], repo: str, revision: str) -> None:
    stub = _stub_engine(monkeypatch)
    monkeypatch.setenv("TINY_HARNESS_GPU_POOL", "4")
    monkeypatch.setattr(vllm.current_platform, "is_cpu", lambda: True)
    bad_cls: Any = model_cls
    with pytest.raises(TypeError):
        bad_cls(backend="cpu")
    with model_cls() as model:
        [args] = stub.args
        assert (args.model, args.revision) == (repo, revision)
        assert (args.data_parallel_size, args.max_num_seqs, args.max_model_len, model.max_prompt_tokens) == (1, 1, 8192, 6144)
        assert args.language_model_only and args.enforce_eager and not vars(args).get("enable_sleep_mode")
        assert args.dtype == "bfloat16" and args.kv_cache_memory_bytes == 2 * 1024**3


def test_cpu_limits_and_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = _stub_engine(monkeypatch)
    monkeypatch.setattr(vllm.current_platform, "is_cpu", lambda: True)
    with Qwen9B(max_tokens=512, max_model_len=4096) as model:
        assert model.max_prompt_tokens == 3584
        assert stub.args[0].language_model_only and not stub.events
    assert model.closed and stub.events == ["RedHatAI:shutdown:True"]


@pytest.mark.parametrize("bad_pool", ["", "0", "01", "-1", "+2", " 2", "1.5", "abc", "²"])
def test_vllm_rejects_invalid_gpu_pool_env_and_bool_limits_before_engine_start(monkeypatch: pytest.MonkeyPatch, bad_pool: str) -> None:
    monkeypatch.setattr(vllm.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(vllm, "start_blocking_portal", lambda: pytest.fail("started portal"))
    monkeypatch.setattr(vllm.AsyncLLM, "from_engine_args", lambda _args: pytest.fail("started engine"))
    monkeypatch.setenv("TINY_HARNESS_GPU_POOL", bad_pool)
    with pytest.raises(AssertionError, match="invalid TINY_HARNESS_GPU_POOL"):
        Qwen9B()
    monkeypatch.setenv("TINY_HARNESS_GPU_POOL", "2")
    bad_cls: Any = Qwen9B
    for bad_override in ({"model": "qwen27b"}, {"repo": "Qwen/Qwen3.5-9B"}, {"revision": "main"}):
        with pytest.raises(TypeError):
            bad_cls(**bad_override)
    for bad_kwargs in ({"max_tokens": True}, {"max_model_len": True}, {"max_num_seqs": True}, {"max_num_seqs": 0}, {"reasoning_effort": "high"}, {"reasoning_effort": "medium"}, {"reasoning_effort": "low"}, {"reasoning_effort": "xhigh"}, {"reasoning_effort": "none"}, {"reasoning_effort": ""}, {"reasoning_effort": "on", "enable_thinking": False}, {"reasoning_effort": "off", "enable_thinking": True}):
        with pytest.raises(AssertionError):
            bad_cls(**bad_kwargs)


def test_vllm_native_on_off_reasoning_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TINY_HARNESS_GPU_POOL", raising=False)
    monkeypatch.setattr(vllm.current_platform, "is_cpu", lambda: False)
    stub = _stub_engine(monkeypatch)
    with Qwen9B() as default_model:
        assert default_model.model == default_model.repo == "RedHatAI/Qwen3.5-9B-quantized.w8a8" and default_model.revision == "4257ccf0e5c6f87246fd96ea2e4fb16817101558"
        assert default_model.supports_images is True and default_model.enable_thinking is True and default_model.reasoning_effort == "on"
    with Qwen9B(reasoning_effort=None, enable_thinking=None) as explicit_none:
        assert explicit_none.enable_thinking is True and explicit_none.reasoning_effort == "on"
    with Qwen9B(reasoning_effort="off", enable_thinking=None) as off_model:
        assert off_model.enable_thinking is False and off_model.reasoning_effort == "off"
    with Qwen27B(enable_thinking=False) as compat_model:
        assert compat_model.model == Qwen27B.repo and compat_model.supports_images is True and compat_model.enable_thinking is False and compat_model.reasoning_effort == "off"
    with Goedel8B(reasoning_effort="on", enable_thinking=True) as goedel_model:
        assert goedel_model.model == Goedel8B.repo and goedel_model.supports_images is False and goedel_model.max_prompt_tokens == 4096 and goedel_model.enable_thinking is True and goedel_model.reasoning_effort == "on"
    assert stub.args[0].reasoning_parser == "qwen3" and stub.args[1].reasoning_parser == "qwen3" and not hasattr(stub.args[2], "reasoning_parser") and not hasattr(stub.args[3], "reasoning_parser") and stub.args[4].reasoning_parser == "qwen3"


def _assert_shutdown_on_error_and_atexit(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = _stub_engine(monkeypatch)
    for exc in (RuntimeError("body boom"), KeyboardInterrupt()):
        stub.events.clear()
        with pytest.raises(type(exc)) as caught, Qwen9B() as failing_model:
            Mock(side_effect=exc)()
        assert caught.value is exc and stub.events == ["RedHatAI:shutdown:True"] and failing_model.loop.is_closed()
    stub.events.clear()
    stub.atexit_events.clear()
    stub.atexit_callbacks.clear()
    bare = Qwen9B()
    assert stub.atexit_events == ["register"] and len(stub.atexit_callbacks) == 1 and bare.thread.is_alive()
    stub.atexit_callbacks[0]()
    assert stub.events == ["RedHatAI:shutdown:True"] and stub.atexit_events == ["register", "unregister"]
    assert not bare.thread.is_alive() and bare.loop.is_closed()
    stub.atexit_callbacks[0]()
    assert stub.events == ["RedHatAI:shutdown:True"]


@pytest.mark.parametrize("env_pool", [None, "2"])
def test_vllm_context_manager_shutdown_idempotent_and_rejects_post_close(monkeypatch: pytest.MonkeyPatch, env_pool: str | None) -> None:
    if env_pool is None:
        monkeypatch.delenv("TINY_HARNESS_GPU_POOL", raising=False)
    else:
        monkeypatch.setenv("TINY_HARNESS_GPU_POOL", env_pool)
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B", revision="37561816e66b5b9153b1b64c10968c18c1e6f4a0")
    stub = _stub_engine(monkeypatch, tokenizer=tokenizer)
    with Qwen9B(max_tokens=4096) as model:
        assert stub.atexit_events == ["register"] and model.thread.is_alive()
        reply, err = model([{"role": "user", "content": "hi"}], [])
        assert err is None and reply.content == "done" and reply.reasoning == "t"
        assert model([{"role": "user", "content": "hi"}]) == "t</think>done"
        assert model(requests=[("hi", 41)]) == [("ok", "stop", 2)]
    assert stub.events == ["RedHatAI:shutdown:True"] and stub.atexit_events == ["register", "unregister"]
    assert not model.thread.is_alive() and model.loop.is_closed()
    model.__exit__()
    assert stub.events == ["RedHatAI:shutdown:True"]
    for call in (lambda: model([{"role": "user", "content": "hi"}], []), lambda: model([{"role": "user", "content": "hi"}]), lambda: model(requests=[("hi", 41)])):
        with pytest.raises(AssertionError, match="closed"):
            call()
    _assert_shutdown_on_error_and_atexit(monkeypatch)


@contextmanager
def _tracked_portal(on_loop: Callable[[asyncio.AbstractEventLoop], None], on_thread: Callable[[threading.Thread], None]) -> Iterator[BlockingPortal]:
    with start_blocking_portal() as portal:
        on_loop(portal.call(asyncio.get_running_loop))
        on_thread(portal.call(threading.current_thread))
        yield portal


@pytest.mark.parametrize("exc", [RuntimeError("init boom"), KeyboardInterrupt()])
def test_vllm_init_failure_cleans_up_loop_without_leaking_thread(monkeypatch: pytest.MonkeyPatch, exc: BaseException) -> None:
    monkeypatch.setenv("TINY_HARNESS_GPU_POOL", "2")
    registered: list[object] = []
    monkeypatch.setattr(vllm, "AsyncEngineArgs", SimpleNamespace)
    monkeypatch.setattr(vllm.AsyncLLM, "from_engine_args", lambda _args: pytest.fail("started engine"))
    monkeypatch.setattr(vllm.atexit, "register", registered.append)
    with monkeypatch.context() as m, pytest.raises(type(exc)) as caught:
        m.setattr(vllm, "start_blocking_portal", Mock(side_effect=exc))
        Qwen9B()
    assert caught.value is exc and not registered
    created_loops: list[asyncio.AbstractEventLoop] = []
    created_threads: list[threading.Thread] = []
    monkeypatch.setattr(vllm, "start_blocking_portal", lambda: _tracked_portal(created_loops.append, created_threads.append))
    monkeypatch.setattr(vllm.AsyncLLM, "from_engine_args", Mock(side_effect=exc))
    with pytest.raises(type(exc)) as caught:
        Qwen9B()
    assert caught.value is exc and not registered and len(created_loops) == 1 and created_loops[0].is_closed() and len(created_threads) == 1 and not created_threads[0].is_alive()
    stub = _stub_engine(monkeypatch)
    monkeypatch.setattr(vllm.atexit, "register", Mock(side_effect=exc))
    with pytest.raises(type(exc)) as caught:
        Qwen9B()
    assert caught.value is exc and stub.events == ["RedHatAI:shutdown:True"] and len(created_loops) == 2 and created_loops[1].is_closed() and len(created_threads) == 2 and not created_threads[1].is_alive()


async def _concurrent_generate(prompt: dict[str, list[int]], params: Any, request_id: str, hooks: tuple[Callable[[str], None], Callable[[str], None], Callable[[], int], Callable[[], bool]]) -> AsyncIterator[SimpleNamespace]:
    on_seen, on_flight, flight_count, is_blocked = hooks
    on_seen(request_id)
    if is_blocked():
        await asyncio.Future()
    if params.seed is not None:
        text = f"think</think>s{params.seed}"
    else:
        on_flight(request_id)
        for _ in range(200):
            if flight_count() >= 2:
                break
            await asyncio.sleep(0.01)
        assert flight_count() >= 2, "concurrent calls serialized"
        text = f"think</think>r{len(prompt['prompt_token_ids'])}"
    yield SimpleNamespace(outputs=[SimpleNamespace(text=text, token_ids=[0], finish_reason="stop")])


def _wait_seen(seen_ids: list[str], target: int) -> None:
    for _ in range(200):
        if len(seen_ids) >= target:
            return
        asyncio.run(asyncio.sleep(0.01))


def test_vllm_pooled_concurrent_chat_complete_and_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TINY_HARNESS_GPU_POOL", "2")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B", revision="37561816e66b5b9153b1b64c10968c18c1e6f4a0")
    seen_ids: list[str] = []
    in_flight: list[str] = []
    blocked = [False]
    _stub_engine(monkeypatch, generate=lambda prompt, params, request_id: _concurrent_generate(prompt, params, request_id, (seen_ids.append, in_flight.append, lambda: len(in_flight), lambda: blocked[0])), tokenizer=tokenizer)
    with Qwen9B() as model:
        samples = model(requests=[("a", 41), ("b", 42), ("c", 43), ("d", 44)])
        assert [text for text, _, _ in samples] == ["s41", "s42", "s43", "s44"] and len(set(seen_ids)) == 4
        with ThreadPoolExecutor(max_workers=2) as pool:
            chat_fut = pool.submit(model, [{"role": "user", "content": "hi"}], [])
            comp_fut = pool.submit(model, [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello world"}])
            (reply, err), comp = chat_fut.result(), comp_fut.result()
        assert err is None and reply.content.startswith("r") and comp.startswith("think</think>r")
        with pytest.raises(AssertionError, match="prompt too long"):
            model(requests=[("x " * 30000, 41)])
        assert model(requests=[("ok", 45)])[0][0] == "s45"
        blocked[0] = True
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(model, requests=[("wait", 46)])
            _wait_seen(seen_ids, 8)
            model.__exit__()
            with pytest.raises(Exception):
                pending.result(timeout=4.0)


async def _close_on_loop(model: Qwen9B) -> None:
    model.__exit__()


def _assert_engine_error_close(monkeypatch: pytest.MonkeyPatch, on_loop: bool) -> None:
    stub = _stub_engine(monkeypatch, on_shutdown=Mock(side_effect=RuntimeError("engine fail")))
    failing = Qwen9B()
    with pytest.raises(RuntimeError, match="engine fail"):
        if on_loop:
            failing.portal.call(failing.__exit__)
        else:
            failing.__exit__()
    assert stub.events == ["RedHatAI:shutdown:True"] and stub.atexit_events == ["register", "unregister"]
    if on_loop:
        failing.thread.join(timeout=4)
    assert not failing.thread.is_alive() and failing.loop.is_closed()


def test_vllm_close_from_loop_thread_reentrant_and_engine_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TINY_HARNESS_GPU_POOL", raising=False)
    stub = _stub_engine(monkeypatch)
    model = Qwen9B()
    model.portal.start_task_soon(_close_on_loop, model).result(timeout=4)
    model.thread.join(timeout=4.0)
    assert stub.events == ["RedHatAI:shutdown:True"] and stub.atexit_events == ["register", "unregister"]
    assert not model.thread.is_alive() and model.loop.is_closed()
    holder: list[Qwen9B] = []
    re_stub = _stub_engine(monkeypatch, on_shutdown=lambda: holder[0].__exit__())
    reentrant = Qwen9B()
    holder.append(reentrant)
    reentrant.__exit__()
    assert re_stub.events == ["RedHatAI:shutdown:True"] and not reentrant.thread.is_alive() and reentrant.loop.is_closed()
    _assert_engine_error_close(monkeypatch, False)
    _assert_engine_error_close(monkeypatch, True)
