import asyncio
import importlib.resources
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
from tiny_harness.llms.vllm import VLLM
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
    assert models["vllm"] is VLLM and not ({"qwen9b", "qwen27b", "goedel8b"} & set(models))
    assert "model-pool" not in models and "qwen-pool" not in models
    assert discover_tools()
    assert hasattr(Model, "__enter__") and hasattr(Model, "__exit__") and hasattr(Model, "__call__")
    assert VLLM.__enter__ is Model.__enter__ and VLLM.__exit__ is not Model.__exit__ and not hasattr(VLLM, "Backend")
    assert importlib.util.find_spec("tiny_harness.llms") is not None and importlib.resources.files("tiny_harness.llms").joinpath("vllm.toml").is_file()
    setuptools_cfg = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["tool"]["setuptools"]
    assert "vllm.toml" in setuptools_cfg["package-data"]["tiny_harness.llms"]
    packages = setuptools_cfg["packages"]
    if isinstance(packages, dict):
        find = packages["find"]
        assert find.get("namespaces") is True and {"tiny_harness", "tiny_harness.*"} <= set(find["include"]) and "tiny_harness.llms.local" not in find["include"]
    else:
        assert "tiny_harness.llms" in packages and "tiny_harness.llms.local" not in packages


def test_vllm_toml_checkpoint_schema() -> None:
    checkpoints = tomllib.loads(importlib.resources.files("tiny_harness.llms").joinpath("vllm.toml").read_text(encoding="utf-8"))
    required = {"repo", "revision", "max_model_len", "max_tokens", "max_images", "gpu_memory_utilization", "enforce_eager", "strip_think"}
    assert set(checkpoints) == {"qwen9b", "qwen27b", "goedel8b"}
    assert VLLM.default_model in checkpoints
    repos: list[str] = []
    for alias, cfg in checkpoints.items():
        assert isinstance(cfg, dict), alias
        assert required <= set(cfg) <= (required | {"max_num_seqs"}), alias
        assert isinstance(cfg["repo"], str) and cfg["repo"].strip(), alias
        assert isinstance(cfg["revision"], str) and cfg["revision"].strip(), alias
        assert type(cfg["max_model_len"]) is int and cfg["max_model_len"] > 0, alias
        assert type(cfg["max_tokens"]) is int and 0 < cfg["max_tokens"] < cfg["max_model_len"], alias
        assert cfg.get("max_num_seqs") is None or (type(cfg["max_num_seqs"]) is int and cfg["max_num_seqs"] > 0), alias
        assert type(cfg["max_images"]) is int and cfg["max_images"] >= 0, alias
        assert type(cfg["gpu_memory_utilization"]) in (int, float) and 0 < cfg["gpu_memory_utilization"] <= 1, alias
        assert type(cfg["enforce_eager"]) is bool and type(cfg["strip_think"]) is bool, alias
        repos.append(cfg["repo"])
    assert len(repos) == len(set(repos))


def _expected_pin(model_id: str) -> tuple[str, str, float, bool]:
    pins = {"qwen9b": ("RedHatAI/Qwen3.5-9B-quantized.w8a8", "4257ccf0e5c6f87246fd96ea2e4fb16817101558", 0.85, True), "qwen27b": ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0", 0.92, False), "goedel8b": ("Goedel-LM/Goedel-Code-Prover-8B", "858f3b5e04bf24aca3a1a113ea1889a4de9ed4ef", 0.88, True)}
    return pins[model_id] if model_id in pins else next(pin for pin in pins.values() if pin[0] == model_id)


@pytest.mark.parametrize(("model_id", "env_pool", "kwargs", "expected_dp", "expected_seqs", "expected_prompt_tokens"), [("qwen9b", None, {}, 1, 8, 24576), ("RedHatAI/Qwen3.5-9B-quantized.w8a8", None, {}, 1, 8, 24576), ("qwen27b", None, {}, 1, None, 229376), ("Qwen/Qwen3.8-27B", None, {}, 1, None, 229376), ("goedel8b", None, {}, 1, 1, 4096), ("Goedel-LM/Goedel-Code-Prover-8B", None, {}, 1, 1, 4096), ("qwen9b", None, {"max_tokens": 28672, "max_num_seqs": 4}, 1, 4, 4096), ("qwen9b", "1", {}, 1, 8, 24576), ("qwen27b", "1", {}, 1, None, 229376), ("goedel8b", "1", {}, 1, 1, 4096), ("qwen9b", "2", {}, 2, 2, 24576), ("qwen27b", "2", {}, 2, 2, 229376), ("goedel8b", "2", {}, 2, 1, 4096), ("qwen9b", "2", {"max_tokens": 28672}, 2, 2, 4096), ("qwen9b", "2", {"max_num_seqs": 1}, 2, 1, 24576), ("qwen9b", "2", {"max_num_seqs": 8}, 2, 2, 24576), ("qwen9b", "4", {}, 4, 2, 24576), ("qwen27b", "4", {"max_tokens": 65536}, 4, 2, 196608)])
def test_vllm_dp_size_and_max_num_seqs_cap_for_local_and_pooled(monkeypatch: pytest.MonkeyPatch, model_id: str, env_pool: str | None, kwargs: dict[str, int], expected_dp: int, expected_seqs: int | None, expected_prompt_tokens: int) -> None:
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(vllm.current_platform, "is_cpu", lambda: False)
    if env_pool is None:
        monkeypatch.delenv("TINY_HARNESS_GPU_POOL", raising=False)
    else:
        monkeypatch.setenv("TINY_HARNESS_GPU_POOL", env_pool)
    stub = _stub_engine(monkeypatch)
    repo, revision, gpu_mem, eager = _expected_pin(model_id)
    with VLLM(model=model_id, **kwargs) as model:
        assert isinstance(model, VLLM) and model.max_prompt_tokens == expected_prompt_tokens
        [args] = stub.args
        assert (args.model, args.revision, args.data_parallel_size, args.max_num_seqs, args.seed, args.disable_log_stats) == (repo, revision, expected_dp, expected_seqs, 41, True)
        assert (args.gpu_memory_utilization, args.enforce_eager) == (gpu_mem, eager)


@pytest.mark.parametrize(("model_id", "repo", "revision"), [("qwen9b", "RedHatAI/Qwen3.5-9B-quantized.w8a8", "4257ccf0e5c6f87246fd96ea2e4fb16817101558"), ("qwen27b", "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"), ("goedel8b", "Goedel-LM/Goedel-Code-Prover-8B", "858f3b5e04bf24aca3a1a113ea1889a4de9ed4ef")])
def test_cpu_models(monkeypatch: pytest.MonkeyPatch, model_id: str, repo: str, revision: str) -> None:
    stub = _stub_engine(monkeypatch)
    monkeypatch.setenv("TINY_HARNESS_GPU_POOL", "4")
    monkeypatch.setattr(vllm.current_platform, "is_cpu", lambda: True)
    bad_cls: Any = VLLM
    with pytest.raises(TypeError):
        bad_cls(model=model_id, backend="cpu")
    with VLLM(model=model_id) as model:
        [args] = stub.args
        assert (args.model, args.revision) == (repo, revision)
        assert (args.data_parallel_size, args.max_num_seqs, args.max_model_len, model.max_prompt_tokens) == (1, 1, 8192, 6144)
        assert args.language_model_only and args.enforce_eager and not vars(args).get("enable_sleep_mode")
        assert args.dtype == "bfloat16" and args.kv_cache_memory_bytes == 2 * 1024**3


def test_cpu_limits_and_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = _stub_engine(monkeypatch)
    monkeypatch.setattr(vllm.current_platform, "is_cpu", lambda: True)
    with VLLM(model="qwen9b", max_tokens=512, max_model_len=4096) as model:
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
        VLLM()
    monkeypatch.setenv("TINY_HARNESS_GPU_POOL", "2")
    for bad_kwargs in ({"max_tokens": True}, {"max_model_len": True}, {"max_num_seqs": True}, {"max_num_seqs": 0}, {"model": "Qwen/Qwen3.5-9B"}, {"model": "meta-llama/Llama-3.1-8B-Instruct"}, {"model": "RedHatAI/Qwen3.5-9B-quantized.w8a8@main"}, {"model": "unknown"}, {"model": ""}, {"reasoning_effort": "high"}, {"reasoning_effort": "medium"}, {"reasoning_effort": "low"}, {"reasoning_effort": "xhigh"}, {"reasoning_effort": "none"}, {"reasoning_effort": ""}, {"reasoning_effort": "on", "enable_thinking": False}):
        with pytest.raises(AssertionError):
            VLLM(**bad_kwargs)


def test_vllm_native_on_off_reasoning_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TINY_HARNESS_GPU_POOL", raising=False)
    monkeypatch.setattr(vllm.current_platform, "is_cpu", lambda: False)
    stub = _stub_engine(monkeypatch)
    with VLLM(model="qwen9b", reasoning_effort="on") as on_model:
        assert on_model.enable_thinking is True and on_model.reasoning_effort == "on"
    with VLLM(model="qwen9b", reasoning_effort="off") as off_model:
        assert off_model.enable_thinking is False and off_model.reasoning_effort == "off"
    assert stub.args[0].reasoning_parser == "qwen3" and not hasattr(stub.args[1], "reasoning_parser")


def _assert_shutdown_on_error_and_atexit(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = _stub_engine(monkeypatch)
    for exc in (RuntimeError("body boom"), KeyboardInterrupt()):
        stub.events.clear()
        with pytest.raises(type(exc)) as caught, VLLM() as failing_model:
            Mock(side_effect=exc)()
        assert caught.value is exc and stub.events == ["RedHatAI:shutdown:True"] and failing_model.loop.is_closed()
    stub.events.clear()
    stub.atexit_events.clear()
    stub.atexit_callbacks.clear()
    bare = VLLM()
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
    with VLLM(max_tokens=4096) as model:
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
        VLLM()
    assert caught.value is exc and not registered
    created_loops: list[asyncio.AbstractEventLoop] = []
    created_threads: list[threading.Thread] = []
    monkeypatch.setattr(vllm, "start_blocking_portal", lambda: _tracked_portal(created_loops.append, created_threads.append))
    monkeypatch.setattr(vllm.AsyncLLM, "from_engine_args", Mock(side_effect=exc))
    with pytest.raises(type(exc)) as caught:
        VLLM()
    assert caught.value is exc and not registered and len(created_loops) == 1 and created_loops[0].is_closed() and len(created_threads) == 1 and not created_threads[0].is_alive()
    stub = _stub_engine(monkeypatch)
    monkeypatch.setattr(vllm.atexit, "register", Mock(side_effect=exc))
    with pytest.raises(type(exc)) as caught:
        VLLM()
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
    with VLLM() as model:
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


async def _close_on_loop(model: VLLM) -> None:
    model.__exit__()


def _assert_engine_error_close(monkeypatch: pytest.MonkeyPatch, on_loop: bool) -> None:
    stub = _stub_engine(monkeypatch, on_shutdown=Mock(side_effect=RuntimeError("engine fail")))
    failing = VLLM()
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
    model = VLLM()
    model.portal.start_task_soon(_close_on_loop, model).result(timeout=4)
    model.thread.join(timeout=4.0)
    assert stub.events == ["RedHatAI:shutdown:True"] and stub.atexit_events == ["register", "unregister"]
    assert not model.thread.is_alive() and model.loop.is_closed()
    holder: list[VLLM] = []
    re_stub = _stub_engine(monkeypatch, on_shutdown=lambda: holder[0].__exit__())
    reentrant = VLLM()
    holder.append(reentrant)
    reentrant.__exit__()
    assert re_stub.events == ["RedHatAI:shutdown:True"] and not reentrant.thread.is_alive() and reentrant.loop.is_closed()
    _assert_engine_error_close(monkeypatch, False)
    _assert_engine_error_close(monkeypatch, True)
