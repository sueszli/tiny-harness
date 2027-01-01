import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import Mock

import httpx2
import pytest

from tests.test_harness import FakeEngine, fake_cli, mock_openai, openai_payload
from tiny_harness.llms.antigravity import Antigravity
from tiny_harness.llms.claude import Claude
from tiny_harness.llms.codex import Codex
from tiny_harness.llms.model import Reply
from tiny_harness.llms.openai import Openai
from tiny_harness.llms.pi import Pi
from tiny_harness.llms.vllm import VLLM


class Const:
    DONE = json.dumps({"content": "Done.", "calls": []})
    MSG: ClassVar[list[dict[str, Any]]] = [{"role": "user", "content": "hi"}]
    QWEN9B_REPO = "RedHatAI/Qwen3.5-9B-quantized.w8a8"
    QWEN9B_REV = "4257ccf0e5c6f87246fd96ea2e4fb16817101558"
    QWEN27B_REPO = "Qwen/Qwen3.8-27B"

    def __new__(cls) -> None:
        pass


def _claude_stream(events: list[dict[str, Any]]) -> str:
    return "\n".join(map(json.dumps, events))


def _pi_stream(*messages: dict[str, Any]) -> str:
    return "\n".join(json.dumps({"type": "message_end", "message": m}) for m in messages)


def test_reply_model_defaults_to_none_and_preserves_positional_compatibility() -> None:
    assert Reply().model is None
    assert Reply("r", "c", [], {"prompt_tokens": 1, "completion_tokens": 2}).model is None
    assert Reply("r", "c", [], {"prompt_tokens": 1, "completion_tokens": 2}, "m").model == "m"
    assert Reply(content="ok", model="m").model == "m"


def test_openai_chat_exposes_provider_reported_model_not_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    reply, err = mock_openai(monkeypatch, [openai_payload(text=Const.DONE) | {"model": "gpt-5.4-2026-03-05"}], model="gpt-5.4")[0](Const.MSG, [])
    assert err is None and reply.model == "gpt-5.4-2026-03-05"

    reply, err = mock_openai(monkeypatch, [openai_payload(text=Const.DONE) | {"model": "  gpt-5.4-2026-03-05  "}], model="gpt-5.4")[0](Const.MSG, [])
    assert err is None and reply.model == "gpt-5.4-2026-03-05"

    missing = openai_payload(text=Const.DONE)
    del missing["model"]
    for raw in (missing, openai_payload(text=Const.DONE) | {"model": None}, openai_payload(text=Const.DONE) | {"model": ""}, openai_payload(text=Const.DONE) | {"model": "   "}, openai_payload(text=Const.DONE) | {"model": 123}):
        reply, err = mock_openai(monkeypatch, [httpx2.Response(200, json=raw)], model="gpt-5.4")[0](Const.MSG, [])
        assert err is None and reply.model is None

    cut = openai_payload(text="partial", status="incomplete", incomplete_reason="max_output_tokens") | {"model": "gpt-5.4-2026-03-05"}
    reply, err = mock_openai(monkeypatch, [cut], model="gpt-5.4")[0](Const.MSG, [])
    assert err == "error: reply cut off. think less" and reply.model == "gpt-5.4-2026-03-05"

    reply, err = mock_openai(monkeypatch, [openai_payload(text="{bad") | {"model": "gpt-5.4-2026-03-05"}], model="gpt-5.4")[0](Const.MSG, [])
    assert err == "error: bad tool call format. none ran" and reply.model == "gpt-5.4-2026-03-05"

    over_model, _ = mock_openai(monkeypatch, [], model="gpt-5.4")
    reply, err = over_model([{"role": "user", "content": "x" * 3 * over_model.max_prompt_tokens}], [])
    assert err is not None and err.startswith("error: context full") and reply.model is None

    reply, err = mock_openai(monkeypatch, [(401, {"error": {"message": "bad key", "type": "invalid_request_error"}})], model="gpt-5.4")[0](Const.MSG, [])
    assert err is not None and reply.model is None


def test_openai_explicit_model_reports_snapshot_and_clears_on_pinned_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    initial, _ = mock_openai(monkeypatch, [openai_payload(text=Const.DONE) | {"model": "gpt-6.3-astra-2026-05-01"}, openai_payload(text=Const.DONE) | {"model": None}, openai_payload(text=Const.DONE) | {"model": "gpt-5.4-2026-03-05"}])
    initial.__exit__()
    with Openai(model="gpt-6.3-astra", reasoning_effort="high") as model:
        reply, err = model(Const.MSG, [])
        assert err is None and reply.model == "gpt-6.3-astra-2026-05-01"
        missing_reply, missing_err = model(Const.MSG, [])
        assert missing_err is not None and missing_reply.model is None
        mismatch_reply, mismatch_err = model(Const.MSG, [])
        assert mismatch_err is not None and mismatch_reply.model is None


def _assert_vllm_configs(model: VLLM, cfg9: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model.engine, "model_config", cfg9, raising=False)
    reply_a, err_a = model(Const.MSG, [])
    reply_b, err_b = model(Const.MSG, [])
    assert err_a is None and err_b is None and reply_a.model == f"{Const.QWEN9B_REPO}@{Const.QWEN9B_REV}" and reply_a.model == reply_b.model

    monkeypatch.setattr(model.engine, "model_config", SimpleNamespace(model=Const.QWEN27B_REPO, revision="deadbeef"), raising=False)
    reply, err = model(Const.MSG, [])
    assert err is None and reply.model == f"{Const.QWEN27B_REPO}@deadbeef" and reply.model != reply_a.model

    monkeypatch.setattr(model.engine, "model_config", SimpleNamespace(model="/weights/local-qwen", revision=None), raising=False)
    reply, err = model(Const.MSG, [])
    assert err is None and reply.model == "/weights/local-qwen"

    monkeypatch.delattr(model.engine, "model_config")
    monkeypatch.setattr(model.engine, "vllm_config", SimpleNamespace(model_config=SimpleNamespace(model="repo/a", revision="rev1")), raising=False)
    reply, err = model(Const.MSG, [])
    assert err is None and reply.model == "repo/a@rev1"

    monkeypatch.setattr(model.engine, "model_config", SimpleNamespace(model="repo/a", revision="rev2"), raising=False)
    reply_rev2, err = model(Const.MSG, [])
    assert err is None and reply_rev2.model == "repo/a@rev2" and reply_rev2.model != reply.model


def test_vllm_chat_identifies_actual_loaded_local_model(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg9 = SimpleNamespace(model=Const.QWEN9B_REPO, revision=Const.QWEN9B_REV)
    engine = FakeEngine(["t</think>ok"] * 8 + ["unclosed", "t</think><tool_call>"])
    monkeypatch.setattr(engine, "shutdown", Mock(), raising=False)
    monkeypatch.setattr("tiny_harness.llms.vllm.AsyncEngineArgs", SimpleNamespace)
    monkeypatch.setattr("tiny_harness.llms.vllm.AsyncLLM.from_engine_args", lambda args: engine)
    with VLLM(model="qwen9b") as model:
        _assert_vllm_configs(model, cfg9, monkeypatch)
        monkeypatch.delattr(model.engine, "vllm_config")
        monkeypatch.delattr(model.engine, "model_config")
        reply, err = model(Const.MSG, [])
        assert err is None and reply.model is None
        monkeypatch.setattr(model.engine, "model_config", SimpleNamespace(model="   ", revision="rev1"), raising=False)
        reply, err = model(Const.MSG, [])
        assert err is None and reply.model is None
        monkeypatch.setattr(model.engine, "model_config", cfg9, raising=False)
        reply, err = model(Const.MSG, [])
        assert err == "error: reply cut off. think less" and reply.model == f"{Const.QWEN9B_REPO}@{Const.QWEN9B_REV}"
        reply, err = model(Const.MSG, [])
        assert err == "error: bad tool call format. none ran" and reply.model == f"{Const.QWEN9B_REPO}@{Const.QWEN9B_REV}"
        model.max_prompt_tokens = 1
        reply, err = model(Const.MSG, [])
        assert err is not None and err.startswith("error: context full") and reply.model is None
    assert not model.thread.is_alive() and model.loop.is_closed()


def _assert_claude_invalid_streams(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, init: dict[str, Any], result: dict[str, Any]) -> None:
    usage_res = result | {"modelUsage": {"claude-haiku-5-5-20260101": {"outputTokens": 5}}}
    for bad_events in ([{"type": "assistant", "message": {"model": "claude-opus-5-5-20260101", "content": []}}, {"type": "assistant", "message": {"model": "claude-sonnet-5-5-20260101", "content": []}}], [{"type": "assistant", "message": {"model": "claude-opus-5-5-20260101", "content": []}}, {"type": "assistant", "message": {"content": []}}], [{"type": "assistant", "message": {"model": "<synthetic>", "content": []}}], [{"type": "assistant", "message": {"model": "", "content": []}}]):
        reply, err = fake_cli(tmp_path, monkeypatch, Claude, [_claude_stream([init, *bad_events, usage_res])], raw=True)[0](Const.MSG, [])
        assert err is None and reply.model is None

    reply, err = fake_cli(tmp_path, monkeypatch, Claude, [_claude_stream([init, usage_res])], raw=True)[0](Const.MSG, [])
    assert err is None and reply.model == "claude-haiku-5-5-20260101"

    for bad_usage in ({}, {"<synthetic>": {"outputTokens": 5}}, {"   ": {"outputTokens": 5}}, {"claude-opus-5-5": {"outputTokens": 1}, "claude-haiku-5-5": {"outputTokens": 4}}):
        reply, err = fake_cli(tmp_path, monkeypatch, Claude, [_claude_stream([init, result | {"modelUsage": bad_usage}])], raw=True)[0](Const.MSG, [])
        assert err is None and reply.model is None


def test_claude_chat_exposes_provider_reported_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = {"type": "result", "is_error": False, "result": "", "structured_output": {"content": "Done.", "calls": []}, "usage": {"output_tokens": 5}}
    init = {"type": "system", "subtype": "init", "model": "claude-haiku-5-5"}

    stream = _claude_stream([init, {"type": "assistant", "message": {"model": "claude-haiku-5-5-20260101", "content": []}}, result])
    reply, err = fake_cli(tmp_path, monkeypatch, Claude, [stream], raw=True)[0](Const.MSG, [])
    assert err is None and reply.model == "claude-haiku-5-5-20260101"

    same_two = _claude_stream([init, {"type": "assistant", "message": {"model": "claude-haiku-5-5-20260101", "content": []}}, {"type": "assistant", "message": {"model": "claude-haiku-5-5-20260101", "content": []}}, result])
    reply, err = fake_cli(tmp_path, monkeypatch, Claude, [same_two], raw=True)[0](Const.MSG, [])
    assert err is None and reply.model == "claude-haiku-5-5-20260101"

    _assert_claude_invalid_streams(tmp_path, monkeypatch, init, result)

    bad_format = _claude_stream([init, {"type": "assistant", "message": {"model": "claude-haiku-5-5-20260101", "content": []}}, {"type": "result", "is_error": False, "result": "{bad", "usage": {"output_tokens": 5}}])
    reply, err = fake_cli(tmp_path, monkeypatch, Claude, [bad_format], raw=True)[0](Const.MSG, [])
    assert err == "error: bad tool call format. none ran" and reply.model == "claude-haiku-5-5-20260101"

    reply, err = fake_cli(tmp_path, monkeypatch, Claude, ["x"], code=1)[0](Const.MSG, [])
    assert err is not None and reply.model is None


def test_pi_chat_uses_response_model_and_never_requested_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reported = _pi_stream({"role": "assistant", "stopReason": "stop", "model": "gpt-6.3-astra", "responseModel": "gpt-5.4-2026-03-05", "content": [{"type": "text", "text": Const.DONE}], "usage": {"input": 10, "output": 5}})
    reply, err = fake_cli(tmp_path, monkeypatch, Pi, [reported], raw=True)[0](Const.MSG, [])
    assert err is None and reply.model == "gpt-5.4-2026-03-05"

    for extra in ({}, {"responseModel": None}, {"responseModel": ""}, {"responseModel": "   "}, {"responseModel": 42}):
        unreported = _pi_stream({"role": "assistant", "stopReason": "stop", "model": "gpt-6.3-astra", "content": [{"type": "text", "text": Const.DONE}], "usage": {"input": 10, "output": 5}} | extra)
        reply, err = fake_cli(tmp_path, monkeypatch, Pi, [unreported], raw=True)[0](Const.MSG, [])
        assert err is None and reply.model is None

    retried = _pi_stream({"role": "assistant", "stopReason": "error", "errorMessage": "retry", "model": "gpt-6.3-astra", "responseModel": "old-model"}, {"role": "assistant", "stopReason": "stop", "model": "gpt-6.3-astra", "responseModel": "gpt-6.3-astra-2026-05-01", "content": [{"type": "text", "text": Const.DONE}], "usage": {"input": 10, "output": 5}})
    reply, err = fake_cli(tmp_path, monkeypatch, Pi, [retried], raw=True)[0](Const.MSG, [])
    assert err is None and reply.model == "gpt-6.3-astra-2026-05-01"

    bad_format = _pi_stream({"role": "assistant", "stopReason": "stop", "model": "gpt-6.3-astra", "responseModel": "gpt-5.4-2026-03-05", "content": [{"type": "text", "text": "{bad"}], "usage": {"input": 10, "output": 5}})
    reply, err = fake_cli(tmp_path, monkeypatch, Pi, [bad_format], raw=True)[0](Const.MSG, [])
    assert err == "error: bad tool call format. none ran" and reply.model == "gpt-5.4-2026-03-05"

    reply, err = fake_cli(tmp_path, monkeypatch, Pi, ["x"], code=1)[0](Const.MSG, [])
    assert err is not None and reply.model is None


def test_codex_and_antigravity_chat_return_none_when_provider_model_unavailable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reply, err = fake_cli(tmp_path, monkeypatch, Codex, [Const.DONE])[0](Const.MSG, [])
    assert err is None and reply.model is None

    antigravity_with_init = "\n".join(map(json.dumps, [{"event": "init", "init": {"model": "gemini-4-neon-low"}}, {"event": "step_update", "step_update": {"step_type": "agent_response"}}, {"event": "result", "result": {"status": "SUCCESS", "response": Const.DONE, "usage": {"input_tokens": 10, "output_tokens": 5}}}]))
    reply, err = fake_cli(tmp_path, monkeypatch, Antigravity, [antigravity_with_init], raw=True)[0](Const.MSG, [])
    assert err is None and reply.model is None


def test_caller_can_compare_two_reviewers_for_same_different_or_unknown_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    openai_reply, err = mock_openai(monkeypatch, [openai_payload(text=Const.DONE) | {"model": "gpt-5.4-2026-03-05"}], model="gpt-5.4")[0](Const.MSG, [])
    assert err is None

    pi_same = json.dumps({"type": "message_end", "message": {"role": "assistant", "stopReason": "stop", "model": "gpt-6.3-astra", "responseModel": "gpt-5.4-2026-03-05", "content": [{"type": "text", "text": Const.DONE}], "usage": {"input": 10, "output": 5}}})
    pi_reply, err = fake_cli(tmp_path, monkeypatch, Pi, [pi_same], raw=True)[0](Const.MSG, [])
    assert err is None and openai_reply.model is not None and openai_reply.model == pi_reply.model

    claude_diff = "\n".join(map(json.dumps, [{"type": "assistant", "message": {"model": "claude-sonnet-5-5-20260101", "content": []}}, {"type": "result", "is_error": False, "result": "", "structured_output": {"content": "Done.", "calls": []}, "usage": {"output_tokens": 5}}]))
    claude_reply, err = fake_cli(tmp_path, monkeypatch, Claude, [claude_diff], raw=True)[0](Const.MSG, [])
    assert err is None and claude_reply.model is not None and openai_reply.model != claude_reply.model

    codex_reply, err = fake_cli(tmp_path, monkeypatch, Codex, [Const.DONE])[0](Const.MSG, [])
    assert err is None and codex_reply.model is None
