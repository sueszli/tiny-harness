import importlib.resources
import stat
import subprocess
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any, Self, get_args
from unittest.mock import Mock, patch

import pytest

from tiny_harness.llms.model import Model, Reply
from tiny_harness.main import ExecutionLoop
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.bash import Bash
from tiny_harness.tools.edit import Edit
from tiny_harness.tools.read import Read
from tiny_harness.tools.tool import discover_tools
from tiny_harness.tools.write import Write


def _lean_mount(sandbox: Sandbox) -> Path | None:
    with patch("subprocess.Popen", wraps=subprocess.Popen) as launch:
        assert sandbox(["true"], 5) == (0, b"")
    argv = launch.call_args.args[0]
    assert "/usr/bin/bwrap" in argv
    return Path(argv[argv.index("/opt/lean") - 1]) if "/opt/lean" in argv else None


def _make_fake_lean(root: Path, version: str) -> Path:
    (root / "bin").mkdir(parents=True)
    (root / "lib/lean").mkdir(parents=True)
    (root / "bin/lean").write_text(f"#!/bin/sh\necho 'Lean (version {version}, x86_64, Release)'\n", encoding="utf-8")
    (root / "bin/lean").chmod(0o755)
    (root / "lib/lean/Init.olean").write_bytes(b"init")
    return root


def _scripted_respond(replies: Iterator[Reply], _messages: list[dict[str, Any]], _tools: list[dict[str, object]], *, response_grammar: dict[str, Any] | None = None) -> tuple[Reply, str | None]:
    _ = response_grammar
    return next(replies), None


class _ScriptedModel(Model, abstract=True):
    max_prompt_tokens = 10000

    def __new__(cls, replies: list[Reply]) -> Self:
        model = object.__new__(cls)
        model.__dict__["_respond"] = partial(_scripted_respond, iter(replies))
        return model


def test_package_resources_and_discovery() -> None:
    pkg = importlib.resources.files("tiny_harness")
    assert pkg.joinpath("py.typed").is_file()
    for removed in ("lean-toolchain", "stage-lean.sh"):
        assert not pkg.joinpath(removed).is_file(), removed
    resources = Sandbox.resource_root()
    assert (resources / "lean-toolchain").is_file()
    for name in ("allocate-cpu.sh", "allocate-gpu.sh", "allocate-gpu-pool.sh", "precommit.sh", "setup-env.sh"):
        assert (resources / "scripts" / name).is_file(), name
    pin = (resources / "lean-toolchain").read_text(encoding="utf-8").strip()
    assert pin.startswith("leanprover/lean4:v")
    tool_names = {tool.name for tool in discover_tools()}
    expected = {"bash", "compact", "compile_lean", "compile_velvet", "edit", "eval_lean", "eval_velvet", "lean_author", "lean_prover", "read", "velvet_author", "verify_lean_defs", "verify_lean_theorem", "verify_velvet", "write"}
    assert tool_names == expected
    spec = get_args(get_args(Model.Choice.__value__)[1].constructor_factory())[1]
    assert {"qwen9b", "openai", "claude-haiku", "codex-luna", "antigravity-neon-low", "pi-astra-low"} <= set(spec.choices)


def test_sandbox_isolation_and_file_ops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ELAN_HOME", str(tmp_path / "no-elan"))
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (work / "link").symlink_to(outside)
    sandbox = Sandbox(work)
    sandbox("hello.txt", content="world")
    assert sandbox("hello.txt") == "world"
    for bad in (str(outside), "../outside.txt", "link"):
        with pytest.raises(AssertionError):
            sandbox(bad)
    code, out = sandbox(["bash", "-c", "tail -n +3 /proc/net/dev | cut -d: -f1 | tr -d '[:space:]'"], 5)
    assert code == 0 and out == b"lo"
    code, out = sandbox(["keyctl", "describe", "@u"], 5)
    assert code == 1 and b"Operation not permitted" in out
    with pytest.raises(AssertionError, match="system mount"):
        Sandbox(Path("/etc"))
    with Sandbox(temporary=True, prefix="smoke-") as temp:
        created = temp.cwd
        assert created.is_dir()
    assert not created.exists()


def test_sandbox_elan_home_uses_pinned_toolchain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin = (Sandbox.resource_root() / "lean-toolchain").read_text(encoding="utf-8").strip()
    slug = pin.replace("/", "--").replace(":", "---")
    pinned = tmp_path / "toolchains" / slug
    newer = tmp_path / "toolchains" / "leanprover--lean4---v99.0.0"
    for toolchain in (pinned, newer):
        (toolchain / "bin").mkdir(parents=True)
        (toolchain / "bin/lean").touch()
    monkeypatch.setenv("ELAN_HOME", str(tmp_path))
    assert _lean_mount(Sandbox(tmp_path)) == pinned
    (pinned / "bin/lean").unlink()
    assert _lean_mount(Sandbox(tmp_path)) is None


def test_sandbox_portable_stager_and_explicit_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin = (Sandbox.resource_root() / "lean-toolchain").read_text(encoding="utf-8").strip()
    slug, version = pin.replace("/", "--").replace(":", "---"), pin.rsplit(":", 1)[-1].lstrip("v")
    cache_dir, home = tmp_path / "cache", tmp_path / "home"
    home.mkdir()
    native = _make_fake_lean(tmp_path / "native-lean", version)
    monkeypatch.delenv("ELAN_HOME", raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("TINY_HARNESS_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("PATH", f"{native / 'bin'}:/usr/bin")
    sandbox = Sandbox(tmp_path)
    staged = cache_dir / f"elan-{slug}" / "toolchains" / slug
    assert _lean_mount(sandbox) == staged and stat.S_IMODE(cache_dir.lstat().st_mode) == 0o700
    with monkeypatch.context() as ctx:
        ctx.setattr(subprocess, "run", Mock(side_effect=AssertionError("hot path must not spawn subprocesses")))
        assert _lean_mount(sandbox) == staged
    code, out = sandbox(["lean", "--version"], 10)
    assert code == 0 and version in out.decode(errors="replace")


def test_sandbox_stager_rejects_symlink_cache_and_supports_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin = (Sandbox.resource_root() / "lean-toolchain").read_text(encoding="utf-8").strip()
    version = pin.rsplit(":", 1)[-1].lstrip("v")
    home, target_dir = tmp_path / "home", tmp_path / "target"
    home.mkdir()
    target_dir.mkdir(mode=0o755)
    target_dir.chmod(0o755)
    bad_cache = tmp_path / "symlink-cache"
    bad_cache.symlink_to(target_dir, target_is_directory=True)
    native = _make_fake_lean(tmp_path / "native-lean", version)
    monkeypatch.delenv("ELAN_HOME", raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("TINY_HARNESS_CACHE_DIR", str(bad_cache))
    monkeypatch.setenv("PATH", f"{native / 'bin'}:/usr/bin")
    assert _lean_mount(Sandbox(tmp_path)) is None and stat.S_IMODE(target_dir.lstat().st_mode) == 0o755
    custom_pin = tmp_path / "custom-toolchain"
    custom_pin.write_text("leanprover/lean4:v4.99.0\n", encoding="utf-8")
    custom_target = _make_fake_lean(tmp_path / "override-lean", "4.99.0")
    stager = tmp_path / "custom-stager.sh"
    stager.write_text(f"#!/bin/sh\nprintf '%s\\n' '{custom_target}'\n", encoding="utf-8")
    stager.chmod(0o755)
    assert _lean_mount(Sandbox(tmp_path, lean_toolchain=custom_pin, lean_stager=(str(stager),))) == custom_target


def test_execution_loop_scripted_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ELAN_HOME", str(tmp_path / "no-elan"))
    usage = {"prompt_tokens": 1, "completion_tokens": 1}
    replies = [Reply(calls=[("write", {"path": "note.txt", "content": "hello world"})], usage=usage), Reply(calls=[("edit", {"path": "note.txt", "old_text": "world", "new_text": "sandbox"})], usage=usage), Reply(calls=[("read", {"path": "note.txt"}), ("bash", {"command": "cat note.txt"})], usage=usage), Reply(content="done", usage=usage)]
    with Sandbox(temporary=True) as sandbox:
        steps = list(ExecutionLoop(_ScriptedModel(replies), "update note", sandbox, tools=(Write, Edit, Read, Bash)))
    assert len(steps) == 4 and steps[-1].error is None and str(steps[-1].reply) == "done"
    assert steps[2].outputs[0] == "hello sandbox" and "hello sandbox" in steps[2].outputs[1]
