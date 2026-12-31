import json
import os
import subprocess
import sys
from inspect import cleandoc
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.cli_guard import register_stub
from tiny_harness.llms.antigravity import Antigravity, AntigravityNeonMedium
from tiny_harness.llms.claude import Claude, ClaudeSonnet
from tiny_harness.llms.codex import Codex, CodexSol
from tiny_harness.llms.model import HarnessWrapper
from tiny_harness.llms.pi import Pi, PiAstraLow


def _setup_isolated_stub_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host_home = tmp_path / "host_home"
    host_home.mkdir()
    monkeypatch.setenv("HOME", str(host_home))
    config_vars = ("CODEX_HOME", "PI_CODING_AGENT_DIR", "CLAUDE_CONFIG_DIR", "ANTIGRAVITY_APP_DATA_DIR", "JETSKI_APP_DATA_DIR", "CLOUDSDK_CONFIG", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME")
    (tmp_path / "bin").mkdir()
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    for var in (*Antigravity.auth_env, *Claude.auth_env, *Codex.auth_env, *Pi.auth_env, *config_vars, *(k for k in os.environ if k.startswith("GIT_"))):
        monkeypatch.delenv(var, raising=False)


def _install_stub(tmp_path: Path, binary: str, body: str) -> None:
    path = tmp_path / "bin" / binary
    path.write_text(f"#!{sys.executable}\n{body}\n", encoding="utf-8")
    path.chmod(0o755)
    register_stub(path)


def _seed_host_cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[HarnessWrapper], env_var: str) -> Path:
    cfg = tmp_path / f"cfg_{cls.binary}"
    cfg.mkdir()
    (cfg / "auth.json").write_text("secret")
    (cfg / "auth.json").chmod(0o000)
    for name in ("models.json", "settings.json", "AGENTS.md", "config.toml"):
        (cfg / name).write_text("host-only")
    monkeypatch.setenv(env_var, cfg.name)
    for key, val in (("OPENAI_API_KEY", "sk-test"), ("AWS_SECRET_ACCESS_KEY", "aws-secret"), ("GITHUB_TOKEN", "gh-secret"), ("ANTHROPIC_API_KEY", "ant-secret"), ("GIT_DIR", "/tmp/host.git")):
        monkeypatch.setenv(key, val)
    return cfg


def _assert_isolation_record(record: Path, cfg: Path, cls: type[HarnessWrapper], rel_dir: str) -> None:
    seen = json.loads(record.read_text())
    cwd, env = Path(seen["cwd"]), seen["env"]
    home, tmpdir = Path(env["HOME"]), Path(env["TMPDIR"])
    assert not home.is_relative_to(cwd) and not tmpdir.is_relative_to(cwd)
    assert not any(p.exists() for p in (cwd, home, tmpdir, cwd.parent))
    assert env["OPENAI_API_KEY"] == "sk-test"
    assert not ({"AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "ANTHROPIC_API_KEY", "GIT_DIR"} & set(env))
    assert env["GIT_CEILING_DIRECTORIES"] == str(cwd.parent) and env["GIT_CONFIG_NOSYSTEM"] == "1" and env["GIT_CONFIG_GLOBAL"] == os.devnull
    expected = {f"{rel_dir}/auth.json": str(cfg / "auth.json")}
    if cls is PiAstraLow:
        expected[f"{rel_dir}/models.json"] = "regular"
    assert seen["found"] == expected


@pytest.mark.parametrize(("cls", "env_var", "rel_dir"), [(PiAstraLow, "PI_CODING_AGENT_DIR", ".pi/agent"), (CodexSol, "CODEX_HOME", ".codex")])
def test_isolates_env_home_git_and_links_only_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[HarnessWrapper], env_var: str, rel_dir: str) -> None:
    _setup_isolated_stub_env(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    cfg = _seed_host_cfg(tmp_path, monkeypatch, cls, env_var)
    record = tmp_path / "iso.json"
    body = cleandoc(f"""
        import json, os, sys
        from pathlib import Path
        home = Path(os.environ["HOME"])
        state = Path(os.environ[{env_var!r}])
        assert state == home / {rel_dir!r}
        if {cls is PiAstraLow}:
            catalog = state / "models.json"
            assert not catalog.is_symlink()
            assert json.loads(catalog.read_text())["providers"]["openai"]["models"][0]["id"] == {cls.model_name!r}
        found = {{str(p.relative_to(home)): os.readlink(p) if p.is_symlink() else "regular" for p in home.rglob("*") if p.is_symlink() or p.is_file()}}
        Path({str(record)!r}).write_text(json.dumps({{"cwd": os.getcwd(), "env": dict(os.environ), "found": found}}))
        sys.exit(7)
    """)
    _install_stub(tmp_path, cls.binary, body)
    with pytest.raises(AssertionError, match=f"{cls.binary} failed"):
        cls()([{"role": "user", "content": "hello"}])
    _assert_isolation_record(record, cfg, cls, rel_dir)


def test_absolute_path_does_not_require_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_isolated_stub_env(tmp_path, monkeypatch)
    _install_stub(tmp_path, "pi", "import os, sys; sys.exit(os.environ['PATH'])")
    monkeypatch.setenv("PATH", f"{tmp_path}/bin:")
    with patch.object(os, "getcwd", side_effect=FileNotFoundError), pytest.raises(AssertionError) as caught:
        PiAstraLow()([{"role": "user", "content": "hello"}])
    assert str(caught.value).splitlines()[0] == f"pi failed: {tmp_path}/bin"


def test_path_preserves_parent_traversal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_isolated_stub_env(tmp_path, monkeypatch)
    _install_stub(tmp_path, "pi", "import os, sys; sys.exit(os.environ['PATH'])")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "missing/../bin:./bin:/absolute/./bin")
    with pytest.raises(AssertionError) as caught:
        PiAstraLow()([{"role": "user", "content": "hello"}])
    assert str(caught.value).splitlines()[0] == f"pi failed: {tmp_path}/missing/../bin:{tmp_path}/bin:/absolute/./bin"


def test_relative_path_survives_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _setup_isolated_stub_env(tmp_path, monkeypatch)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bin/python").symlink_to(sys.executable)
    _install_stub(tmp_path, "pi", "import sys; sys.exit(7)")
    for path in ("./" * 2044 + "bin", "./bin"):
        monkeypatch.setenv("PATH", path)
        with pytest.raises(AssertionError, match="pi failed"):
            PiAstraLow()([{"role": "user", "content": "hello"}])
    (tmp_path / "bin/pi").write_text("#!/usr/bin/env python\nimport sys; sys.exit(7)\n")
    with pytest.raises(AssertionError, match="pi failed"):
        PiAstraLow()([{"role": "user", "content": "hello"}])


@pytest.mark.parametrize("cls", [AntigravityNeonMedium, ClaudeSonnet, CodexSol, PiAstraLow])
def test_unregistered_cli_never_starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[HarnessWrapper]) -> None:
    binary = tmp_path / cls.binary
    binary.write_text("#!/bin/sh\nexit 1\n")
    binary.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    with patch.object(subprocess, "Popen") as spawn:
        with pytest.raises(AssertionError, match="unregistered LLM CLI"):
            cls()([{"role": "user", "content": "hello"}])
        spawn.assert_not_called()
