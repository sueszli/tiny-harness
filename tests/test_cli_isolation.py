import json
import os
import subprocess
import sys
import tempfile
import time
from inspect import cleandoc
from pathlib import Path
from typing import ClassVar
from uuid import uuid4

import pytest

from tests.cli_guard import register_stub
from tiny_harness.llms.antigravity import Antigravity, AntigravityNeonLow
from tiny_harness.llms.claude import Claude, ClaudeHaiku
from tiny_harness.llms.codex import Codex, CodexLuna
from tiny_harness.llms.model import HarnessWrapper
from tiny_harness.llms.pi import Pi, PiAstraLow


class _C:
    PROVIDERS: tuple[type[HarnessWrapper], ...] = (PiAstraLow, ClaudeHaiku, AntigravityNeonLow, CodexLuna)
    STATE_VARS: ClassVar[dict[type[HarnessWrapper], tuple[str, ...]]] = {PiAstraLow: ("PI_CODING_AGENT_DIR",), ClaudeHaiku: ("CLAUDE_CONFIG_DIR",), AntigravityNeonLow: ("ANTIGRAVITY_APP_DATA_DIR", "JETSKI_APP_DATA_DIR"), CodexLuna: ("CODEX_HOME",)}
    AUTH_SPEC: ClassVar[dict[type[HarnessWrapper], tuple[str, str, str]]] = {CodexLuna: (".codex", "CODEX_HOME", "auth.json"), PiAstraLow: (".pi/agent", "PI_CODING_AGENT_DIR", "auth.json"), ClaudeHaiku: (".claude", "CLAUDE_CONFIG_DIR", ".credentials.json"), AntigravityNeonLow: (".gemini/antigravity-cli", "ANTIGRAVITY_APP_DATA_DIR", "antigravity-oauth-token")}
    CONFIG_VARS: tuple[str, ...] = ("CODEX_HOME", "PI_CODING_AGENT_DIR", "CLAUDE_CONFIG_DIR", "ANTIGRAVITY_APP_DATA_DIR", "JETSKI_APP_DATA_DIR", "CLOUDSDK_CONFIG", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME")

    def __new__(cls) -> None:
        return None


@pytest.fixture(autouse=True)
def _scrub_host_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host_home = tmp_path / "host_home"
    host_home.mkdir()
    monkeypatch.setenv("HOME", str(host_home))
    for var in (*Antigravity.auth_env, *Claude.auth_env, *Codex.auth_env, *Pi.auth_env, *_C.CONFIG_VARS, *(k for k in os.environ if k.startswith("GIT_"))):
        monkeypatch.delenv(var, raising=False)


def _envelope_code(binary: str) -> str:
    if binary == "pi":
        return 'emit = lambda text: print(json.dumps({"type": "message_end", "message": {"role": "assistant", "stopReason": "stop", "content": [{"type": "text", "text": text}], "usage": {"input": 1, "output": 1}}}))'
    if binary == "claude":
        return 'emit = lambda text: print(json.dumps({"type": "result", "is_error": False, "result": text, "usage": {"output_tokens": 1}}))'
    if binary == "agy":
        return 'emit = lambda text: print(json.dumps({"event": "result", "result": {"status": "SUCCESS", "response": text, "usage": {"output_tokens": 1}}}))'
    assert binary == "codex"
    return 'emit = lambda text: print(json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": text}}) + "\\n" + json.dumps({"type": "turn.completed", "usage": {"output_tokens": 1}}))'


def _with_stub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[HarnessWrapper], body: str) -> HarnessWrapper:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / cls.binary
    script.write_text(f"#!{sys.executable}\n{body}\n")
    script.chmod(0o755)
    register_stub(script)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', os.defpath)}")
    return cls()


def _home_tree_body(binary: str) -> str:
    return cleandoc(f"""
        import json, os
        from pathlib import Path
        {_envelope_code(binary)}
        home = Path(os.environ["HOME"])
        found = {{str(p.relative_to(home)): os.readlink(p) if p.is_symlink() else "regular" for p in home.rglob("*") if p.is_symlink() or p.is_file()}}
        emit(json.dumps({{"cwd": os.getcwd(), "home": str(home), "found": found, "cloudsdk": os.environ.get("CLOUDSDK_CONFIG")}}))
    """)


@pytest.mark.parametrize("cls", _C.PROVIDERS)
def test_cli_isolates_home_tmpdir_and_state_outside_cwd_per_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[HarnessWrapper]) -> None:
    keys = ("HOME", "TMPDIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", *_C.STATE_VARS[cls])
    body = cleandoc(f"""
        import json, os
        {_envelope_code(cls.binary)}
        emit(json.dumps({{"cwd": os.getcwd(), "paths": {{k: os.environ[k] for k in {keys!r}}}, "entries": sorted(os.listdir(os.getcwd()))}}))
    """)
    model = _with_stub(tmp_path, monkeypatch, cls, body)
    first = json.loads(model([{"role": "user", "content": "one"}]))
    second = json.loads(model([{"role": "user", "content": "two"}]))
    assert first["cwd"] != second["cwd"] and first["paths"]["HOME"] != second["paths"]["HOME"] and first["paths"]["TMPDIR"] != second["paths"]["TMPDIR"]
    expected_entries = ["instructions.md"] if cls in (ClaudeHaiku, CodexLuna) else []
    for run in (first, second):
        cwd, home, tmpdir = Path(run["cwd"]), Path(run["paths"]["HOME"]), Path(run["paths"]["TMPDIR"])
        assert run["entries"] == expected_entries and not home.is_relative_to(cwd) and not tmpdir.is_relative_to(cwd)
        assert all(Path(run["paths"][k]).is_relative_to(home) and not Path(run["paths"][k]).is_relative_to(cwd) for k in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME"))
        assert all(not Path(run["paths"][k]).is_relative_to(cwd) for k in _C.STATE_VARS[cls])
        assert not any(p.exists() for p in (cwd, home, tmpdir, cwd.parent))


@pytest.mark.parametrize("cls", _C.PROVIDERS)
def test_cli_env_positive_allowlist_and_provider_only_auth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[HarnessWrapper]) -> None:
    monkeypatch.chdir(tmp_path)
    unrelated = {"AWS_SECRET_ACCESS_KEY": "aws-secret", "GITHUB_TOKEN": "gh-secret", "HF_TOKEN": "hf-secret", "CUSTOM_HOST_SECRET": "host-secret", "SSH_AUTH_SOCK": "/tmp/ssh.sock", "PYTHONSTARTUP": "/tmp/startup.py", "NODE_OPTIONS": "--max-old-space-size=1", "GIT_DIR": "/tmp/host.git", "GIT_WORK_TREE": "/tmp/host-work"}
    all_auth = {"OPENAI_API_KEY": "sk-openai", "CODEX_API_KEY": "sk-codex", "OPENAI_BASE_URL": "https://openai.example", "OPENAI_ORG_ID": "org-1", "OPENAI_PROJECT_ID": "proj-1", "ANTHROPIC_API_KEY": "sk-ant", "ANTHROPIC_AUTH_TOKEN": "ant-tok", "CLAUDE_CODE_OAUTH_TOKEN": "claude-oauth", "ANTHROPIC_BASE_URL": "https://anthropic.example", "GEMINI_API_KEY": "gem-key", "GOOGLE_API_KEY": "goog-key", "GOOGLE_APPLICATION_CREDENTIALS": "rel/adc.json", "GOOGLE_CLOUD_PROJECT": "gcp-proj", "GOOGLE_CLOUD_LOCATION": "us-central1", "GOOGLE_GEMINI_BASE_URL": "https://gemini.example", "GOOGLE_GENAI_USE_VERTEXAI": "1", "GOOGLE_GENAI_USE_ENTERPRISE": "1", "AGY_ADC_AUTH": "true"}
    safe = {"TZ": "UTC", "HTTPS_PROXY": "http://proxy.example:8080", "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt"}
    synthetic = unrelated | all_auth | safe
    for key, value in synthetic.items():
        monkeypatch.setenv(key, value)
    body = cleandoc(f"""
        import json, os
        {_envelope_code(cls.binary)}
        wanted = {sorted(synthetic)!r}
        emit(json.dumps({{"keys": sorted(os.environ), "checked": {{k: os.environ[k] for k in wanted if k in os.environ}}}}))
    """)
    seen = json.loads(_with_stub(tmp_path, monkeypatch, cls, body)([{"role": "user", "content": "env"}]))
    allowed_keys = set(HarnessWrapper.base_env) | set(cls.auth_env) | {"HOME", "TMPDIR", "TERM", "GIT_CEILING_DIRECTORIES", "GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_GLOBAL", "GIT_TERMINAL_PROMPT", "GIT_DISCOVERY_ACROSS_FILESYSTEM", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", *_C.STATE_VARS[cls], *({"CLOUDSDK_CONFIG"} if cls is AntigravityNeonLow else ())}
    assert set(seen["keys"]) <= allowed_keys and not (set(seen["keys"]) & set(unrelated))
    assert {k: seen["checked"][k] for k in safe} == safe
    expected_auth = {k: str((tmp_path / v).absolute()) if k == "GOOGLE_APPLICATION_CREDENTIALS" else v for k, v in all_auth.items() if k in cls.auth_env}
    assert {k: seen["checked"][k] for k in seen["checked"] if k in all_auth} == expected_auth


def _populate_auth_dirs(host_home: Path, src: Path, cls: type[HarnessWrapper], auth_name: str) -> None:
    targets = {src: [auth_name]}
    if cls is AntigravityNeonLow:
        targets[src] += ["auth.json", "credentials.json", "oauth_creds.json"]
        targets[host_home / ".gemini"] = ["oauth_creds.json", "google_accounts.json"]
        targets[host_home / ".config/gcloud"] = ["application_default_credentials.json"]
    for directory, auth_names in targets.items():
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "rules").mkdir(exist_ok=True)
        (directory / "rules" / "r.md").write_text("host-rule")
        for sibling in ("settings.json", "AGENTS.md", "CLAUDE.md", "GEMINI.md", "config.toml", "mcp_config.json", "history.jsonl"):
            (directory / sibling).write_text("host-only")
        for name in auth_names:
            target = directory / name
            target.write_text("secret-never-read")
            target.chmod(0o000)


@pytest.mark.parametrize("cls", _C.PROVIDERS)
@pytest.mark.parametrize("configured", [False, True])
def test_cli_links_only_specific_auth_files_without_reading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[HarnessWrapper], configured: bool) -> None:
    host_home = tmp_path / "host_home"
    monkeypatch.chdir(tmp_path)
    rel_dir, env_var, auth_name = _C.AUTH_SPEC[cls]
    src = tmp_path / f"cfg_{cls.binary}" if configured else host_home / rel_dir
    if configured:
        monkeypatch.setenv(env_var, src.name)
    _populate_auth_dirs(host_home, src, cls, auth_name)
    model = _with_stub(tmp_path, monkeypatch, cls, _home_tree_body(cls.binary))
    result = json.loads(model([{"role": "user", "content": "auth"}]))
    generated = {".pi/agent/models.json": "regular"} if cls is PiAstraLow else {}
    assert result["found"] == {**generated, f"{rel_dir}/{auth_name}": str(src / auth_name)} and not Path(result["home"]).is_relative_to(Path(result["cwd"]))
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    monkeypatch.setenv("HOME", str(empty_home))
    for var in _C.CONFIG_VARS:
        monkeypatch.delenv(var, raising=False)
    assert json.loads(model([{"role": "user", "content": "empty"}]))["found"] == generated


def test_codex_runs_in_a_home_with_only_the_auth_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "AGENTS.md").write_text("ask before writing")
    (tmp_path / "auth.json").write_text("{}")
    monkeypatch.chdir(tmp_path.parent)
    monkeypatch.setenv("CODEX_HOME", tmp_path.name)
    body = cleandoc(f"""
        import json, os
        from pathlib import Path
        {_envelope_code("codex")}
        directory = Path(os.environ["CODEX_HOME"])
        assert directory.is_relative_to(os.environ["HOME"]) and not directory.is_relative_to(Path.cwd())
        assert [path.name for path in directory.iterdir()] == ["auth.json"]
        emit(str((directory / "auth.json").readlink()))
    """)
    model = _with_stub(tmp_path, monkeypatch, CodexLuna, body)
    assert model.binary == "codex" and model([]) == str(tmp_path / "auth.json")


def test_pi_pinned_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    host = tmp_path / "host"
    host.mkdir()
    (host / "models.json").write_text("host-only")
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(host))
    body = cleandoc(f"""
        import json, os
        from pathlib import Path
        {_envelope_code("pi")}
        emit((Path(os.environ["PI_CODING_AGENT_DIR"]) / "models.json").read_text())
    """)
    profile = json.loads(_with_stub(tmp_path, monkeypatch, PiAstraLow, body)([]))
    assert profile == {"providers": {"openai": {"api": "openai-responses", "baseUrl": "https://api.openai.com/v1", "models": [{"id": "gpt-6.3-astra", "reasoning": True, "contextWindow": 1_050_000, "maxTokens": 128_000}]}}}


def _setup_antigravity_dirs(tmp_path: Path) -> tuple[Path, Path, Path]:
    jetski, app_dir, gcloud = tmp_path / "jetski", tmp_path / "app_dir", tmp_path / "gcloud"
    for directory, name in ((jetski, "antigravity-oauth-token"), (app_dir, "antigravity-oauth-token"), (gcloud, "application_default_credentials.json")):
        directory.mkdir()
        (directory / name).write_text("tok")
        (directory / "other.json").write_text("skip")
    return jetski, app_dir, gcloud


def test_antigravity_supports_jetski_and_adc_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    jetski, app_dir, gcloud = _setup_antigravity_dirs(tmp_path)
    model = _with_stub(tmp_path, monkeypatch, AntigravityNeonLow, _home_tree_body("agy"))
    monkeypatch.setenv("JETSKI_APP_DATA_DIR", jetski.name)
    res_jetski = json.loads(model([{"role": "user", "content": "jetski"}]))
    assert res_jetski["found"] == {".gemini/antigravity-cli/antigravity-oauth-token": str(jetski / "antigravity-oauth-token")} and res_jetski["cloudsdk"] is None
    monkeypatch.setenv("ANTIGRAVITY_APP_DATA_DIR", app_dir.name)
    monkeypatch.setenv("CLOUDSDK_CONFIG", gcloud.name)
    adc_flags = ("AGY_ADC_AUTH", "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE")
    for falsy in ("false", "0"):
        for flag in adc_flags:
            monkeypatch.setenv(flag, falsy)
        res_off = json.loads(model([{"role": "user", "content": "off"}]))
        assert res_off["found"] == {".gemini/antigravity-cli/antigravity-oauth-token": str(app_dir / "antigravity-oauth-token")} and res_off["cloudsdk"] is None
    for flag in adc_flags:
        monkeypatch.delenv(flag)
    for flag, truthy in (("AGY_ADC_AUTH", "1"), ("GOOGLE_GENAI_USE_VERTEXAI", "True"), ("GOOGLE_GENAI_USE_ENTERPRISE", "on"), ("AGY_ADC_AUTH", "yes")):
        monkeypatch.setenv(flag, truthy)
        res_both = json.loads(model([{"role": "user", "content": "both"}]))
        assert res_both["found"] == {".gemini/antigravity-cli/antigravity-oauth-token": str(app_dir / "antigravity-oauth-token"), ".config/gcloud/application_default_credentials.json": str(gcloud / "application_default_credentials.json")}
        assert Path(res_both["cloudsdk"]) == Path(res_both["home"]) / ".config" / "gcloud"
        monkeypatch.delenv(flag)


@pytest.mark.parametrize("cls", _C.PROVIDERS)
def test_cli_prevents_git_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cls: type[HarnessWrapper]) -> None:
    repo = tmp_path / "repo"
    (repo / ".git" / "objects").mkdir(parents=True)
    (repo / ".git" / "refs").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    nested_tmp = repo / "tmp"
    nested_tmp.mkdir()
    pre = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=nested_tmp, capture_output=True, text=True, env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")})
    assert pre.returncode == 0 and pre.stdout.strip() == str(repo.resolve())
    monkeypatch.setattr(tempfile, "tempdir", str(nested_tmp))
    monkeypatch.setenv("GIT_DIR", str(repo / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(repo))
    body = cleandoc(f"""
        import json, os, subprocess
        {_envelope_code(cls.binary)}
        probe = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True)
        emit(json.dumps({{"cwd": os.getcwd(), "git_rc": probe.returncode, "ceiling": os.environ.get("GIT_CEILING_DIRECTORIES"), "nosystem": os.environ.get("GIT_CONFIG_NOSYSTEM"), "global": os.environ.get("GIT_CONFIG_GLOBAL"), "git_dir": os.environ.get("GIT_DIR"), "work_tree": os.environ.get("GIT_WORK_TREE")}}))
    """)
    result = json.loads(_with_stub(tmp_path, monkeypatch, cls, body)([{"role": "user", "content": "git"}]))
    assert result["git_rc"] != 0 and result["ceiling"] == str(Path(result["cwd"]).parent)
    assert result["nosystem"] == "1" and result["global"] == os.devnull and result["git_dir"] is None and result["work_tree"] is None


def test_cli_allows_large_provider_files_under_small_output_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker = tmp_path / "root"
    body = cleandoc(f"""
        import json, os
        from pathlib import Path
        {_envelope_code("codex")}
        Path({str(marker)!r}).write_text(str(Path(os.getcwd()).parent))
        (Path(os.environ["XDG_CACHE_HOME"]) / "cache.bin").write_bytes(b"c" * 65536)
        (Path(os.environ["TMPDIR"]) / "scratch.bin").write_bytes(b"t" * 65536)
        emit("ok")
    """)
    model = _with_stub(tmp_path, monkeypatch, CodexLuna, body)
    model.max_output = 4096
    assert model([{"role": "user", "content": "cache"}]) == "ok"
    assert not Path(marker.read_text()).exists()


def _assert_stream_flood(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marker: Path, stream: str) -> HarnessWrapper:
    marker.unlink()
    flood_body = cleandoc(f"""
        import sys
        from pathlib import Path
        Path({str(marker)!r}).write_text(str(Path.cwd().parent))
        out = sys.{stream}
        while True:
            out.write("x" * 1024)
            out.flush()
    """)
    flood_model = _with_stub(tmp_path, monkeypatch, CodexLuna, flood_body)
    flood_model.max_output = 4096
    flood_model.timeout = 10
    start = time.monotonic()
    with pytest.raises(AssertionError, match="codex failed: output exceeded 4096 bytes"):
        flood_model([{"role": "user", "content": "flood"}])
    assert time.monotonic() - start < 10 and not Path(marker.read_text()).exists()
    return flood_model


def test_cli_bounds_stdout_and_stderr_and_drains_concurrently(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    marker = tmp_path / "last_root"
    concurrent_body = f"import json, os, sys\nfrom pathlib import Path\n{_envelope_code('pi')}\nPath({str(marker)!r}).write_text(str(Path(os.getcwd()).parent))\nprompt = sys.stdin.read()\nsys.stderr.write('e' * 131072)\nsys.stderr.flush()\nemit(str(len(prompt)))"
    big_prompt = "p" * 131072
    ok_model = _with_stub(tmp_path, monkeypatch, PiAstraLow, concurrent_body)
    ok_model.max_output = 262144
    assert int(ok_model([{"role": "user", "content": big_prompt}])) > len(big_prompt) and not Path(marker.read_text()).exists()
    flood_model = _assert_stream_flood(tmp_path, monkeypatch, marker, "stdout")
    flood_model = _assert_stream_flood(tmp_path, monkeypatch, marker, "stderr")
    marker.unlink()
    _, err = flood_model([{"role": "user", "content": "flood"}], [])
    assert err is not None and "output exceeded 4096 bytes" in err and not Path(marker.read_text()).exists()
    marker.unlink()
    flood_model.max_output = 0
    with pytest.raises(AssertionError, match="invalid output limit"):
        flood_model([{"role": "user", "content": "bad"}])
    assert not marker.exists()


def _wait_child_exit(pid: int, marker: str) -> None:
    proc_cmd = Path(f"/proc/{pid}/cmdline")
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            cmdline = proc_cmd.read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            cmdline = []
        if marker.encode() not in cmdline:
            return
        time.sleep(0.02)
    assert False, f"child {pid} still alive"


@pytest.mark.parametrize("succeed", [True, False])
def test_cli_kills_process_group_even_when_child_holds_pipes_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, succeed: bool) -> None:
    record = tmp_path / "record.json"
    marker = uuid4().hex
    tail = 'emit("ok")' if succeed else "time.sleep(30)"
    body = cleandoc(f"""
        import json, os, subprocess, sys, time
        from pathlib import Path
        {_envelope_code("codex")}
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", {marker!r}], stdin=subprocess.DEVNULL)
        Path({str(record)!r}).write_text(json.dumps({{"pid": child.pid, "cwd": os.getcwd(), "home": os.environ["HOME"]}}))
        {tail}
    """)
    model = _with_stub(tmp_path, monkeypatch, CodexLuna, body)
    model.timeout = 10 if succeed else 2
    start = time.monotonic()
    if succeed:
        assert model([{"role": "user", "content": "bg"}]) == "ok"
    else:
        with pytest.raises(AssertionError, match="codex failed: timed out after 2 seconds"):
            model([{"role": "user", "content": "hang"}])
    assert time.monotonic() - start < 10
    info = json.loads(record.read_text())
    _wait_child_exit(info["pid"], marker)
    assert not Path(info["cwd"]).exists() and not Path(info["home"]).exists() and not Path(info["cwd"]).parent.exists()
