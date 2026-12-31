import fcntl
import os
import resource
import shutil
import signal
import socket
import stat
import subprocess
import time
from collections.abc import Iterator
from inspect import cleandoc
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from unittest.mock import Mock, patch
from uuid import uuid4

import pytest

from tests.test_tools import VisionModel, make_pdf
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.read import Read
from tiny_harness.tools.tool import discover_tools


@pytest.fixture
def host_canary(tmp_path: Path) -> Iterator[Path]:
    with TemporaryDirectory(prefix="sandbox-canary-", dir=tmp_path.parent) as directory:
        canary = Path(directory) / "canary"
        content = uuid4().hex
        canary.write_text(content)
        yield canary
        assert canary.read_text() == content


def test_file_tools_cannot_access_host_canary(tmp_path: Path, host_canary: Path) -> None:
    (tmp_path / "file-link").symlink_to(host_canary)
    (tmp_path / "dir-link").symlink_to(host_canary.parent, target_is_directory=True)
    original = host_canary.read_text()
    for path in [str(host_canary), f"../{host_canary.parent.name}/{host_canary.name}", "file-link", f"dir-link/{host_canary.name}"]:
        calls = [("read", {"path": path}), ("edit", {"path": path, "old_text": original, "new_text": "edited"}), ("write", {"path": path, "content": "overwritten"})]
        for name, arguments in calls:
            with pytest.raises(AssertionError) as error:
                {tool.name: tool for tool in discover_tools()}[name](**arguments, sandbox=Sandbox(tmp_path))
            assert original not in str(error.value)


def _host_isolation_script() -> str:
    return cleandoc("""
        set -e
        [[ "$HOME" == /tmp && ! -e "$(dirname "$1")" && ! -e /sys && ! -v SANDBOX_TEST_TOKEN && -z "$CUDA_VISIBLE_DEVICES" && -v CUDA_VISIBLE_DEVICES ]]
        if ls -A -- ~/.ssh >/dev/null 2>&1 || cat -- "$1" >/dev/null 2>&1 || head -c 1 -- "$2/tiny_harness/sandbox.py" >/dev/null 2>&1
        then
            exit 1
        fi
        shopt -s nullglob
        devices=(/dev/nvidia*)
        [[ ${#devices[@]} -eq 0 && -z "$(ls -A /usr/local)" ]]
        [[ ! -w / && ! -w /usr/local && ! -w /dev && ! -w /usr ]]
        for dir in /tmp /dev/shm
        do
            printf x > "$dir/f"
            (( $(stat -f -c '%b * %S' "$dir") == 1 << 30 ))
        done
    """)


def test_bash_cannot_see_host_mounts_or_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SANDBOX_TEST_TOKEN", uuid4().hex)
    repo = Path(__file__).parents[1].resolve()
    with TemporaryDirectory(prefix=".sandbox-canary-", dir=Path.home()) as directory:
        canary = Path(directory) / "canary"
        content = uuid4().hex
        canary.write_text(content)
        code, output = Sandbox(tmp_path)(["bash", "-c", _host_isolation_script(), "bash", str(canary), str(repo)], 5)
        assert code == 0, (code, output)
        assert canary.read_text() == content


def test_seccomp_denies_keyrings(tmp_path: Path) -> None:
    for args in (["describe", "@u"], ["add", "user", "canary", "x", "@t"], ["request", "user", "canary", "@t"]):
        code, output = Sandbox(tmp_path)(["keyctl", *args], 5)
        assert code == 1 and b"Operation not permitted" in output, f"keyctl {args[0]} expected eperm, got {code} {output!r}"


def test_bash_cannot_see_or_signal_host_processes(tmp_path: Path) -> None:
    code, output = Sandbox(tmp_path)(["ps", "-eo", "comm="], 5)
    commands = set(output.decode().split())
    assert code == 0 and "ps" in commands and commands <= {"bwrap", "ps"}, (code, output)

    pid = os.getpid()
    script = cleandoc("""
        namespace=$(readlink "/proc/$$/ns/pid") || exit 125
        [[ "$namespace" != "$2" && ! -e "/proc/$1" ]] || exit 125
        kill -9 "$1"
    """)
    code, output = Sandbox(tmp_path)(["bash", "-c", script, "bash", str(pid), os.readlink("/proc/self/ns/pid")], 5)
    assert code == 1 and b"No such process" in output, (code, output)
    assert os.getpid() == pid


def test_inheritable_host_file_descriptor_is_closed(tmp_path: Path, host_canary: Path) -> None:
    with host_canary.open("rb") as file:
        os.set_inheritable(file.fileno(), True)
        code, output = Sandbox(tmp_path)(["ls", "-1", "/proc/self/fd"], 5)
    assert code == 0 and output.splitlines() == [b"0", b"1", b"2", b"3"], (code, output)


def test_network_cannot_reach_host_or_external_address(tmp_path: Path) -> None:
    script = cleandoc("""
        import socket
        import sys

        with open("/proc/net/dev") as interfaces:
            assert [line.split(":")[0].strip() for line in interfaces.readlines()[2:]] == ["lo"]

        for address in [("127.0.0.1", int(sys.argv[1])), ("192.0.2.1", 80)]:
            with socket.socket() as client:
                client.settimeout(1)
                assert client.connect_ex(address) != 0, address
    """)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        code, output = Sandbox(tmp_path)(["python3", "-c", script, str(listener.getsockname()[1])], 5)
    assert code == 0, (code, output)


def test_slurm_commands_fail_in_isolated_namespace(tmp_path: Path) -> None:
    script = cleandoc("""
        set -e
        namespace=$(readlink /proc/self/ns/net)
        interfaces=$(tail -n +3 /proc/net/dev | cut -d: -f1 | tr -d '[:space:]')
        [[ "$namespace" != "$1" && "$interfaces" == lo && "$USER" == agent ]]
        set +e
        sbatch --test-only --wrap true
        submitted=$?
        squeue --noheader
        printf '\\nslurm exit codes %d %d\\n' "$submitted" "$?"
    """)
    code, output = Sandbox(tmp_path)(["bash", "-c", script, "bash", os.readlink("/proc/self/ns/net")], 8)
    assert code == 0, (code, output)
    status = output.decode().splitlines()[-1].split()
    assert status[:3] == ["slurm", "exit", "codes"] and len(status) == 5, output
    assert int(status[3]) != 0 and int(status[4]) != 0, output


def _bg_spawn_script() -> str:
    return cleandoc("""
        set -e
        sleep "$1" </dev/null >/dev/null 2>&1 &
        setsid nohup sleep "$1" </dev/null >/dev/null 2>&1 &
        (
            (
                sleep "$1" </dev/null >/dev/null 2>&1 &
            ) &
            wait "$!"
        )
        for _ in {1..40}
        do
            if [[ $(ps -C sleep -o args= | grep -Fc -- "sleep $1") == 3 ]]
            then
                exit 0
            fi
            sleep 0.05
        done
        exit 1
    """)


def test_background_processes_die_when_call_returns(tmp_path: Path) -> None:
    marker = f"300.{uuid4().int}"
    code, output = Sandbox(tmp_path)(["bash", "-c", _bg_spawn_script(), "bash", marker], 6)
    survivors = []
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if marker.encode() in cmdline.read_bytes().split(b"\0"):
                survivors.append(int(cmdline.parent.name))
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    for pid in survivors:
        os.kill(pid, signal.SIGKILL)
    assert code == 0, (code, output)
    assert not survivors, survivors


def test_completed_command_needs_no_group_signal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "killpg", lambda pid, sig: pytest.fail(f"signaled group {pid} after command completion: {sig}"))
    assert Sandbox(tmp_path)(["true"], 5) == (0, b"")


def test_teardown_ignores_reused_pid_permission_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox = Sandbox(tmp_path)
    readlink = Mock(side_effect=PermissionError)
    monkeypatch.setattr(os, "readlink", readlink)
    assert sandbox(["true"], 5) == (0, b"")
    readlink.assert_called_once()


def test_timeout_stops_background_writer(tmp_path: Path) -> None:
    running = tmp_path / "running"
    output_file = tmp_path / "ticks"
    running.touch()
    script = cleandoc("""
        while [[ -e running ]]
        do
            printf x >> ticks
            sleep 0.1
        done </dev/null >/dev/null 2>&1 &
        wait
    """)
    try:
        code, output = Sandbox(tmp_path)(["bash", "-c", script], 1)
        assert code is None, (code, output)
        size = output_file.stat().st_size
        assert size > 0
        time.sleep(0.35)
        assert output_file.stat().st_size == size
    finally:
        running.unlink()


def test_omitted_stdin_is_not_a_pipe(tmp_path: Path) -> None:
    code, output = Sandbox(tmp_path)(["test", "-p", "/dev/stdin"], 5)
    assert code == 1, (code, output)


def test_output_flood_is_drained_and_capped(tmp_path: Path) -> None:
    start = time.monotonic()
    code, output = Sandbox(tmp_path)(["bash", "-c", "yes | head -c 50000000"], 10, 10000)
    assert code == 0, code
    assert time.monotonic() - start < 10
    assert len(output) <= 10000 and b"bytes cut" in output and output.startswith(b"y\ny\n") and output.endswith(b"y\n")


def test_setup_and_exec_failures_fail_closed(tmp_path: Path) -> None:
    for stdout_only in (False, True):
        with pytest.raises(AssertionError, match="^sandbox failed to start.*nonexistent"):
            Sandbox(tmp_path)(["/usr/bin/nonexistent"], 5, stdout_only=stdout_only)
    mount = tmp_path / "mount"
    mount.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    sandbox = Sandbox(work, readonly=(mount,))
    mount.rmdir()
    effect = work / "would-run"
    with pytest.raises(AssertionError, match="^sandbox failed to start"):
        sandbox(["touch", str(effect)], 5)
    assert not effect.exists()


def test_invalid_output_limit_prevents_launch(tmp_path: Path) -> None:
    with pytest.raises(AssertionError):
        Sandbox(tmp_path)(["touch", "ran"], timeout=5, keep=-1)
    assert not (tmp_path / "ran").exists()


def test_write_failures_say_why(tmp_path: Path) -> None:
    sandbox = Sandbox(tmp_path)
    with pytest.raises(AssertionError, match="write failed: ../outside: outside the workspace"):
        sandbox("../outside", content="x")
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(AssertionError, match="write failed: pipe: timed out"):
        sandbox("pipe", content="x")


def test_stdout_only_excludes_diagnostics(tmp_path: Path) -> None:
    sandbox = Sandbox(tmp_path)
    argv = ["sh", "-c", "echo warning >&2; cat"]
    assert sandbox(argv, 5, stdin=b"\x00", stdout_only=True) == (0, b"\x00")
    assert sandbox(argv, 5, stdin=b"\x00") == (0, b"warning\n\x00")


def test_command_can_restore_permissions(tmp_path: Path) -> None:
    with Sandbox(tmp_path, temporary=True) as sandbox:
        command = ["sh", "-c", "cat > result; printf done; chmod 000 ."]
        assert sandbox(command, 5, stdin=b"artifact", restore_permissions=True) == (0, b"done")
        assert stat.S_IMODE(sandbox.cwd.stat().st_mode) == 0o700
        assert (sandbox.cwd / "result").read_text() == "artifact"
        assert sandbox(["chmod", "000", "."], 5) == (0, b"")
        assert stat.S_IMODE(sandbox.cwd.stat().st_mode) == 0o000


def test_read_bytes_host_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox = Sandbox(tmp_path)
    getrlimit = resource.getrlimit
    monkeypatch.setattr(resource, "getrlimit", lambda key: (0, 8 << 20) if key == resource.RLIMIT_FSIZE else getrlimit(key))
    (tmp_path / "small.txt").write_text("hi")
    assert sandbox("small.txt") == "hi"
    (tmp_path / "large.pdf").write_bytes(b"x" * (9 << 20))
    with pytest.raises(AssertionError, match="file size limit"):
        sandbox("large.pdf", max_bytes=32_000_000)


def test_read_bytes_is_exact_and_capped(tmp_path: Path) -> None:
    blob = bytes(range(256)) * 4
    (tmp_path / "blob").write_bytes(blob)
    sandbox = Sandbox(tmp_path)
    assert sandbox("blob", max_bytes=len(blob)) == blob
    with pytest.raises(AssertionError, match="blob is not UTF-8"):
        sandbox("blob")
    with pytest.raises(AssertionError, match="larger than 10485760 bytes"):
        sandbox("/dev/zero", max_bytes=10 << 20)


def _lean_pin() -> str:
    return (Sandbox.resource_root() / "lean-toolchain").read_text(encoding="utf-8").strip()


def _staged_sandbox(pkg: Path, work: Path) -> Sandbox:
    return Sandbox(work, lean_toolchain=pkg / "lean-toolchain", lean_stager=("bash", str(pkg / "scripts/setup-env.sh"), "--stage-lean"))


def _lean_mount(sandbox: Sandbox) -> Path | None:
    with patch("subprocess.Popen", wraps=subprocess.Popen) as launch:
        assert sandbox(["true"], 5) == (0, b"")
    argv = launch.call_args.args[0]
    assert "/usr/bin/bwrap" in argv
    return Path(argv[argv.index("/opt/lean") - 1]) if "/opt/lean" in argv else None


def test_lean_is_the_pinned_toolchain_not_the_newest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin = _lean_pin()
    pinned, newer = (tmp_path / "toolchains" / name for name in (pin.replace("/", "--").replace(":", "---"), "leanprover--lean4---v99.0.0"))
    for toolchain in (pinned, newer):
        (toolchain / "bin").mkdir(parents=True)
        (toolchain / "bin/lean").touch()
    monkeypatch.setenv("ELAN_HOME", str(tmp_path))
    assert _lean_mount(Sandbox(tmp_path)) == pinned
    (pinned / "bin/lean").unlink()
    assert _lean_mount(Sandbox(tmp_path)) is None


def _stage_pkg(tmp_path: Path, name: str = "pkg") -> tuple[Path, Path]:
    resources = Sandbox.resource_root()
    pkg, node_cache = tmp_path / name, tmp_path / f"{name}-node-cache"
    (pkg / "scripts").mkdir(parents=True)
    (pkg / "lean-toolchain").write_text((resources / "lean-toolchain").read_text(encoding="utf-8"), encoding="utf-8")
    stager = pkg / "scripts/setup-env.sh"
    stager.write_text((resources / "scripts/setup-env.sh").read_text(encoding="utf-8"), encoding="utf-8")
    stager.chmod(0o755)
    return pkg, node_cache


def _make_native_lean(root: Path, version: str, *, log: Path | None = None) -> Path:
    (root / "bin").mkdir(parents=True)
    (root / "lib/lean").mkdir(parents=True)
    (root / "src").mkdir(parents=True)
    hit = f"echo hit >> {log}\n" if log is not None else ""
    (root / "bin/lean").write_text(f"#!/bin/sh\n{hit}echo 'Lean (version {version}, x86_64, Release)'\n")
    (root / "bin/lean").chmod(0o755)
    (root / "lib/lean/Init.olean").write_bytes(b"init-v1")
    (root / "lib/libdummy.so").write_bytes(b"so")
    (root / "src/ignored.txt").write_text("skip")
    return root


def _setup_native_discovery_fixtures(tmp_path: Path, home: Path, version: str) -> tuple[str, Path, Path, Path]:
    _make_native_lean(home, version)
    _make_native_lean(home / ".local", version)
    wrong = _make_native_lean(tmp_path / "wrong", "4.99.0")
    shim_dir, canary = tmp_path / "shim", tmp_path / "shim-ran"
    shim_dir.mkdir()
    (shim_dir / "elan").write_text(f'#!/bin/sh\n[ "$1" != --version ] || : > {canary}\nexit 99\n')
    (shim_dir / "elan").chmod(0o755)
    os.link(shim_dir / "elan", shim_dir / "lean")
    calls = tmp_path / "calls"
    native = _make_native_lean(tmp_path / "native", version, log=calls)
    link_dir = tmp_path / "links"
    link_dir.mkdir()
    (link_dir / "lean").symlink_to(native / "bin/lean")
    bad_path = os.pathsep.join([str(shim_dir), str(home / "bin"), str(home / ".local/bin"), str(wrong / "bin")])
    return bad_path, canary, calls, link_dir


def test_lean_discovers_pinned_native_and_stages_without_scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin = _lean_pin()
    version, slug = pin.rsplit(":", 1)[-1].lstrip("v"), pin.replace("/", "--").replace(":", "---")
    pkg, node_cache = _stage_pkg(tmp_path)
    sandbox = _staged_sandbox(pkg, tmp_path)
    home = tmp_path / "home"
    monkeypatch.delenv("ELAN_HOME", raising=False)
    for k, v in (("HOME", str(home)), ("TINY_HARNESS_CACHE_DIR", str(node_cache))):
        monkeypatch.setenv(k, v)
    bad_path, canary, calls, link_dir = _setup_native_discovery_fixtures(tmp_path, home, version)
    monkeypatch.setenv("PATH", bad_path)
    assert _lean_mount(sandbox) is None and not canary.exists()
    monkeypatch.setenv("PATH", os.pathsep.join([bad_path, str(link_dir), "/usr/bin"]))
    staged = node_cache / f"elan-{slug}" / "toolchains" / slug
    assert _lean_mount(sandbox) == staged and _lean_mount(sandbox) == staged and _lean_mount(_staged_sandbox(pkg, tmp_path)) == staged and calls.read_text().splitlines() == ["hit"]
    (staged / "lib/lean/Init.olean").unlink()
    repaired = _lean_mount(_staged_sandbox(pkg, tmp_path))
    assert repaired and (repaired / "lib/lean/Init.olean").is_file()
    node_cache.symlink_to(node_cache.rename(tmp_path / "moved"), target_is_directory=True)
    assert _lean_mount(_staged_sandbox(pkg, tmp_path)) is None


def _setup_elan_stub(tmp_path: Path, pin: str) -> tuple[Path, Path, Path, Path]:
    version = pin.rsplit(":", 1)[-1].lstrip("v")
    custom, elan_bin, log, flag = _make_native_lean(tmp_path / "custom", version), tmp_path / "elan-bin", tmp_path / "elan.log", tmp_path / "installed"
    elan_bin.mkdir()
    flag.touch()
    stub = cleandoc(f"""
        #!/bin/sh
        [ -z "${{ELAN_HOME+x}}" ] || exit 97
        echo "$*" >> {log}
        if [ "$1" = "toolchain" ] && [ "$2" = "list" ]; then
            if [ -f {flag} ]; then printf 'leanprover/lean4:v4.34.0\\n{pin} (default)\\n'; else echo 'no installed toolchains'; fi
            exit 0
        fi
        if [ "$1" = "which" ] && [ "$2" = "lean" ]; then
            [ -f {flag} ] && [ "$ELAN_TOOLCHAIN" = "{pin}" ] || exit 98
            echo "{custom / "bin/lean"}"
            exit 0
        fi
        exit 99
    """)
    (elan_bin / "elan").write_text(stub + "\n")
    (elan_bin / "elan").chmod(0o755)
    incomplete = _make_native_lean(tmp_path / "incomplete", version)
    (incomplete / "lib/lean/Init.olean").unlink()
    return elan_bin, log, flag, incomplete


def _assert_elan_fallback_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sandbox: Sandbox, info: tuple[Path, str, str]) -> None:
    node_cache, pin, slug = info
    elan_bin, log, flag, incomplete = _setup_elan_stub(tmp_path, pin)
    monkeypatch.setenv("PATH", f"{incomplete}/bin:{elan_bin}:/usr/bin")
    staged = node_cache / f"elan-{slug}" / "toolchains" / slug
    assert _lean_mount(sandbox) == staged and _lean_mount(sandbox) == staged
    assert log.read_text().splitlines() == ["toolchain list", "which lean"]
    shutil.rmtree(node_cache)
    assert _lean_mount(sandbox) == staged and staged.is_dir()
    shutil.rmtree(node_cache)
    flag.unlink()
    log.unlink()
    monkeypatch.setenv("PATH", f"{elan_bin}:{elan_bin}:/usr/bin")
    assert _lean_mount(sandbox) is None and log.read_text().splitlines() == ["toolchain list"]


def test_lean_elan_fallback_validates_prefix_and_strips_empty_elan_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin = _lean_pin()
    slug = pin.replace("/", "--").replace(":", "---")
    pkg, node_cache = _stage_pkg(tmp_path)
    sandbox = _staged_sandbox(pkg, tmp_path)
    home = tmp_path / "home"
    for k, v in (("ELAN_HOME", ""), ("HOME", str(home)), ("TINY_HARNESS_CACHE_DIR", str(node_cache))):
        monkeypatch.setenv(k, v)
    bad_direct = home / ".elan/toolchains" / slug
    (bad_direct / "bin").mkdir(parents=True)
    (bad_direct / "bin/lean").write_text("#!/bin/sh\nexit 0\n")
    (bad_direct / "bin/lean").chmod(0o755)
    monkeypatch.setenv("PATH", "")
    assert _lean_mount(sandbox) is None
    (bad_direct / "lib/lean").mkdir(parents=True)
    (bad_direct / "bin/lean").chmod(0o644)
    monkeypatch.setenv("PATH", os.pathsep)
    assert _lean_mount(sandbox) is None
    shutil.rmtree(home / ".elan")
    _assert_elan_fallback_cases(tmp_path, monkeypatch, sandbox, (node_cache, pin, slug))


def _assert_staging_occupied_and_symlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slug: str, archive: Path) -> None:
    occupied_pkg, occupied_cache = _stage_pkg(tmp_path, "occupied")
    occupied = occupied_cache / f"elan-{slug}"
    occupied.mkdir(parents=True)
    (occupied / "keep").touch()
    monkeypatch.setenv("TINY_HARNESS_CACHE_DIR", str(occupied_cache))
    replacement = _lean_mount(_staged_sandbox(occupied_pkg, tmp_path))
    assert replacement is not None and replacement != occupied / "toolchains" / slug and replacement.is_relative_to(occupied_cache) and (replacement.parents[1] / "ready").is_file() and (occupied / "keep").is_file() and _lean_mount(_staged_sandbox(occupied_pkg, tmp_path)) == replacement and not list(occupied_cache.glob(f"elan-{slug}.*.*"))
    pkg5, node_cache5 = _stage_pkg(tmp_path, "pkg5")
    (node_cache5 / "archives/lean").mkdir(parents=True)
    (node_cache5 / "archives/lean" / archive.name).symlink_to(archive)
    monkeypatch.setenv("TINY_HARNESS_CACHE_DIR", str(node_cache5))
    assert _lean_mount(_staged_sandbox(pkg5, tmp_path)) is None and not (node_cache5 / f"elan-{slug}" / "ready").exists()
    pkg6, node_cache6 = _stage_pkg(tmp_path, "pkg6")
    attacker = tmp_path / "attacker"
    attacker.mkdir(mode=0o755)
    attacker.chmod(0o755)
    node_cache6.symlink_to(attacker, target_is_directory=True)
    monkeypatch.setenv("TINY_HARNESS_CACHE_DIR", str(node_cache6))
    assert _lean_mount(_staged_sandbox(pkg6, tmp_path)) is None and stat.S_IMODE(attacker.lstat().st_mode) == 0o755


def _assert_staging_corrupt_and_symlinks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, slug: str, archive: Path) -> None:
    pkg4, node_cache4 = _stage_pkg(tmp_path, "pkg4")
    bad_payload = tmp_path / "bad-payload"
    (bad_payload / "bin").mkdir(parents=True)
    (bad_payload / "bin/lean").write_text("#!/bin/sh\nexit 0\n")
    (bad_payload / "bin/lean").chmod(0o755)
    bad_archive = node_cache4 / "archives/lean" / archive.name
    bad_archive.parent.mkdir(parents=True)
    packer = 'tar -C "$1" -cf - bin | zstd -q -1 > "$2"' if archive.suffix == ".zst" else 'tar -C "$1" -cf - bin | gzip -1 > "$2"'
    subprocess.run(["bash", "-c", packer, "pack", str(bad_payload), str(bad_archive)], check=True)
    sandbox = _staged_sandbox(pkg4, tmp_path)
    monkeypatch.setenv("TINY_HARNESS_CACHE_DIR", str(node_cache4))
    assert _lean_mount(sandbox) is None and not (node_cache4 / f"elan-{slug}" / "ready").exists()
    bad_archive.unlink()
    assert _lean_mount(sandbox) == node_cache4 / f"elan-{slug}" / "toolchains" / slug
    _assert_staging_occupied_and_symlinks(tmp_path, monkeypatch, slug, archive)


def _setup_poison_and_native(tmp_path: Path, version: str) -> tuple[Path, Path, Path]:
    home, poison = tmp_path / "home", tmp_path / "poison"
    home.mkdir()
    poison.mkdir()
    for tool in ("git", "uv"):
        (poison / tool).write_text("#!/bin/sh\nexit 99\n")
        (poison / tool).chmod(0o755)
    native = _make_native_lean(tmp_path / "custom-native-dir", version)
    (native / "lib/libalias.so").symlink_to("libdummy.so")
    return home, poison, native


def test_lean_stage_script_isolation_ready_fast_path_and_archive_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin = _lean_pin()
    slug, version = pin.replace("/", "--").replace(":", "---"), pin.rsplit(":", 1)[-1].lstrip("v")
    pkg, node_cache = _stage_pkg(tmp_path, "pkg1")
    home, poison, native = _setup_poison_and_native(tmp_path, version)
    monkeypatch.delenv("ELAN_HOME", raising=False)
    for k, v in (("HOME", str(home)), ("TINY_HARNESS_CACHE_DIR", str(node_cache)), ("PATH", os.pathsep.join([str(poison), str(native / "bin"), "/usr/bin"]))):
        monkeypatch.setenv(k, v)
    staged = node_cache / f"elan-{slug}" / "toolchains" / slug
    assert _lean_mount(_staged_sandbox(pkg, tmp_path)) == staged and (staged / "lib/lean/Init.olean").read_bytes() == b"init-v1" and (staged / "lib/libalias.so").read_bytes() == b"so" and not (staged / "src/ignored.txt").exists()
    ext = "tar.zst" if shutil.which("zstd") else "tar.gz"
    archive = node_cache / "archives/lean" / f"{slug}-v1.{ext}"
    assert archive.is_file() and stat.S_IMODE(node_cache.lstat().st_mode) == 0o700
    with (node_cache / f"elan-{slug}.lock").open("r+") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        fast = subprocess.run(["bash", str(pkg / "scripts/setup-env.sh"), "--stage-lean", "/nonexistent"], capture_output=True, text=True, timeout=5)
    assert fast.returncode == 0 and fast.stdout.strip() == str(staged)
    (native / "lib/lean/Init.olean").write_bytes(b"init-changed")
    shutil.rmtree(node_cache / f"elan-{slug}")
    pkg2, _ = _stage_pkg(tmp_path, "pkg2")
    monkeypatch.setenv("PATH", "/usr/bin")
    assert (_lean_mount(_staged_sandbox(pkg2, tmp_path)) or Path()) == staged and (staged / "lib/lean/Init.olean").read_bytes() == b"init-v1"
    monkeypatch.setenv("PATH", os.pathsep.join([str(poison), str(native / "bin"), "/usr/bin"]))
    _assert_staging_corrupt_and_symlinks(tmp_path, monkeypatch, slug, archive)


def test_lean_staging_checks_expected_pin_and_respects_empty_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pkg, node_cache = _stage_pkg(tmp_path)
    pin = _lean_pin()
    slug, version = pin.replace("/", "--").replace(":", "---"), pin.rsplit(":", 1)[-1].lstrip("v")
    home = tmp_path / "home"
    native = _make_native_lean(home / ".elan/toolchains" / slug, version)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("TINY_HARNESS_CACHE_DIR", str(node_cache))
    monkeypatch.setenv("PATH", "/usr/bin")
    command = ["bash", str(pkg / "scripts/setup-env.sh"), "--stage-lean"]
    assert subprocess.run([*command, str(native), "leanprover/lean4:v99.0.0"], capture_output=True, timeout=5).returncode == 75
    assert subprocess.run([*command, "", pin], capture_output=True, timeout=5).returncode == 1
    assert not (node_cache / f"elan-{slug}").exists()
    assert subprocess.run(command, capture_output=True, timeout=5).returncode == 0


def test_lean_staging_falls_back_to_gzip_without_zstd_or_slurm(tmp_path: Path) -> None:
    pkg, node_cache = _stage_pkg(tmp_path, "gzip-pkg")
    pin = _lean_pin()
    slug, version = pin.replace("/", "--").replace(":", "---"), pin.rsplit(":", 1)[-1].lstrip("v")
    native = _make_native_lean(tmp_path / "native-gzip", version)
    clean_bin = tmp_path / "clean-bin"
    clean_bin.mkdir()
    for tool in ("bash", "chmod", "dirname", "find", "flock", "gzip", "id", "mkdir", "mktemp", "mv", "readlink", "rm", "tar", "touch"):
        target = shutil.which(tool)
        assert target is not None
        (clean_bin / tool).symlink_to(target)
    env = {"PATH": str(clean_bin), "HOME": str(tmp_path / "home"), "TINY_HARNESS_CACHE_DIR": str(node_cache)}
    result = subprocess.run([str(clean_bin / "bash"), str(pkg / "scripts/setup-env.sh"), "--stage-lean", str(native), pin], env=env, capture_output=True, text=True, check=True)
    staged = node_cache / f"elan-{slug}" / "toolchains" / slug
    assert result.stdout.strip() == str(staged)
    assert (node_cache / "archives/lean" / f"{slug}-v1.tar.gz").is_file()
    assert (staged / "lib/lean/Init.olean").read_bytes() == b"init-v1"


def test_lean_executes_hermetically_in_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pin = _lean_pin()
    slug, version = pin.replace("/", "--").replace(":", "---"), pin.rsplit(":", 1)[-1].lstrip("v")
    pkg, node_cache = _stage_pkg(tmp_path, "exec-pkg")
    home = tmp_path / "home"
    home.mkdir()
    native = _make_native_lean(tmp_path / "hermetic-lean", version)
    sandbox = _staged_sandbox(pkg, tmp_path)
    monkeypatch.delenv("ELAN_HOME", raising=False)
    for k, v in (("HOME", str(home)), ("TINY_HARNESS_CACHE_DIR", str(node_cache)), ("PATH", os.pathsep.join([str(native / "bin"), "/usr/bin"]))):
        monkeypatch.setenv(k, v)
    toolchain = _lean_mount(sandbox)
    assert toolchain == node_cache / f"elan-{slug}" / "toolchains" / slug
    with monkeypatch.context() as ctx:
        ctx.setattr(subprocess, "run", Mock(side_effect=AssertionError("hot path must not spawn subprocesses")))
        ctx.setenv("PATH", "/usr/bin")
        assert _lean_mount(sandbox) == toolchain
    code, output = sandbox(["lean", "--version"], 30)
    assert code == 0 and version in output.decode(errors="replace"), (code, output)


def test_workspace_cannot_overlay_system_mounts(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="overlaps writable workspace"):
        Sandbox(tmp_path, readonly=(tmp_path,))
    sub = tmp_path / "nested"
    sub.mkdir()
    with pytest.raises(AssertionError, match="overlaps writable workspace"):
        Sandbox(sub, readonly=(tmp_path,))
    link = tmp_path / "tmp-link"
    link.symlink_to("/tmp", target_is_directory=True)
    for path in (link, "/", "/tmp", "/opt", "/dev", "/dev/shm", "/proc", "/etc", "/usr", "/usr/local", "/bin", "/sbin", "/lib", "/lib64"):
        with pytest.raises(AssertionError, match="system mount"):
            Sandbox(Path(path))
        with pytest.raises(AssertionError, match="system mount"):
            Sandbox(tmp_path, readonly=(Path(path),))
    with TemporaryDirectory(dir="/tmp") as directory:
        assert Sandbox(Path(directory)).cwd == Path(directory).resolve()


def test_pdf_read_cannot_access_host_canary(tmp_path: Path, host_canary: Path) -> None:
    secret = uuid4().hex
    canary_pdf = host_canary.with_suffix(".pdf")
    canary_pdf.write_bytes(make_pdf([secret]))
    (tmp_path / "file-link.pdf").symlink_to(canary_pdf)
    (tmp_path / "dir-link").symlink_to(canary_pdf.parent, target_is_directory=True)
    for path in (str(canary_pdf), f"../{canary_pdf.parent.name}/{canary_pdf.name}", "file-link.pdf", f"dir-link/{canary_pdf.name}"):
        for render in (False, True):
            with pytest.raises(AssertionError) as error:
                Read(path, render=render, sandbox=Sandbox(tmp_path), model=VisionModel())
            assert secret not in str(error.value)


def _setup_locked_tree(work: Path, outside: Path, outside_file: Path) -> Path:
    nested = work / "locked/inner"
    nested.mkdir(parents=True)
    locked_file = nested / "file.txt"
    locked_file.write_text("x")
    (work / "escape").symlink_to(outside)
    (nested / "nested_escape").symlink_to(outside)
    (nested / "file_escape").symlink_to(outside_file)
    (nested.parent / "broken").symlink_to("/nonexistent")
    locked_file.chmod(0o000)
    nested.chmod(0o000)
    nested.parent.chmod(0o000)
    return nested


def test_restore_permissions_unlocks_nested_dirs_without_following_symlinks(tmp_path: Path, host_canary: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    outside = host_canary.parent / "outside"
    outside.mkdir()
    outside_file = outside / "secret"
    outside_file.write_text("keep")
    outside_file.chmod(0o400)
    outside.chmod(0o500)
    sandbox = Sandbox(work)
    try:
        nested = _setup_locked_tree(work, outside, outside_file)
        assert sandbox(["chmod", "000", "."], 5, restore_permissions=True) == (0, b"")
        assert stat.S_IMODE(work.stat().st_mode) == 0o700 and stat.S_IMODE(nested.parent.stat().st_mode) == 0o700 and stat.S_IMODE(nested.stat().st_mode) == 0o700
        assert stat.S_IMODE(outside.stat().st_mode) == 0o500 and stat.S_IMODE(outside_file.stat().st_mode) == 0o400
        shutil.rmtree(work / "locked")
        assert not (work / "locked").exists()
        shutil.rmtree(work)
        sandbox.deadline = 0
        assert sandbox(["true"], 5, restore_permissions=True) == (None, b"")
    finally:
        outside.chmod(0o700)
        outside_file.chmod(0o600)


def test_temporary_cleanup_on_exception() -> None:
    sandbox = Sandbox(temporary=True)
    root = sandbox.cwd
    with pytest.raises(AssertionError, match="abort"), sandbox:
        fd = os.open(root, os.O_DIRECTORY)
        try:
            for _ in range(270):
                name = "nested-directory"
                os.mkdir(name, dir_fd=fd)
                child = os.open(name, os.O_DIRECTORY, dir_fd=fd)
                os.fchmod(fd, 0)
                os.close(fd)
                fd = child
        finally:
            os.close(fd)
        assert False, "abort"
    assert not root.exists()


def _assert_freed_sandbox_rejected(first: Sandbox, old: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    old.mkdir()
    (old / "keep").write_text("x")
    with pytest.raises(AssertionError, match="sandbox has been freed"), first:
        pytest.fail("freed sandbox re-entered its context")
    monkeypatch.setattr(first, "_launch", lambda *_args, **_kwargs: pytest.fail("freed sandbox launched a command"))
    with pytest.raises(AssertionError, match="sandbox has been freed"):
        first(["true"], 1)
    assert (old / "keep").read_text() == "x"


def test_temporary_is_fresh_owned_and_scoped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    parent, mount = tmp_path / "parent", tmp_path / "mount"
    parent.mkdir()
    mount.mkdir()
    default = Sandbox(temporary=True)
    with default as workspace:
        assert workspace is default and workspace.cwd.is_dir() and workspace.cwd.parent == Path(gettempdir()).resolve()
    assert not default.cwd.exists()
    with Sandbox(parent, temporary=True, prefix="../x/y-") as second:
        with Sandbox(parent, temporary=True, prefix="../x/y-", readonly=(mount,)) as first:
            assert first.cwd != second.cwd
            for box in (first, second):
                assert box.cwd.parent == parent.resolve() and box.cwd.name.startswith(".._x_y-") and stat.S_IMODE(box.cwd.stat().st_mode) == 0o700
            assert first.readonly == (mount.resolve(),) and second.readonly == ()
            old = first.cwd
        assert not old.exists() and second.cwd.is_dir()
        _assert_freed_sandbox_rejected(first, old, monkeypatch)
    assert not second.cwd.exists()


def test_temporary_setup_failure_leaves_nothing(tmp_path: Path) -> None:
    for readonly, message in (((tmp_path,), "overlaps writable workspace"), ((Path("/etc"),), "system mount")):
        with pytest.raises(AssertionError, match=message):
            Sandbox(tmp_path, temporary=True, readonly=readonly)
        assert list(tmp_path.iterdir()) == []
    with pytest.raises(FileNotFoundError):
        Sandbox(tmp_path / "missing", temporary=True)
    with pytest.raises(AssertionError, match="needs a path"):
        Sandbox()
    with pytest.raises(AssertionError, match="takes no prefix"):
        Sandbox(tmp_path, prefix="x-")
    assert list(tmp_path.iterdir()) == []
    borrowed = Sandbox(cwd=tmp_path)
    for _ in range(2):
        with borrowed as workspace:
            assert workspace is borrowed
            assert workspace.cwd == tmp_path.resolve()
        assert tmp_path.is_dir()
