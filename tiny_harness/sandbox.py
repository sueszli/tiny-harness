import errno
import importlib.metadata
import json
import math
import os
import re
import resource
import shutil
import signal
import stat
import subprocess
import sys
import sysconfig
import time
from contextlib import nullcontext, suppress
from functools import cache
from inspect import cleandoc
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from typing import IO, ClassVar, Final, Self, overload

import pyseccomp


class Sandbox:
    NOTICE: Final[str] = "Modified for standalone packaging and Lean toolchain staging."
    _lean_cache: ClassVar[dict[tuple[Path, tuple[str, ...], Path], Path]] = {}
    _bwrap_args = cleandoc("""
        /usr/bin/bwrap --unshare-all --unshare-user --disable-userns --die-with-parent --cap-drop ALL --hostname sandbox
        --ro-bind /usr /usr --tmpfs /usr/local
        --symlink usr/bin /bin --symlink usr/sbin /sbin --symlink usr/lib /lib --symlink usr/lib64 /lib64
        --proc /proc --ro-bind /dev/null /proc/keys --dev /dev --size 1073741824 --tmpfs /dev/shm
        --size 1073741824 --tmpfs /tmp
    """).split()

    @staticmethod
    def _seccomp(rules: IO[bytes]) -> None:
        policy = pyseccomp.SyscallFilter(pyseccomp.ALLOW)
        for arch in (pyseccomp.Arch.X86, pyseccomp.Arch.X32):
            policy.add_arch(arch)
        for name in ("keyctl", "add_key", "request_key"):
            policy.add_rule(pyseccomp.ERRNO(errno.EPERM), name)
        policy.export_bpf(rules)
        rules.seek(0)

    @staticmethod
    @cache
    def _lean_pin(toolchain_file: Path) -> str:
        return toolchain_file.read_text().strip()

    @staticmethod
    def _lean_prefix(prefix: Path, home: Path) -> Path | None:
        try:
            resolved, home_dir = prefix.resolve(), home.resolve()
        except OSError:
            return None
        if home_dir.is_relative_to(resolved) or resolved in {Path("/usr"), Path("/usr/local"), Path("/opt"), Path("/tmp"), Path("/var"), home_dir / ".local"}:
            return None
        binary = resolved / "bin/lean"
        if not (binary.is_file() and os.access(binary, os.X_OK) and (resolved / "lib/lean/Init.olean").is_file()):
            return None
        elan = binary.parent / "elan"
        with suppress(OSError):
            if elan.is_file() and os.path.samefile(binary, elan):
                return None
        return resolved

    @staticmethod
    def _native_lean(pin: str, path_env: str, home: Path) -> Path | None:
        expected = pin.rsplit(":", 1)[-1].removeprefix("v")
        seen: set[Path] = set()
        for entry in filter(None, path_env.split(os.pathsep)):
            candidate = Path(entry) / "lean"
            if not (candidate.is_file() and os.access(candidate, os.X_OK)):
                continue
            with suppress(OSError, subprocess.SubprocessError):
                resolved = candidate.resolve()
                if resolved in seen or resolved.name != "lean" or resolved.parent.name != "bin":
                    continue
                seen.add(resolved)
                prefix = Sandbox._lean_prefix(resolved.parent.parent, home)
                if prefix is None:
                    continue
                result = subprocess.run([str(resolved), "--version"], capture_output=True, text=True, timeout=10, check=False)
                match = re.search(r"\bversion\s+([^,\s)]+)", result.stdout)
                if result.returncode == 0 and match and match[1] == expected:
                    return prefix
        return None

    @staticmethod
    def _elan_lean(pin: str, slug: str, path_env: str, home: Path) -> Path | None:
        if prefix := Sandbox._lean_prefix(home / ".elan/toolchains" / slug, home):
            return prefix
        elan = shutil.which("elan", path=path_env) or str(home / ".elan/bin/elan")
        if not (Path(elan).is_file() and os.access(elan, os.X_OK)):
            return None
        env = {k: v for k, v in os.environ.items() if k != "ELAN_HOME"}
        try:
            listed = subprocess.run([elan, "toolchain", "list"], capture_output=True, text=True, timeout=10, check=False, env=env)
            if listed.returncode != 0 or not any(line.split()[0] == pin for line in listed.stdout.splitlines() if line.strip()):
                return None
            which = subprocess.run([elan, "which", "lean"], capture_output=True, text=True, timeout=10, check=False, env={**env, "ELAN_TOOLCHAIN": pin})
        except (OSError, subprocess.SubprocessError):
            return None
        if which.returncode != 0 or not which.stdout.strip():
            return None
        with suppress(OSError):
            resolved = Path(which.stdout.strip()).resolve()
            if resolved.name == "lean" and resolved.parent.name == "bin":
                return Sandbox._lean_prefix(resolved.parent.parent, home)
        return None

    @staticmethod
    def _stage_lean_from_src(command: list[str], pin: str, slug: str, home: Path) -> subprocess.CompletedProcess[str] | None:
        path = os.pathsep.join(p for p in os.get_exec_path() if os.path.isabs(p))
        src = Sandbox._native_lean(pin, path, home) or Sandbox._elan_lean(pin, slug, path, home)
        if src is None:
            return None
        return subprocess.run([*command, str(src), pin], capture_output=True, text=True, check=False)

    @staticmethod
    def _stage_lean(stager: tuple[str, ...], pin: str, slug: str, home: Path) -> Path | None:
        command = ["timeout", "240", *stager]
        try:
            first = subprocess.run([*command, "", pin], capture_output=True, text=True, check=False)
            result: subprocess.CompletedProcess[str] | None = Sandbox._stage_lean_from_src(command, pin, slug, home) if first.returncode == 1 else first
        except (OSError, subprocess.SubprocessError):
            return None
        if result is None or result.returncode != 0 or not result.stdout.strip():
            return None
        return Sandbox._lean_prefix(Path(result.stdout.strip()), home)

    @staticmethod
    def _lean_ready(prefix: Path) -> bool:
        root = prefix.parents[2]
        with suppress(OSError):
            for directory in (root, prefix.parents[1], prefix.parent, prefix):
                info = directory.lstat()
                if info.st_uid != os.getuid() or not stat.S_ISDIR(info.st_mode) or (directory == root and info.st_mode & 0o077):
                    return False
            return stat.S_ISREG((prefix.parents[1] / "ready").lstat().st_mode) and (prefix / "bin/lean").is_file() and os.access(prefix / "bin/lean", os.X_OK) and (prefix / "lib/lean/Init.olean").is_file()
        return False

    def _lean_toolchain(self) -> Path | None:
        pin = Sandbox._lean_pin(self._lean_toolchain_file)
        if not pin:
            return None
        slug = pin.replace("/", "--").replace(":", "---")
        if elan_home := os.environ.get("ELAN_HOME"):
            toolchain = Path(elan_home) / "toolchains" / slug
            return toolchain if (toolchain / "bin/lean").is_file() else None
        home = Path.home()
        key = self._lean_toolchain_file, self._lean_stager, home
        if (cached := Sandbox._lean_cache.get(key)) and Sandbox._lean_ready(cached):
            return cached
        if staged := Sandbox._stage_lean(self._lean_stager, pin, slug, home):
            Sandbox._lean_cache[key] = staged
        return staged

    @staticmethod
    def _find_uv() -> Path | None:
        candidates = [Path(found) for found in (shutil.which("uv"),) if found] + [Path.home() / ".local/bin/uv"]
        for candidate in candidates:
            with suppress(OSError):
                resolved = candidate.resolve(strict=True)
                if resolved.is_file() and os.access(resolved, os.X_OK):
                    return resolved
        return None

    def _bwrap(self, status: IO[str], rules: IO[bytes]) -> list[str]:
        Sandbox._seccomp(rules)
        limits = []
        for name, requested in (("as", 32 << 30), ("nofile", 1024), ("core", 0), ("fsize", 64 << 20)):
            _, hard = resource.getrlimit(getattr(resource, f"RLIMIT_{name.upper()}"))
            limits.append(f"--{name}={requested if hard == resource.RLIM_INFINITY else min(requested, hard)}")
        opts = ["/usr/bin/prlimit", *limits, "--", *Sandbox._bwrap_args, "--json-status-fd", str(status.fileno()), "--seccomp", str(rules.fileno())]
        for name in ("ld.so.cache", "ld.so.conf", "ld.so.conf.d", "alternatives", "localtime", "passwd", "group"):
            opts.extend(["--ro-bind-try", f"/etc/{name}", f"/etc/{name}"])
        toolchain = self._lean_toolchain()
        if toolchain is not None:
            opts.extend(["--ro-bind-try", str(toolchain), "/opt/lean"])
        if self._uv:
            uv_bin = Sandbox._find_uv()
            assert uv_bin is not None, "uv executable unavailable"
            opts.extend(["--ro-bind", str(uv_bin), "/opt/uv/bin/uv"])
        for path in self.readonly:
            opts.extend(["--ro-bind", str(path), str(path)])
        workspace = str(self.cwd)
        return [*opts, "--dir", workspace, "--remount-ro", "/usr/local", "--remount-ro", "/dev", "--bind", workspace, workspace, "--remount-ro", "/", "--chdir", workspace, "--"]

    @staticmethod
    def _teardown(proc: subprocess.Popen[bytes], status: IO[str]) -> int | None:
        if proc.returncode is None:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        status.seek(0)
        started = json.loads(status.readline() or "{}")
        if not started:
            return None
        deadline = time.monotonic() + 10
        with suppress(FileNotFoundError, PermissionError, ProcessLookupError):
            while os.readlink(f"/proc/{started['child-pid']}/ns/pid") == f"pid:[{started['pid-namespace']}]":
                assert time.monotonic() < deadline, "sandbox teardown did not finish"
                time.sleep(0.01)
        return json.loads(status.readline() or "{}").get("exit-code")

    @staticmethod
    def _mount(path: Path) -> Path:
        path = path.resolve(strict=True)
        assert str(path) not in ("/", "/tmp", "/opt") and not any(path.is_relative_to(p) for p in ("/dev", "/proc", "/etc", "/usr", "/bin", "/sbin", "/lib", "/lib64", "/opt/lean", "/opt/uv")), f"workspace overlays a system mount: {path}"
        return path

    def _execute(self, argv: list[str], timeout: float, keep: int = 1 << 17, *, stdin: bytes | None = None, stdout_only: bool = False) -> tuple[int | None, bytes]:
        assert not self._freed, "sandbox has been freed"
        assert timeout > 0 and keep >= 0
        assert all("\0" not in arg and len(arg.encode()) < 1 << 17 for arg in argv), "an argument has a NUL byte or is over 128 KiB"
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            return None, b""
        try:
            return self._launch(argv, min(timeout, remaining), keep, stdin=stdin, stdout_only=stdout_only)
        except AssertionError as error:
            self.fatal_error = str(error)
            assert False, self.fatal_error

    @staticmethod
    def _read_bounded_output(out: IO[bytes], keep: int) -> bytes:
        size = out.seek(0, os.SEEK_END)
        out.seek(0)
        output = out.read(keep + 1)
        if size <= keep:
            return output
        kept = max(keep - len(f"\n[{size} bytes cut, filter long command output]\n"), 0)
        out.seek(size - (kept - kept // 2))
        return output[: kept // 2] + f"\n[{size - kept} bytes cut, filter long command output]\n".encode() + out.read()

    def _launch(self, argv: list[str], timeout: float, keep: int = 1 << 17, *, stdin: bytes | None = None, stdout_only: bool = False) -> tuple[int | None, bytes]:
        pipe = subprocess.PIPE if stdin is not None else subprocess.DEVNULL
        path_env = "/usr/bin:/opt/lean/bin:/opt/uv/bin" if self._uv else "/usr/bin:/opt/lean/bin"
        env = {"HOME": "/tmp", "TMPDIR": "/tmp", "LANG": "C.UTF-8", "TERM": "dumb", "USER": "agent", "LOGNAME": "agent", "CUDA_VISIBLE_DEVICES": "", "PATH": path_env}
        with TemporaryFile() as out, TemporaryFile() if stdout_only else nullcontext(out) as err, TemporaryFile(mode="w+") as status, TemporaryFile() as rules, subprocess.Popen(self._bwrap(status, rules) + argv, stdin=pipe, stdout=out, stderr=err, pass_fds=(status.fileno(), rules.fileno()), start_new_session=True, env=env) as proc:
            timed_out = False
            try:
                proc.communicate(stdin, timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                code = Sandbox._teardown(proc, status)
            if code is None and not timed_out:
                err.seek(0)
                assert False, f"sandbox failed to start: {err.read(min(keep, 4096)).decode(errors='replace')}"
            output = Sandbox._read_bounded_output(out, keep)
        return (None, output) if timed_out else (code, output)

    def _read_bytes(self, path: str, *, max_bytes: int = 10 << 20) -> bytes:
        assert 0 < max_bytes < 64 << 20
        code, output = self._execute(["head", "-c", str(max_bytes + 1), "--", str(self.cwd / path)], 30, keep=max_bytes + 1)
        assert code != 153, f"{path} exceeds the sandbox file size limit"
        assert code == 0, output.decode(errors="replace").strip() if code is not None else f"reading {path} timed out"
        assert len(output) <= max_bytes, f"{path} is larger than {max_bytes} bytes"
        return output

    def _read(self, path: str) -> str:
        try:
            return self._read_bytes(path).decode().replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError:
            assert False, f"{path} is not UTF-8"

    def _write(self, path: str, content: str) -> None:
        target = Path(path)
        script = '[[ $(realpath -m -- "$2") == "${PWD%/}/"* ]] || { echo outside the workspace >&2; exit 1; }; mkdir -p -- "$1" && cat > "$2"'
        code, output = self._execute(["bash", "-c", script, "bash", str(target.parent), str(target)], 30, stdin=content.encode())
        assert code == 0, f"write failed: {path}: {output.decode(errors='replace').strip() or ('timed out' if code is None else code)}"

    def _restore_permissions(self) -> None:
        assert not self._freed, "sandbox has been freed"
        with suppress(FileNotFoundError):
            if not stat.S_ISDIR(self.cwd.lstat().st_mode):
                return
            self.cwd.chmod(0o700)
            for _, dirs, _, fd in os.fwalk(self.cwd):
                for name in dirs:
                    if stat.S_ISDIR(os.lstat(name, dir_fd=fd).st_mode):
                        os.chmod(name, 0o700, dir_fd=fd)

    @staticmethod
    def _prepare_workspace(cwd: str | Path | dict[str, str] | None, temporary: bool, prefix: str | None) -> tuple[TemporaryDirectory[str] | None, Path, dict[str, str]]:
        files = cwd if isinstance(cwd, dict) else {}
        if isinstance(cwd, dict):
            cwd, temporary = None, True
        if temporary:
            owned = TemporaryDirectory(prefix=None if prefix is None else re.sub(r"[^\w.-]", "_", prefix), dir=cwd)
            return owned, Path(owned.name), files
        assert cwd is not None and prefix is None, "a borrowed workspace needs a path and takes no prefix"
        return None, Path(cwd), files

    @staticmethod
    def _has_resources(root: Path) -> bool:
        return (root / "lean-toolchain").is_file() and (root / "scripts/setup-env.sh").is_file()

    @staticmethod
    def resource_root() -> Path:
        source = Path(__file__).resolve().parents[1]
        for candidate in (source, source / "share/tiny-harness", Path(sysconfig.get_path("data")) / "share/tiny-harness", Path(sys.prefix) / "share/tiny-harness"):
            if Sandbox._has_resources(candidate):
                return candidate
        with suppress(importlib.metadata.PackageNotFoundError):
            for entry in importlib.metadata.distribution("tiny-harness").files or ():
                if entry.parts[-2:] == ("tiny-harness", "lean-toolchain") and Sandbox._has_resources(found := Path(str(entry.locate())).resolve().parent):
                    return found
        return source

    def record_fatal(self, error: str) -> None:
        self.fatal_error = error

    @overload
    def __call__(self, target: list[str], /, timeout: float, keep: int = 1 << 17, *, stdin: bytes | None = None, stdout_only: bool = False, restore_permissions: bool = False) -> tuple[int | None, bytes]: ...

    @overload
    def __call__(self, target: str, /) -> str: ...

    @overload
    def __call__(self, target: str, /, *, max_bytes: int) -> bytes: ...

    @overload
    def __call__(self, target: str, /, *, content: str) -> None: ...

    def __call__(self, target: list[str] | str, /, timeout: float | None = None, keep: int = 1 << 17, *, stdin: bytes | None = None, stdout_only: bool = False, restore_permissions: bool = False, max_bytes: int | None = None, content: str | None = None) -> tuple[int | None, bytes] | str | bytes | None:
        if isinstance(target, str):
            assert timeout is None and keep == 1 << 17 and stdin is None and not stdout_only and not restore_permissions, "command options require an argument list"
            if content is not None:
                assert max_bytes is None, "a write takes content without a byte limit"
                self._write(target, content)
                return None
            if max_bytes is not None:
                return self._read_bytes(target, max_bytes=max_bytes)
            return self._read(target)
        assert timeout is not None and max_bytes is None and content is None, "a command takes a timeout and no file options"
        result = self._execute(target, timeout, keep, stdin=stdin, stdout_only=stdout_only)
        if restore_permissions:
            self._restore_permissions()
        return result

    def __enter__(self) -> Self:
        assert not self._freed, "sandbox has been freed"
        return self

    def __exit__(self, *_: object) -> None:
        owned = self._owned
        if owned is None:
            return
        self._owned = None
        with suppress(OSError):
            self._restore_permissions()
        owned.cleanup()
        self._freed = True

    def __init__(self, cwd: str | Path | dict[str, str] | None = None, *, temporary: bool = False, prefix: str | None = None, readonly: tuple[Path, ...] = (), timeout: float = math.inf, lean_toolchain: str | Path | None = None, lean_stager: tuple[str, ...] | None = None, uv: bool = False) -> None:
        assert type(uv) is bool, "uv must be a bool"
        self.deadline = time.monotonic() + timeout
        self.fatal_error: str | None = None
        self._freed = False
        self._uv = uv
        resources = Sandbox.resource_root()
        self._lean_toolchain_file = (resources / "lean-toolchain" if lean_toolchain is None else Path(lean_toolchain)).resolve()
        self._lean_stager = ("bash", str(resources / "scripts/setup-env.sh"), "--stage-lean") if lean_stager is None else tuple(lean_stager)
        assert self._lean_stager and all(isinstance(arg, str) and arg for arg in self._lean_stager), "lean_stager must be a non-empty command"
        self.readonly = tuple(map(Sandbox._mount, readonly))
        owned, workspace, files = Sandbox._prepare_workspace(cwd, temporary, prefix)
        self._owned: TemporaryDirectory[str] | None = owned
        ready = False
        try:
            self.cwd = Sandbox._mount(workspace)
            assert self.cwd.is_dir(), f"expected a workspace directory: {self.cwd}"
            assert not any(mount.is_relative_to(self.cwd) or self.cwd.is_relative_to(mount) for mount in self.readonly), "read-only input overlaps writable workspace"
            for path, content in files.items():
                self(path, content=content)
            ready = True
        finally:
            if not ready and self._owned is not None:
                self._owned.cleanup()
                self._owned = None
