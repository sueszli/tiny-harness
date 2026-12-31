import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from contextlib import suppress
from inspect import cleandoc
from pathlib import Path

import pytest


def stage_precommit(tmp_path: Path, uv_pytest: str, lint_fail: str = "") -> tuple[Path, Path, dict[str, str]]:
    work, state, bin_dir = tmp_path / "work", tmp_path / "state", tmp_path / "bin"
    for directory in (work / "scripts", work / "tests", state, bin_dir):
        directory.mkdir(parents=True)
    repo = Path(__file__).resolve().parents[1]
    for rel in ("scripts/precommit.sh", "pyproject.toml"):
        shutil.copy(repo / rel, work / rel)
    (work / "scripts/precommit.sh").chmod(0o755)
    tool, code = (lint_fail.split(":", 1) + ["1"])[:2]
    lines = ["#!/usr/bin/env bash", "set -eu", 'case "$1 ${2:-} ${3:-}" in', f'    "lock --check "*) echo "uv $*" >> "$STATE/lint.log"; [[ "{tool}" != "lock" ]] || exit {code} ;;', f'    "run --frozen pytest") shift 3; {uv_pytest.replace(chr(10), "; ")} ;;', f'    "run --frozen "*) echo "uv $*" >> "$STATE/lint.log"; [[ "{tool}" != "$3" && "{tool}" != "$3-${{4:-}}" ]] || exit {code} ;;', f'    "run pytest"*) shift 2; {uv_pytest.replace(chr(10), "; ")} ;;', '    *) echo "unexpected uv args: $*" >&2; exit 99 ;;', "esac"]
    (bin_dir / "uv").write_text("\n".join(lines) + "\n")
    (bin_dir / "uv").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in {"SLURM_JOB_ID", "SLURM_CPUS_PER_TASK", "OMP_NUM_THREADS"} and not k.startswith("PYTEST_")}
    env |= {"PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state)}
    return work, state, env


def run_precommit(tmp_path: Path, uv_pytest: str = 'printf "%s|%s\\n" "${OMP_NUM_THREADS:-}" "$*" >> "$STATE/pytest.log"', lint_fail: str = "", **env_overrides: str) -> tuple[subprocess.CompletedProcess[str], Path]:
    work, state, env = stage_precommit(tmp_path, uv_pytest, lint_fail)
    env |= env_overrides
    return subprocess.run([work / "scripts/precommit.sh", "--checks"], cwd=work, env=env, capture_output=True, text=True), state


def stage_prek_repo(tmp_path: Path) -> tuple[Path, Path, Path, dict[str, str]]:
    venv_bin, shfmt_bin = Path(sys.executable).parent, shutil.which("shfmt")
    prek = venv_bin / "prek"
    assert prek.is_file() and shfmt_bin is not None
    work, bin_dir, push_log = tmp_path / "repo", tmp_path / "bin", tmp_path / "push.log"
    for directory in (work / "scripts", bin_dir):
        directory.mkdir(parents=True)
    shutil.copy(Path(__file__).resolve().parents[1] / "pyproject.toml", work / "pyproject.toml")
    (bin_dir / "uv").write_text(f'#!/usr/bin/env bash\nset -eu\nif [[ $1 == run && $2 == --frozen ]]; then shift 2; tool=$1; shift; exec "{venv_bin}/$tool" "$@"; fi\nexit 0\n')
    (bin_dir / "uv").chmod(0o755)
    (bin_dir / "shfmt").symlink_to(shfmt_bin)
    stub = work / "scripts/precommit.sh"
    stub.write_text(f'#!/usr/bin/env bash\nprintf "%s|%s\\n" "${{GIT_DIR-<unset>}}" "$*" >>"{push_log}"\nexit "${{PUSH_RC:-0}}"\n')
    stub.chmod(0o755)
    path = os.pathsep.join([str(bin_dir)] + [p for p in os.environ["PATH"].split(os.pathsep) if Path(p).resolve() != venv_bin.resolve()])
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")} | {"PATH": path, "GIT_CONFIG_GLOBAL": os.devnull, "PREK_HOME": str(tmp_path / "prek-home")}
    for cmd in (["git", "init", "-q"], ["git", "config", "user.email", "t@e"], ["git", "config", "user.name", "T"], [str(prek), "install"]):
        subprocess.run(cmd, cwd=work, env=env, check=True)
    return work, prek, push_log, env


def test_prek_commit_and_prepush(tmp_path: Path) -> None:
    work, _, push_log, env = stage_prek_repo(tmp_path)
    run = lambda *args, extra=None: subprocess.run(args, cwd=work, env=env | (extra or {}), capture_output=True, text=True)
    assert all(os.access(work / ".git/hooks" / h, os.X_OK) for h in ("pre-commit", "pre-push"))
    (work / "ok.py").write_text("import os\n\n\ndef f(x: int) -> int:\n    return x + len(os.sep)\n")
    (work / "ok.sh").write_text("#!/usr/bin/env bash\necho ok\n")
    assert run("git", "add", "pyproject.toml", "ok.py", "ok.sh", "scripts/precommit.sh").returncode == 0
    assert run("git", "commit", "-m", "good").returncode == 0
    (work / "bad.py").write_text("# comment\ndef g() -> int:\n    return 1\n")
    assert run("git", "add", "bad.py").returncode == 0 and run("git", "commit", "-m", "bad").returncode != 0
    run("git", "reset", "-q", "HEAD", "bad.py")
    (work / "bad.py").unlink()
    (work / "ok.py").write_text("import os\n\n\ndef f(x: int) -> int:\n    return x + len(os.sep) + 1\n")
    assert run("git", "add", "ok.py").returncode == 0
    (work / "ok.py").write_text("import os\n\n\ndef f(x: int) -> int:\n    return x + len(os.sep) + 1\n\n\ndef unstaged() -> int:\n    return 2\n")
    assert run("git", "commit", "-m", "partial").returncode == 0 and "def unstaged()" in (work / "ok.py").read_text()
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "-q", str(remote)], env=env, check=True)
    assert run("git", "remote", "add", "origin", str(remote)).returncode == 0
    assert run("git", "push", "-u", "origin", "HEAD").returncode == 0 and push_log.read_text().splitlines() == ["<unset>|"]
    assert run("git", "commit", "--allow-empty", "--no-verify", "-m", "p2").returncode == 0
    assert run("git", "push", "origin", "HEAD", extra={"PUSH_RC": "1"}).returncode != 0


def test_prek_readonly_and_fix_group(tmp_path: Path) -> None:
    work, prek, push_log, env = stage_prek_repo(tmp_path)
    run = lambda *args: subprocess.run(args, cwd=work, env=env, capture_output=True, text=True)
    unsorted = "import sys\nimport os\n\n\ndef f(x: int) -> int:\n    return x + len(os.sep) + len(sys.argv)\n"
    (work / "ok.py").write_text(unsorted)
    assert run("git", "add", "pyproject.toml", "ok.py").returncode == 0
    assert run("git", "commit", "--no-verify", "-m", "init").returncode == 0
    assert run(str(prek), "run", "--all-files").returncode != 0 and (work / "ok.py").read_text() == unsorted and not push_log.exists()
    nested = "import sys\nimport os\n\n\ndef outer() -> int:\n    def inner() -> int:\n        return len(os.sep) + len(sys.argv)\n    return inner()\n"
    (work / "ok.py").write_text(nested)
    assert run("git", "add", "ok.py").returncode == 0
    assert run(str(prek), "run", "--group", "fix").returncode != 0
    text = (work / "ok.py").read_text()
    assert text.startswith("import os\nimport sys\n") and "    def inner() -> int:\n        return" in text


def test_prek_llms_exemptions(tmp_path: Path) -> None:
    work, prek, _, env = stage_prek_repo(tmp_path)
    run = lambda *args: subprocess.run(args, cwd=work, env=env, capture_output=True, text=True)
    ok_src = "class Client:\n    n = 1\n    def _step(self) -> int:\n        return self.n\n    async def run(self) -> int:\n        return self._step()\n    @classmethod\n    def make(cls) -> int:\n        return cls.n\n    @property\n    def val(self) -> int:\n        return self.n\n"
    ok_paths = ("tiny_harness/llms/client.py", "tiny_harness/llms/nested/sub.py")
    for rel in ok_paths:
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text(ok_src)
    assert run("git", "add", "pyproject.toml", *ok_paths).returncode == 0
    assert run(str(prek), "run", "--all-files").returncode == 0
    assert run(str(prek), "run", "--files", *ok_paths).returncode == 0
    outside = ("tiny_harness/other.py", "tiny_harness/llms_extra/a.py", "tiny_harness/other/llms/a.py", "other/tiny_harness/llms/a.py")
    for rel in outside:
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text(ok_src)
    bad = "tiny_harness/llms/bad.py"
    (work / bad).write_text("# comment\nX = 1\nclass Bad:\n    def pub(self) -> int:\n        return X\n    def _priv(self) -> int:\n        return 2\n")
    assert run("git", "add", *outside, bad).returncode == 0
    res = run(str(prek), "run", "--all-files")
    lines = [line.strip() for line in (res.stdout + res.stderr).splitlines()]
    assert res.returncode != 0
    assert all(any(line.startswith(f"{p}:") and f"error[{rule}]" in line for line in lines) for p in outside for rule in ("missing-new", "non-static-method"))
    assert all(any(line.startswith(f"{bad}:") and f"error[{rule}]" in line for line in lines) for rule in ("class-method-order", "no-comment", "no-module-global"))
    assert not any(line.startswith("tiny_harness/llms/") and ("error[missing-new]" in line or "error[non-static-method]" in line) for line in lines)


def test_prek_llms_receiver_assignment(tmp_path: Path) -> None:
    work, prek, _, env = stage_prek_repo(tmp_path)
    run = lambda *args: subprocess.run(args, cwd=work, env=env, capture_output=True, text=True)
    ok_src = "from typing import override\n\n\nclass Base:\n    def close(self) -> None:\n        self.closed = True\nclass Client(Base):\n    def __init_subclass__(cls, *, abstract: bool = False) -> None:\n        cls.name = cls.__name__.lower()\n    def __init__(self, x: int) -> None:\n        self.x = x\n        self.y: int = x\n    @classmethod\n    def configure(cls, v: int) -> None:\n        cls.timeout = v\n    @override\n    def close(self) -> None:\n        if not self.closed:\n            self.closed = True\n"
    ok_paths = ("tiny_harness/llms/ok.py", "tiny_harness/llms/nested/ok.py")
    for rel in ok_paths:
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text(ok_src)
    assert run("git", "add", "pyproject.toml", *ok_paths).returncode == 0 and run(str(prek), "run", "--files", *ok_paths).returncode == 0 and run(str(prek), "run", "--all-files").returncode == 0 and run("git", "commit", "-m", "ok").returncode == 0
    files = {"tiny_harness/llms/bad.py": 'from typing import Any\n\n\nclass Bad:\n    @staticmethod\n    def s(self: Any) -> None:\n        self.x = 1\n    def f(self, other: Any, cls: Any) -> None:\n        other.x = 1\n        cls.x = 1\n        self.a.b = 1\n        self.items[0] = 1\n        self.items.append(1)\n        self.x += 1\n        del self.x\n        setattr(self, "x", 1)\n    def g(cls) -> None:\n        cls.x = 1\n    def h(self) -> None:\n        alias = self\n        alias.x = 1\n    def n(self) -> None:\n        def inner() -> None: self.x = 1\ndef top(self: Any) -> None:\n    self.x = 1\n', "tiny_harness/other.py": 'class Out:\n    def __new__(cls) -> "Out":\n        cls.x = 1\n        return object.__new__(cls)\ndef local() -> None:\n    class Local:\n        def __new__(cls) -> "Local":\n            return object.__new__(cls)\n        def ok(self) -> None:\n            self = object()\n            self.x = 1\n        def bad(self) -> None:\n            self.x = 1\n', "tiny_harness/llms_extra/a.py": 'class Extra:\n    def __new__(cls) -> "Extra":\n        cls.x = 1\n        return object.__new__(cls)\n'}
    for rel, src in files.items():
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text(src)
    assert run("git", "add", *files).returncode == 0
    expected = [(f"tiny_harness/llms/bad.py:{n}:", "error[no-input-mutation]") for n in (7, 9, 10, 11, 12, 13, 14, 15, 16, 18, 23, 25)] + [("tiny_harness/llms/bad.py:21:", "error[no-input-mutation-alias]"), ("tiny_harness/other.py:3:", "error[no-receiver-mutation]"), ("tiny_harness/other.py:13:", "error[no-receiver-mutation]"), ("tiny_harness/llms_extra/a.py:3:", "error[no-receiver-mutation]")]
    for cmd in (("git", "commit", "-m", "bad"), (str(prek), "run", "--all-files")):
        res = run(*cmd)
        lines = [line.strip() for line in (res.stdout + res.stderr).splitlines()]
        assert res.returncode != 0 and all(any(line.startswith(p) and e in line for line in lines) for p, e in expected) and not any(line.startswith("tiny_harness/other.py:11:") for line in lines)


def test_prek_init_subclass_hook(tmp_path: Path) -> None:
    work, prek, _, env = stage_prek_repo(tmp_path)
    run = lambda *args: subprocess.run(args, cwd=work, env=env, capture_output=True, text=True)
    ok_src = 'class Base:\n    def __new__(cls) -> "Base":\n        return object.__new__(cls)\n    def __init_subclass__(cls, *, flag: bool = False) -> None:\n        cls.flag = flag\n'
    (work / "tiny_harness").mkdir(parents=True, exist_ok=True)
    (work / "tiny_harness/ok_hook.py").write_text(ok_src)
    assert run("git", "add", "pyproject.toml", "tiny_harness/ok_hook.py").returncode == 0 and run(str(prek), "run", "--all-files").returncode == 0
    bad_src = 'from typing import Any\n\n\nclass AsyncHook:\n    def __new__(cls) -> "AsyncHook":\n        return object.__new__(cls)\n    async def __init_subclass__(cls) -> None:\n        cls.x = 1\nclass DecHook:\n    def __new__(cls) -> "DecHook":\n        return object.__new__(cls)\n    @classmethod\n    def __init_subclass__(cls) -> None:\n        cls.x = 1\nclass MutHook:\n    def __new__(cls) -> "MutHook":\n        return object.__new__(cls)\n    def __init_subclass__(cls, other: Any) -> None:\n        cls.a.b = 1\n        cls.x += 1\n        del cls.x\n        setattr(cls, "x", 1)\n        other.x = 1\n        alias = cls\n        alias.x = 1\n        def inner() -> None: cls.x = 1\nclass NoNew:\n    def __init_subclass__(cls) -> None:\n        cls.x = 1\n'
    (work / "tiny_harness/bad_hook.py").write_text(bad_src)
    assert run("git", "add", "tiny_harness/bad_hook.py").returncode == 0
    expected = [("tiny_harness/bad_hook.py:7:", "error[non-static-method]"), ("tiny_harness/bad_hook.py:8:", "error[no-input-mutation]"), ("tiny_harness/bad_hook.py:12:", "error[non-static-method]"), ("tiny_harness/bad_hook.py:14:", "error[no-receiver-mutation]"), ("tiny_harness/bad_hook.py:25:", "error[no-input-mutation-alias]"), ("tiny_harness/bad_hook.py:27:", "error[missing-new]")] + [(f"tiny_harness/bad_hook.py:{n}:", "error[no-input-mutation]") for n in (19, 20, 21, 22, 23, 26)]
    res = run(str(prek), "run", "--all-files")
    lines = [line.strip() for line in (res.stdout + res.stderr).splitlines()]
    assert res.returncode != 0 and all(any(line.startswith(p) and e in line for line in lines) for p, e in expected)


def test_prek_stateful_sandbox_and_pdf_reader_ok(tmp_path: Path) -> None:
    work, prek, _, env = stage_prek_repo(tmp_path)
    run = lambda *args: subprocess.run(args, cwd=work, env=env, capture_output=True, text=True)
    ok_files = {"tiny_harness/sandbox.py": 'from typing import overload\n\n\nclass Sandbox:\n    @staticmethod\n    def _pure(v: int) -> int:\n        return v + 1\n    def _step(self) -> int:\n        self.x = self.x + 1\n        return self.x\n    @overload\n    def __call__(self, v: int) -> int: ...\n    @overload\n    def __call__(self, v: str) -> str: ...\n    def __call__(self, v: int | str) -> int | str:\n        return self._step() + v if isinstance(v, int) else f"{v}:{self.y}"\n    def __init__(self, x: int) -> None:\n        self.x = x\n        self.y: int = x\n', "tiny_harness/tools/read.py": "class _PdfReader:\n    def _load(self) -> int:\n        self._x = self._x + 1\n        return self._x\n    def __init__(self, x: int) -> None:\n        self._x = x\n        self._pages: dict[int, int] = {}\n    def __getitem__(self, k: int) -> int:\n        self._pages = self._pages | {k: self._load()}\n        return self._pages[k]\n    def __call__(self) -> int:\n        return self._x\nclass Read:\n    @staticmethod\n    def _slice(x: int) -> int:\n        return x + 1\n    def __new__(cls, x: int) -> int:\n        return Read._slice(x)\n"}
    for rel, src in ok_files.items():
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text(src)
    assert run("git", "add", "pyproject.toml", *ok_files).returncode == 0
    assert run(str(prek), "run", "--files", *ok_files).returncode == 0
    assert run(str(prek), "run", "--all-files").returncode == 0
    assert run("git", "commit", "-m", "ok").returncode == 0


def test_prek_stateful_sandbox_and_pdf_reader_boundaries(tmp_path: Path) -> None:
    work, prek, _, env = stage_prek_repo(tmp_path)
    run = lambda *args: subprocess.run(args, cwd=work, env=env, capture_output=True, text=True)
    bad_files = {"tiny_harness/sandbox.py": 'from typing import Any\n\n\nclass Helper:\n    def f(self) -> None:\n        self.x = 1\nclass Sandbox:\n    def pub(self) -> int:\n        return self.x\n    def _priv(self) -> int:\n        return self.x\n    @classmethod\n    def cfg(cls) -> None:\n        cls.x = 1\n    @staticmethod\n    def s(self: Any) -> None:\n        self.x = 1\n    def bad(self, other: Any) -> None:\n        other.x = 1\n        self.a.b = 1\n        self.items[0] = 1\n        self.x += 1\n        del self.x\n        setattr(self, "x", 1)\n        alias = self\n        alias.x = 1\n', "tiny_harness/tools/read.py": 'class _PdfReader:\n    class Inner:\n        def f(self) -> None:\n            self.x = 1\nclass Read:\n    def f(self) -> None:\n        self.x = 1\nclass ReadNew:\n    def __new__(cls) -> "ReadNew":\n        cls.x = 1\n        return object.__new__(cls)\n', "other/tiny_harness/sandbox.py": "class Sandbox:\n    def __init__(self) -> None:\n        self.x = 1\n", "other/tiny_harness/tools/read.py": "class _PdfReader:\n    def __init__(self) -> None:\n        self.x = 1\n"}
    for rel, src in bad_files.items():
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text(src)
    assert run("git", "add", "pyproject.toml", *bad_files).returncode == 0
    expected = [("tiny_harness/sandbox.py:4:", "error[missing-new-stateful]"), ("tiny_harness/sandbox.py:5:", "error[non-static-method-stateful]"), ("tiny_harness/sandbox.py:6:", "error[no-receiver-mutation-stateful]"), ("tiny_harness/sandbox.py:10:", "error[class-method-order]"), ("tiny_harness/sandbox.py:14:", "error[no-receiver-mutation-stateful]"), ("tiny_harness/sandbox.py:26:", "error[no-input-mutation-alias]")] + [(f"tiny_harness/sandbox.py:{n}:", "error[no-input-mutation]") for n in (17, 19, 20, 21, 22, 23, 24)] + [("tiny_harness/tools/read.py:2:", "error[missing-new-stateful]"), ("tiny_harness/tools/read.py:3:", "error[non-static-method-stateful]"), ("tiny_harness/tools/read.py:4:", "error[no-receiver-mutation-stateful]"), ("tiny_harness/tools/read.py:5:", "error[missing-new-stateful]"), ("tiny_harness/tools/read.py:6:", "error[non-static-method-stateful]"), ("tiny_harness/tools/read.py:7:", "error[no-receiver-mutation-stateful]"), ("tiny_harness/tools/read.py:10:", "error[no-receiver-mutation-stateful]")] + [(f"{p}:{n}:", f"error[{r}]") for p in ("other/tiny_harness/sandbox.py", "other/tiny_harness/tools/read.py") for n, r in ((1, "missing-new"), (2, "non-static-method"), (3, "no-receiver-mutation"))]
    for cmd in (("git", "commit", "-m", "bad"), (str(prek), "run", "--all-files")):
        res = run(*cmd)
        lines = [line.strip() for line in (res.stdout + res.stderr).splitlines()]
        assert res.returncode != 0 and all(any(line.startswith(p) and e in line for line in lines) for p, e in expected)


def test_prek_llms_model_guardrails(tmp_path: Path) -> None:
    work, prek, _, env = stage_prek_repo(tmp_path)
    run = lambda *args: subprocess.run(args, cwd=work, env=env, capture_output=True, text=True)
    ok_files = {"tiny_harness/llms/ok.py": 'from collections.abc import Callable\nfrom typing import ClassVar\n\n\ndef mark(f: Callable[..., int]) -> Callable[..., int]:\n    return f\nclass Base:\n    model_name: ClassVar[str]\n    thinking = "low"\n    timeout: int = 1800\n    tags = ("a", "b")\n    opts: ClassVar[dict[str, str]] = {"effort": "xhigh"}\n    items: ClassVar[list[int]] = []\n    reg: ClassVar[dict[str, int]] = {}\n    x = 0\n    reassigned = 1\n    reassigned = 2\n    def call(self, a: int) -> int:\n        return a + self.x\n    def swap(self, a: int, b: int) -> int:\n        return a - b + self.x\n    def kw(self, b: int) -> int:\n        return b + self.x\n    def other(self, a: int) -> int:\n        return a + self.x\n    def dflt(self, a: int = 1) -> int:\n        return a + self.x\n    def post(self, a: int) -> int:\n        return a + self.x\n    def extra(self, a: int, b: int = 0) -> int:\n        return a + b + self.x\n    def cached(self, a: int) -> int:\n        return a + self.x\n    def drop(self, a: int) -> int:\n        return a + self.x\n    async def af(self, a: int) -> int:\n        return a + self.x\nclass Sub(Base):\n    model_name = "sub"\n    thinking = "high"\n    timeout = 900\n    tags = ("a", "c")\n    opts: ClassVar[dict[str, str]] = {"effort": "low"}\n    items: ClassVar[list[int]] = []\n    reg: ClassVar[dict[str, int]] = {}\n    reassigned = 1\n    def call(self, a: int) -> int:\n        return super().call(a + 1)\n    def swap(self, a: int, b: int) -> int:\n        return super().swap(b, a)\n    def kw(self, a: int) -> int:\n        return super().kw(b=a)\n    def diff(self, a: int) -> int:\n        return super().other(a)\n    def dflt(self, a: int = 2) -> int:\n        return super().dflt(a)\n    def post(self, a: int) -> int:\n        return super().post(a) + 1\n    def extra(self, a: int) -> int:\n        return super().extra(a, 1)\n    def pre(self, a: int) -> int:\n        self.last = a\n        return super().call(a)\n    @mark\n    def cached(self, a: int) -> int:\n        return super().cached(a)\n    def drop(self, a: int) -> None:\n        super().drop(a)\n    async def af(self, a: int) -> int:\n        return await super().af(a + 1)\nclass Mixin:\n    thinking = "high"\nclass Multi(Mixin, Base):\n    thinking = "low"\n', "tiny_harness/other.py": 'class A:\n    X = 1\n    def __new__(cls) -> "A":\n        return object.__new__(cls)\nclass B(A):\n    X = 1\n    def __new__(cls) -> "B":\n        return object.__new__(cls)\n'}
    for rel, src in ok_files.items():
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_text(src)
    assert run("git", "add", "pyproject.toml", *ok_files).returncode == 0 and run(str(prek), "run", "--all-files").returncode == 0 and run("git", "commit", "-m", "ok").returncode == 0
    (work / "tiny_harness/llms/bad.py").write_text('from typing import ClassVar, override\n\n\nclass Base:\n    thinking = "low"\n    timeout: ClassVar[int] = 1800\n    tags = ("a", "b")\n    opts = {"effort": "xhigh"}\n    shift = 16 << 20\n    empty_t = ()\n    def __init__(self, a: int) -> None:\n        self.a = a\n    def m0(self) -> int:\n        return 1\n    def m1(self, a: int) -> int:\n        return a\n    def m2(self, a: int, b: int) -> int:\n        return a + b\n    def mkw(self, a: int, *, b: int) -> int:\n        return a + b\n    def mvar(self, *args: int, **kwargs: int) -> int:\n        return len(args) + len(kwargs)\n    async def ma(self, a: int) -> int:\n        return a\n    @classmethod\n    def cm(cls, a: int) -> int:\n        return a\nclass Sub(Base):\n    thinking = "low"\n    timeout = 1800\n    tags: ClassVar[tuple[str, ...]] = ("a", "b")\n    opts = {"effort": "xhigh"}\n    shift = 16 << 20\n    empty_t = ()\n    def __init__(self, a: int) -> None:\n        super().__init__(a)\n    def m0(self) -> int:\n        return super().m0()\n    @override\n    def m1(self, a: int) -> int:\n        return super().m1(a)\n    def m2(self, a: int, b: int) -> int:\n        return super().m2(a, b)\n    def mkw(self, a: int, *, b: int) -> int:\n        return super().mkw(a, b=b)\n    def mvar(self, *args: int, **kwargs: int) -> int:\n        return super().mvar(*args, **kwargs)\n    async def ma(self, a: int) -> int:\n        return await super().ma(a)\n    @classmethod\n    def cm(cls, a: int) -> int:\n        return super().cm(a)\n')
    assert run("git", "add", "tiny_harness/llms/bad.py").returncode == 0
    expected = [(f"tiny_harness/llms/bad.py:{n}:", "error[redundant-class-attr]") for n in (29, 30, 31, 32, 33, 34)] + [(f"tiny_harness/llms/bad.py:{n}:", "error[trivial-override]") for n in (35, 37, 40, 42, 44, 46, 48, 51)]
    for cmd in (("git", "commit", "-m", "bad"), (str(prek), "run", "--all-files")):
        res = run(*cmd)
        lines = [line.strip() for line in (res.stdout + res.stderr).splitlines()]
        assert res.returncode != 0 and all(any(line.startswith(p) and e in line for line in lines) for p, e in expected)


def _stage_main_precommit(tmp_path: Path, alloc_body: str) -> tuple[Path, Path, dict[str, str]]:
    scripts, bin_dir, state = tmp_path / "scripts", tmp_path / "bin", tmp_path / "state"
    for directory in (scripts, bin_dir, state):
        directory.mkdir(parents=True)
    shutil.copy(Path(__file__).resolve().parents[1] / "scripts/precommit.sh", scripts / "precommit.sh")
    (scripts / "precommit.sh").chmod(0o755)
    alloc = scripts / "allocate-cpu.sh"
    alloc.write_text(f"#!/usr/bin/env bash\n{alloc_body}\n")
    alloc.chmod(0o755)
    for path in (scripts / "setup-env.sh", *(bin_dir / name for name in ("srun", "sbatch", "squeue", "python", "python3"))):
        path.write_text('#!/usr/bin/env bash\necho "unexpected $0 $*" >&2\nexit 99\n')
        path.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "PYTEST_")) and k != "LOCAL"}
    env |= {"PATH": f"{bin_dir}:{os.environ['PATH']}", "STATE": str(state)}
    return scripts, state, env


@pytest.mark.parametrize("code", [0, 1])
def test_precommit_main_runs_cpu_checks(tmp_path: Path, code: int) -> None:
    scripts, state, env = _stage_main_precommit(tmp_path, 'printf "%s\\n" "$*" >> "$STATE/alloc.log"\nexit "${ALLOC_RC:-0}"')
    result = subprocess.run([scripts / "precommit.sh"], cwd=tmp_path, env=env | {"ALLOC_RC": str(code)}, capture_output=True, text=True, timeout=10)
    assert result.returncode == code, result.stderr
    assert (state / "alloc.log").read_text().splitlines() == ["scripts/precommit.sh --checks"]


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_precommit_main_propagates_signals(tmp_path: Path, sig: signal.Signals) -> None:
    scripts, state, env = _stage_main_precommit(tmp_path, 'printf "%s\\n" "$$" > "$STATE/ready.tmp"\nmv "$STATE/ready.tmp" "$STATE/ready"\nexec sleep 30')
    launcher = [sys.executable, "-c", "import os, signal, sys\nsignal.signal(signal.SIGINT, signal.SIG_DFL)\nos.execv(sys.argv[1], sys.argv[1:])", str(scripts / "precommit.sh")]
    with subprocess.Popen(launcher, cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True) as proc:
        try:
            deadline, ready = time.monotonic() + 5.0, state / "ready"
            while time.monotonic() < deadline and not ready.exists() and proc.poll() is None:
                time.sleep(0.02)
            assert ready.exists(), proc.poll()
            pid = int(ready.read_text().strip())
            proc.send_signal(sig)
            rc = proc.wait(timeout=5)
        finally:
            if proc.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
    assert rc in (-int(sig), 128 + int(sig)), rc
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_precommit_script_has_no_missing_suites() -> None:
    repo = Path(__file__).resolve().parents[1]
    text = (repo / "scripts/precommit.sh").read_text()
    for name in re.findall(r"\btests\.([a-zA-Z0-9_]+)\b", text):
        assert (repo / "tests" / f"{name}.py").is_file(), name


def test_precommit_runs_lint_and_xdist_with_slurm_cpus(tmp_path: Path) -> None:
    result, state = run_precommit(tmp_path, SLURM_JOB_ID="123", SLURM_CPUS_PER_TASK="8")
    assert result.returncode == 0, result.stderr
    expected_lint = ["uv lock --check", "uv run --frozen prek run --all-files", "uv run --frozen ruff check --isolated --preview --ignore-noqa --select SLF001,PLC2701 .", "uv run --frozen pyright", "uv run --frozen ruff format --check tiny_harness tests", "uv run --frozen vulture --min-confidence 80 tiny_harness tests", "uv run --frozen pyrefly check --min-severity warn tiny_harness"]
    assert (state / "lint.log").read_text().splitlines() == expected_lint
    assert (state / "pytest.log").read_text().splitlines() == ["1|-W ignore -p no:cacheprovider -n 8 --dist=worksteal"]


@pytest.mark.parametrize(("env_overrides", "expected"), [({}, "|-W ignore"), ({"SLURM_CPUS_PER_TASK": "8"}, "|-W ignore"), ({"SLURM_JOB_ID": "1"}, "|-W ignore"), ({"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "1"}, "|-W ignore"), ({"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "0"}, "|-W ignore"), ({"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "-2"}, "|-W ignore"), ({"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "02"}, "|-W ignore"), ({"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "bad"}, "|-W ignore"), ({"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "2"}, "1|-W ignore -p no:cacheprovider -n 2 --dist=worksteal"), ({"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "3"}, "1|-W ignore -p no:cacheprovider -n 3 --dist=worksteal"), ({"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "4"}, "1|-W ignore -p no:cacheprovider -n 4 --dist=worksteal"), ({"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "6"}, "1|-W ignore -p no:cacheprovider -n 6 --dist=worksteal"), ({"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "7"}, "1|-W ignore -p no:cacheprovider -n 7 --dist=worksteal"), ({"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "9223372036854775808"}, "1|-W ignore -p no:cacheprovider -n 8 --dist=worksteal")])
def test_precommit_selects_parallel_mode_only_for_valid_slurm_cpus(tmp_path: Path, env_overrides: dict[str, str], expected: str) -> None:
    result, state = run_precommit(tmp_path, **env_overrides)
    assert result.returncode == 0, result.stderr
    assert (state / "pytest.log").read_text().splitlines() == [expected]


@pytest.mark.parametrize("lint", ["lock", "prek", "pyright", "pyrefly"])
def test_precommit_stops_on_lint_failure(tmp_path: Path, lint: str) -> None:
    result, state = run_precommit(tmp_path, lint_fail=lint, SLURM_JOB_ID="1", SLURM_CPUS_PER_TASK="2")
    assert result.returncode == 1
    assert len((state / "lint.log").read_text().splitlines()) == 7
    assert not (state / "pytest.log").exists()


@pytest.mark.parametrize("code", [130, 143])
def test_precommit_cancels_lint_on_signal_exit(tmp_path: Path, code: int) -> None:
    result, state = run_precommit(tmp_path, lint_fail=f"prek:{code}", SLURM_JOB_ID="1", SLURM_CPUS_PER_TASK="2")
    assert result.returncode == code
    assert (state / "lint.log").read_text().splitlines() == ["uv lock --check", "uv run --frozen prek run --all-files"]
    assert not (state / "pytest.log").exists()


@pytest.mark.parametrize("code", [1, 2])
def test_precommit_propagates_pytest_exit(tmp_path: Path, code: int) -> None:
    result, _ = run_precommit(tmp_path, uv_pytest=f"exit {code}", SLURM_JOB_ID="1", SLURM_CPUS_PER_TASK="2")
    assert result.returncode == code


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_precommit_propagates_signals_without_orphaning_pytest(tmp_path: Path, sig: signal.Signals) -> None:
    uv_pytest = 'printf "%s\\n" "$$" > "$STATE/ready.tmp"\nmv "$STATE/ready.tmp" "$STATE/ready"\nexec sleep 30'
    work, state, env = stage_precommit(tmp_path, uv_pytest)
    env |= {"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "2"}
    launcher = [sys.executable, "-c", "import os, signal, sys\nsignal.signal(signal.SIGINT, signal.SIG_DFL)\nos.execv(sys.argv[1], sys.argv[1:])", str(work / "scripts/precommit.sh"), "--checks"]
    with subprocess.Popen(launcher, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True) as proc:
        try:
            deadline, ready = time.monotonic() + 5.0, state / "ready"
            while time.monotonic() < deadline and not ready.exists() and proc.poll() is None:
                time.sleep(0.02)
            assert ready.exists(), proc.poll()
            pid = int(ready.read_text().strip())
            proc.send_signal(sig)
            rc = proc.wait(timeout=5)
        finally:
            if proc.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
    assert rc in (-int(sig), 128 + int(sig)), rc
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def _assert_root_collection(work: Path, env: dict[str, str], log: Path, expected: list[str]) -> None:
    log.unlink(missing_ok=True)
    res = subprocess.run([work / "scripts/precommit.sh", "--checks"], cwd=work, env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
    rows = [line.split("|") for line in log.read_text().splitlines()]
    assert sorted(row[0] for row in rows) == expected
    assert len({row[3] for row in rows}) == len(expected)
    if env.get("SLURM_JOB_ID"):
        assert all(row[1] in {"gw0", "gw1"} and row[2] == "2" for row in rows)
        assert not (work / ".pytest_cache").exists()
    else:
        assert all(row[1] == "" and row[2] == "" for row in rows)


def _record_helper_source(log: Path) -> str:
    return (
        cleandoc(f"""
        import fcntl
        import os
        from pathlib import Path

        def record(name: str, tmp_path: Path) -> None:
            with open({str(log)!r}, "a") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                f.write(f"{{name}}|{{os.environ.get('PYTEST_XDIST_WORKER', '')}}|{{os.environ.get('PYTEST_XDIST_WORKER_COUNT', '')}}|{{tmp_path}}\\n")
        """)
        + "\n"
    )


@pytest.mark.parametrize(("env_overrides", "xdist"), [({}, False), ({"SLURM_JOB_ID": "1", "SLURM_CPUS_PER_TASK": "2"}, True)])
def test_precommit_collects_only_root_tests(tmp_path: Path, env_overrides: dict[str, str], xdist: bool) -> None:
    assert bool(env_overrides.get("SLURM_JOB_ID")) == xdist
    work, state, env = stage_precommit(tmp_path, 'exec "$PYTHON" -m pytest "$@"')
    env |= {"PYTHON": sys.executable} | env_overrides
    log = state / "ran.log"
    record = _record_helper_source(log)
    (work / "tests/test_a.py").write_text(record + "def test_one(tmp_path: Path) -> None:\n    record('a1', tmp_path)\ndef test_two(tmp_path: Path) -> None:\n    record('a2', tmp_path)\n")
    (work / "tests/test_b.py").write_text(record + "def test_three(tmp_path: Path) -> None:\n    record('b1', tmp_path)\ndef test_four(tmp_path: Path) -> None:\n    record('b2', tmp_path)\n")
    (work / "tests/test_empty.py").write_text("# helper module with no tests\n")
    (work / "tests/e2e.py").write_text("def test_ignored() -> None:\n    assert False\n")
    (work / "extra/tests").mkdir(parents=True)
    (work / "extra/tests/test_ignored.py").write_text("def test_should_not_run() -> None:\n    assert False\n")
    _assert_root_collection(work, env, log, ["a1", "a2", "b1", "b2"])
    (work / "tests/test_extra.py").write_text(record + "def test_extra_one(tmp_path: Path) -> None:\n    record('extra1', tmp_path)\ndef test_extra_two(tmp_path: Path) -> None:\n    record('extra2', tmp_path)\n")
    _assert_root_collection(work, env, log, ["a1", "a2", "b1", "b2", "extra1", "extra2"])
    (work / "tests/test_fail.py").write_text("def test_boom() -> None:\n    assert False\n")
    failed = subprocess.run([work / "scripts/precommit.sh", "--checks"], cwd=work, env=env, capture_output=True, text=True)
    assert failed.returncode == 1


@pytest.mark.parametrize("args", [["gpu"], ["--gpu"], ["--backend", "gpu"], ["--backend=gpu"]])
def test_precommit_rejects_gpu(tmp_path: Path, args: list[str]) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(Path(__file__).parents[1] / "scripts/precommit.sh", scripts)
    result = subprocess.run([scripts / "precommit.sh", *args], capture_output=True, text=True, timeout=5)
    assert result.returncode == 1 and "usage:" in result.stderr


def test_private_calls(tmp_path: Path) -> None:
    shutil.copy(Path(__file__).resolve().parents[1] / "pyproject.toml", tmp_path)
    for package in ("pkg", "external"):
        folder = tmp_path / package
        folder.mkdir()
        (folder / "__init__.py").touch()
        (folder / "helpers.py").write_text("def _helper(): pass\n_helper()\nclass A:\n    @staticmethod\n    def _method(): pass\n    @staticmethod\n    def f(): A._method()\n")
    probes = {"pkg/tests/probe.py": "from pkg.helpers import A\nA._method()", "pkg/caller.py": "from .helpers import _helper\n_helper()", "pkg/alias.py": "from pkg.helpers import _helper as run\nrun()", "external/caller.py": "from .helpers import _helper\n_helper()", "pkg/qualified.py": "from . import helpers\nhelpers._helper()"}
    for path, source in probes.items():
        probe = tmp_path / path
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.write_text(source)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/probe.py").write_text("from pkg.helpers import A, _helper\n_helper()\nA._method()")
    lint = subprocess.run(["ruff", "check", "--select", "SLF001,PLC2701", "--output-format", "json", "tests"], cwd=tmp_path, capture_output=True, text=True)
    assert lint.returncode == 1
    assert {item["code"] for item in json.loads(lint.stdout)} == {"SLF001", "PLC2701"}
    result = subprocess.run(["pyright", "--outputjson"], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 1, result.stdout + result.stderr
    diagnostics = json.loads(result.stdout)["generalDiagnostics"]
    assert {Path(item["file"]).relative_to(tmp_path).as_posix() for item in diagnostics if item.get("rule") == "reportPrivateUsage"} == set(probes) | {"tests/probe.py"}
