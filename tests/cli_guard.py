import subprocess
from pathlib import Path
from shutil import which
from typing import Any, ClassVar


class StubRegistry:
    stubs: ClassVar[set[Path]] = set()

    def __new__(cls) -> None:
        pass


def register_stub(path: Path) -> None:
    StubRegistry.stubs.add(path.resolve(strict=True))


def stub_only_popen(command: list[str], *, cwd: str, env: dict[str, str], **kwargs: Any) -> subprocess.Popen[bytes]:
    binary = which(command[0], path=env["PATH"])
    path = Path(binary or Path(cwd) / command[0]).resolve(strict=True)
    if path in StubRegistry.stubs:
        return subprocess.Popen([str(path), *command[1:]], cwd=cwd, env=env, **kwargs)
    assert False, f"unregistered LLM CLI in tests: {path}"
