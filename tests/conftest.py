import os
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from tests.cli_guard import stub_only_popen

patch("tiny_harness.llms.model.Popen", stub_only_popen).start()


class LoginGuard:
    error = "Refusing to run tests on a Slurm login node. Use scripts/allocate-cpu.sh (or set LOCAL=1)."

    def __new__(cls) -> None:
        pass


def on_slurm_login_node() -> bool:
    return not os.environ.get("SLURM_JOB_ID", "").strip() and os.environ.get("LOCAL") != "1" and shutil.which("srun") is not None


def require_compute_node() -> None:
    if on_slurm_login_node():
        sys.exit(LoginGuard.error)


@pytest.fixture
def tmp_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return tmp_path


def pytest_configure() -> None:
    if on_slurm_login_node():
        pytest.exit(LoginGuard.error, returncode=1)
