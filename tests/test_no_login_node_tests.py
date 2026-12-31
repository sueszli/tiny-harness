import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


def _make_env(tmp_path: Path, with_srun: bool, **env_overrides: str) -> dict[str, str]:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(exist_ok=True)
    if with_srun:
        srun = fake_bin / "srun"
        srun.write_text("#!/bin/sh\nexit 0\n")
        srun.chmod(0o755)
    return {k: v for k, v in os.environ.items() if k not in {"SLURM_JOB_ID", "LOCAL"} and not k.startswith("PYTEST_")} | {"PATH": str(fake_bin), **env_overrides}


def _run_guarded_pytest(tmp_path: Path, with_srun: bool, **env_overrides: str) -> tuple[subprocess.CompletedProcess[str], Path]:
    shutil.copy(Path(__file__).resolve().parent / "conftest.py", tmp_path / "conftest.py")
    marker = tmp_path / "ran.marker"
    (tmp_path / "test_sentinel.py").write_text(f"from pathlib import Path\nPath({str(marker)!r}).write_text('imported')\ndef test_ok() -> None:\n    assert True\n")
    env = _make_env(tmp_path, with_srun=with_srun, **env_overrides)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=", str(tmp_path)], cwd=tmp_path, env=env, capture_output=True, text=True)
    return result, marker


@pytest.mark.parametrize("env", [{}, {"SLURM_JOB_ID": ""}, {"SLURM_JOB_ID": "   "}, {"LOCAL": "0"}])
def test_refuses_login_node_when_srun_present(tmp_path: Path, env: dict[str, str]) -> None:
    result, marker = _run_guarded_pytest(tmp_path, with_srun=True, **env)
    assert result.returncode == 1
    assert "Refusing to run tests on a Slurm login node" in result.stdout + result.stderr
    assert not marker.exists()


@pytest.mark.parametrize(("with_srun", "env"), [(True, {"SLURM_JOB_ID": "123"}), (True, {"LOCAL": "1"}), (False, {})])
def test_allows_compute_node_local_override_or_no_slurm(tmp_path: Path, with_srun: bool, env: dict[str, str]) -> None:
    result, marker = _run_guarded_pytest(tmp_path, with_srun=with_srun, **env)
    assert result.returncode == 0
    assert "1 passed" in result.stdout
    assert marker.exists()


def test_repo_root_pytest_refuses_login_node(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    env = _make_env(tmp_path, with_srun=True)
    result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts="], cwd=repo, env=env, capture_output=True, text=True)
    assert result.returncode == 1
    assert "Refusing to run tests on a Slurm login node" in result.stdout + result.stderr


@pytest.mark.parametrize("module", ["tests.e2e", "tests.e2e_model"])
def test_standalone_e2e_refuses_login_node(tmp_path: Path, module: str) -> None:
    repo = Path(__file__).resolve().parents[1]
    env = _make_env(tmp_path, with_srun=True)
    result = subprocess.run([sys.executable, "-m", module], cwd=repo, env=env, capture_output=True, text=True)
    assert result.returncode == 1
    assert "Refusing to run tests on a Slurm login node" in result.stderr
