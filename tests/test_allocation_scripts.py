import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest


def _gpu_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    base = {k: v for k, v in os.environ.items() if k not in {"SLURM_GPU_PARTITION", "TINY_HARNESS_PROJECT_ROOT"}}
    return base | {"PATH": f"{tmp_path}:{os.environ['PATH']}", "SLURM_JOB_ID": "", **extra}


@pytest.mark.parametrize("timeout", [[], ["--immediate", "5"], ["--immediate", "180"]])
@pytest.mark.parametrize("nodes, cpus, extra, partitions", [("1", "1", {}, "gpu"), ("2", "1", {}, "gpu"), ("2", "2", {"SLURM_GPU_PARTITION": "custom_h200"}, "custom_h200")])
def test_h200_forwards_allocation(tmp_path: Path, timeout: list[str], nodes: str, cpus: str, extra: dict[str, str], partitions: str) -> None:
    srun = tmp_path / "srun"
    srun.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\nexit 17\n')
    srun.chmod(0o755)
    script = Path(__file__).resolve().parents[1] / "scripts/allocate-gpu.sh"
    result = subprocess.run([script, "--model", "h200", *timeout, "--gpus", nodes, "--cpus", cpus, "echo", "two words"], env=_gpu_env(tmp_path, **extra), capture_output=True, text=True)
    assert result.returncode == 17
    assert result.stdout.splitlines() == ["--quit-on-interrupt"] + ([f"--immediate={timeout[1]}"] if timeout else ["--immediate=180"]) + ["-p", partitions, "-N", nodes, "--ntasks-per-node=1", "--gres=gpu:nvidia_h200:1", "-c", cpus, "--mem=96G", "-t", "0-02:00", "--kill-on-bad-exit=1", str(script.parent / "setup-env.sh"), "sh", "-c", '"$@" || exit 2', "sh", "echo", "two words"]


@pytest.mark.parametrize("gb, excluded", [(20, "small,unknown"), (48, "mixed,small,unknown"), (81, "mixed,small,unknown")])
def test_minimum_gpu_memory(tmp_path: Path, gb: int, excluded: str) -> None:
    sinfo = tmp_path / "sinfo"
    sinfo.write_text("#!/bin/sh\ncat <<'EOF'\nsmall gpu:nvidia_a100_1g.5gb:2\nmixed gpu:nvidia_a100_3g.20gb:1(S:0),gpu:nvidia_h200:1(S:1)\nlarge gpu:nvidia_h200:1,shard:8\nunknown gpu:other:1\nEOF\n")
    srun = tmp_path / "srun"
    srun.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    for script in [sinfo, srun]:
        script.chmod(0o755)
    script = Path(__file__).resolve().parents[1] / "scripts/allocate-gpu.sh"
    result = subprocess.run([script, "--gb", str(gb), "true"], env=_gpu_env(tmp_path), capture_output=True, text=True, check=True)
    args = result.stdout.splitlines()
    assert args[args.index("-p") + 1] == "gpu"
    assert args[args.index("-x") + 1] == excluded
    assert "--gres=gpu:1" in args
    assert ("--mem=96G" if gb >= 80 else "--mem=64G") in args


def test_gpu_model_profiles(tmp_path: Path) -> None:
    srun = tmp_path / "srun"
    srun.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    srun.chmod(0o755)
    script = Path(__file__).resolve().parents[1] / "scripts/allocate-gpu.sh"
    ok = subprocess.run([script, "--model", "a100-80gb", "true"], env=_gpu_env(tmp_path), capture_output=True, text=True, check=True)
    assert ok.stdout.splitlines() == ["--quit-on-interrupt", "--immediate=180", "-p", "gpu", "--gres=gpu:nvidia_a100-sxm4-80gb:1", "-c", "1", "--mem=32G", "-t", "0-02:00", str(script.parent / "setup-env.sh"), "sh", "-c", '"$@" || exit 2', "sh", "true"]
    override = subprocess.run([script, "--model", "a100-80gb", "true"], env=_gpu_env(tmp_path, SLURM_GPU_PARTITION="part_a,part_b"), capture_output=True, text=True, check=True)
    assert override.stdout.splitlines()[3] == "part_a,part_b"
    for name in ("unknown", r"h10\060"):
        bad = subprocess.run([script, "--model", name, "true"], env=_gpu_env(tmp_path), capture_output=True, text=True)
        assert bad.returncode == 1 and bad.stdout == "" and "models:" in bad.stderr
    for secs in ("0", "-1", "05", "181", "99999999999999999999", "abc"):
        bad = subprocess.run([script, "--model", "a100-80gb", "--immediate", secs, "true"], env=_gpu_env(tmp_path), capture_output=True, text=True)
        assert bad.returncode == 1 and bad.stdout == "" and "usage:" in bad.stderr


def test_gpu_unsets_inherited_pool_env(tmp_path: Path) -> None:
    srun = tmp_path / "srun"
    srun.write_text('#!/bin/sh\nprintf "%s\\n" "${TINY_HARNESS_GPU_POOL-<unset>}"\n')
    srun.chmod(0o755)
    script = Path(__file__).resolve().parents[1] / "scripts/allocate-gpu.sh"
    result = subprocess.run([script, "--model", "a100-80gb", "true"], env=_gpu_env(tmp_path, TINY_HARNESS_GPU_POOL="2"), capture_output=True, text=True, check=True)
    assert result.stdout == "<unset>\n"


def test_gpu_profiles_match() -> None:
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    tables = [(scripts / name).read_text().split("profiles='", 1)[1].split("'", 1)[0] for name in ("allocate-gpu.sh", "allocate-gpu-pool.sh")]
    assert tables[0] == tables[1]


def run_cpu(tmp_path: Path, srun: str, args: list[str], stdin: str = "", **env: str) -> subprocess.CompletedProcess[str]:
    (tmp_path / "scripts").mkdir(exist_ok=True)
    script = tmp_path / "scripts/allocate-cpu.sh"
    shutil.copy(Path(__file__).resolve().parents[1] / "scripts/allocate-cpu.sh", script)
    for path, body in {tmp_path / "srun": srun, tmp_path / "scripts/setup-env.sh": 'echo env\nexec "$@"\n'}.items():
        path.write_text(f"#!/bin/sh\n{body}")
        path.chmod(0o755)
    base = {k: v for k, v in os.environ.items() if k not in {"SLURM_CPU_PARTITION", "TINY_HARNESS_PROJECT_ROOT"}}
    return subprocess.run([script, *args], env=base | {"PATH": f"{tmp_path}:{os.environ['PATH']}", "SLURM_JOB_ID": "", "LOCAL": "", **env}, input=stdin, capture_output=True, text=True)


def test_cpu_forwards_allocation(tmp_path: Path) -> None:
    srun = 'printf "%s\\n" "$SLURM_EXIT_IMMEDIATE" "$SLURM_EXIT_ERROR" "$@"\nexit 17\n'
    setup_env = str((tmp_path / "scripts/setup-env.sh").resolve())
    result = run_cpu(tmp_path, srun, ["echo", "two words"])
    assert result.returncode == 17
    assert result.stdout.splitlines() == ["75", "75", "--quit-on-interrupt", "-c", "8", "--mem=20G", "-t", "0-00:10", "--immediate=180", setup_env, "sh", "-c", '"$@" || exit 2', "sh", "echo", "two words"]
    custom = run_cpu(tmp_path, srun, ["echo", "two words"], SLURM_CPU_PARTITION="custom_cpu")
    assert custom.returncode == 17
    assert custom.stdout.splitlines() == ["75", "75", "--quit-on-interrupt", "-p", "custom_cpu", "-c", "8", "--mem=20G", "-t", "0-00:10", "--immediate=180", setup_env, "sh", "-c", '"$@" || exit 2', "sh", "echo", "two words"]


def test_cpu_forwards_term_to_srun(tmp_path: Path) -> None:
    srun = 'trap "echo stopped; exit 143" TERM\nkill -TERM "$PPID"\nsleep 1\nexit 1'
    result = run_cpu(tmp_path, srun, ["true"])
    assert (result.returncode, result.stdout.splitlines()) == (143, ["stopped"])


@pytest.mark.parametrize("status", [75, 2])
def test_cpu_never_falls_back_locally_on_slurm_errors(tmp_path: Path, status: int) -> None:
    result = run_cpu(tmp_path, f"echo srun\nexit {status}\n", ["echo", "local"])
    assert result.stdout.splitlines() == ["srun"]
    assert result.returncode == status
    assert ("3 minutes" in result.stderr) == (status == 75)


def test_cpu_command_failure_exits_2_without_local_rerun(tmp_path: Path) -> None:
    setup_env = str((tmp_path / "scripts/setup-env.sh").resolve())
    result = run_cpu(tmp_path, f'while [ "$1" != "{setup_env}" ]\ndo shift\ndone\nexec "$@"\n', ["sh", "-c", "echo ran && false"])
    assert result.stdout.splitlines() == ["env", "ran"]
    assert result.returncode == 2


@pytest.mark.parametrize("env, lines", [({"LOCAL": "1"}, ["local"]), ({"SLURM_JOB_ID": "1"}, ["env", "env", "local"])])
def test_cpu_local_modes_skip_srun(tmp_path: Path, env: dict[str, str], lines: list[str]) -> None:
    result = run_cpu(tmp_path, "echo srun\n", ["echo", "local"], **env)
    assert result.stdout.splitlines() == lines
    assert result.returncode == 0


@pytest.mark.parametrize("args", [[], ["--cpus", "4", "true"]])
def test_cpu_rejects_missing_command_and_flags(tmp_path: Path, args: list[str]) -> None:
    result = run_cpu(tmp_path, "echo srun\n", args)
    assert result.stdout == ""
    assert "usage" in result.stderr
    assert result.returncode == 1


def test_cpu_local_keeps_stdin(tmp_path: Path) -> None:
    result = run_cpu(tmp_path, "exit 99\n", ["cat"], stdin="hi\n", LOCAL="1")
    assert (result.returncode, result.stdout) == (0, "hi\n")


def test_cpu_runs_locally_when_srun_missing(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    script = tmp_path / "scripts/allocate-cpu.sh"
    shutil.copy(Path(__file__).resolve().parents[1] / "scripts/allocate-cpu.sh", script)
    clean_bin = tmp_path / "bin"
    clean_bin.mkdir()
    for tool in ("bash", "dirname", "echo", "readlink", "timeout"):
        target = shutil.which(tool)
        assert target is not None
        (clean_bin / tool).symlink_to(target)
    result = subprocess.run([str(clean_bin / "bash"), str(script), "echo", "local"], env={"PATH": str(clean_bin), "SLURM_JOB_ID": "", "LOCAL": ""}, capture_output=True, text=True)
    assert (result.returncode, result.stdout.splitlines()) == (0, ["local"])


def _run_gpu_pool(tmp_path: Path, srun: str, args: list[str], **env: str) -> subprocess.CompletedProcess[str]:
    (tmp_path / "scripts").mkdir(exist_ok=True)
    script = tmp_path / "scripts/allocate-gpu-pool.sh"
    shutil.copy(Path(__file__).resolve().parents[1] / "scripts/allocate-gpu-pool.sh", script)
    for path, body in {tmp_path / "srun": srun, tmp_path / "salloc": "echo unexpected salloc >&2\nexit 99\n", tmp_path / "scripts/setup-env.sh": 'ENV_SH_RAN=1 exec "$@"\n'}.items():
        path.write_text(f"#!/bin/sh\n{body}")
        path.chmod(0o755)
    run_env = {k: v for k, v in os.environ.items() if k not in {"TINY_HARNESS_GPU_POOL_MEM", "SLURM_GPU_PARTITION", "TINY_HARNESS_PROJECT_ROOT"}} | {"PATH": f"{tmp_path}:{os.environ['PATH']}", "SLURM_JOB_ID": "", **env}
    return subprocess.run([script, *args], env=run_env, capture_output=True, text=True)


@pytest.mark.parametrize("code", [17, 75])
def test_gpu_pool_forwards_allocation(tmp_path: Path, code: int) -> None:
    srun = f'printf "%s\\n" "$SLURM_EXIT_IMMEDIATE" "$SLURM_EXIT_ERROR" "$TINY_HARNESS_GPU_POOL" "${{TINY_HARNESS_GPU_POOL_MEM-<unset>}}" "$@"\nexit {code}\n'
    setup_env = str((tmp_path / "scripts/setup-env.sh").resolve())
    result = _run_gpu_pool(tmp_path, srun, ["--", "echo", "two words"], TINY_HARNESS_GPU_POOL="1")
    assert result.returncode == code
    assert result.stdout.splitlines() == ["75", "75", "2", "<unset>", "--quit-on-interrupt", "--immediate=180", "-p", "gpu", "-N", "1", "--ntasks=1", "--gres=gpu:nvidia_a100_3g.20gb:2", "-c", "4", "--mem=128G", "-t", "0-02:00", setup_env, "sh", "-c", '"$@" || exit 2', "sh", "echo", "two words"]


@pytest.mark.parametrize("args, extra, partitions, gres, cpus, total_mem, count, tail", [(["--count", "1", "--", "echo", "ok"], {}, "gpu", "gpu:nvidia_a100_3g.20gb:1", "2", "64G", "1", ["echo", "ok"]), (["--model", "a100-80gb", "--count", "1", "--", "echo", "ok"], {}, "gpu", "gpu:nvidia_a100-sxm4-80gb:1", "2", "32G", "1", ["echo", "ok"]), (["--model", "a100-80gb", "--", "echo", "ok"], {}, "gpu", "gpu:nvidia_a100-sxm4-80gb:2", "4", "64G", "2", ["echo", "ok"]), (["--model", "a100-80gb", "--count", "4", "--", "echo", "ok"], {"SLURM_GPU_PARTITION": "custom_pool"}, "custom_pool", "gpu:nvidia_a100-sxm4-80gb:4", "8", "128G", "4", ["echo", "ok"]), (["--model", "h200", "--count", "1", "--", "echo", "ok"], {}, "gpu", "gpu:nvidia_h200:1", "2", "96G", "1", ["echo", "ok"]), (["--model", "h200", "--", "echo", "ok"], {}, "gpu", "gpu:nvidia_h200:2", "4", "192G", "2", ["echo", "ok"]), (["--count", "4", "--model", "h200", "--", "echo", "ok"], {}, "gpu", "gpu:nvidia_h200:4", "8", "384G", "4", ["echo", "ok"]), (["--model", "h100", "--", "echo", "ok"], {}, "gpu", "gpu:nvidia_h100_80gb_hbm3:2", "4", "128G", "2", ["echo", "ok"]), (["--count", "3", "--model", "a100-mig-5gb", "--", "echo", "ok"], {}, "gpu", "gpu:nvidia_a100_1g.5gb:3", "6", "48G", "3", ["echo", "ok"]), (["--model", "a40", "--count", "8", "--", "echo", "--count", "99"], {}, "gpu", "gpu:nvidia_a40:8", "16", "512G", "8", ["echo", "--count", "99"])])
def test_gpu_pool_profiles_and_counts(tmp_path: Path, args: list[str], extra: dict[str, str], partitions: str, gres: str, cpus: str, total_mem: str, count: str, tail: list[str]) -> None:
    srun = 'printf "%s\\n" "$SLURM_EXIT_IMMEDIATE" "$SLURM_EXIT_ERROR" "$TINY_HARNESS_GPU_POOL" "${TINY_HARNESS_GPU_POOL_MEM-<unset>}" "$@"\nexit 17\n'
    setup_env = str((tmp_path / "scripts/setup-env.sh").resolve())
    result = _run_gpu_pool(tmp_path, srun, args, **extra)
    assert result.returncode == 17
    assert result.stdout.splitlines() == ["75", "75", count, "<unset>", "--quit-on-interrupt", "--immediate=180", "-p", partitions, "-N", "1", "--ntasks=1", f"--gres={gres}", "-c", cpus, f"--mem={total_mem}", "-t", "0-02:00", setup_env, "sh", "-c", '"$@" || exit 2', "sh", *tail]


def test_gpu_pool_runs_driver_and_maps_command_failure(tmp_path: Path) -> None:
    setup_env = str((tmp_path / "scripts/setup-env.sh").resolve())
    srun = f'while [ "$1" != "{setup_env}" ]; do shift; done\nexec "$@"\n'
    cmd = ["sh", "-c", 'printf "%s|%s|%s|%s\\n" "$ENV_SH_RAN" "$TINY_HARNESS_GPU_POOL" "${TINY_HARNESS_GPU_POOL_MEM-<unset>}" "$1"', "sh", "two words"]
    ran = _run_gpu_pool(tmp_path, srun, ["--", *cmd])
    assert (ran.returncode, ran.stdout.splitlines()) == (0, ["1|2|<unset>|two words"])
    scaled = _run_gpu_pool(tmp_path, srun, ["--model", "a100-80gb", "--count", "4", "--", *cmd])
    assert (scaled.returncode, scaled.stdout.splitlines()) == (0, ["1|4|<unset>|two words"])
    for code in (7, 75):
        failed = _run_gpu_pool(tmp_path, srun, ["--", "sh", "-c", f"echo ran; exit {code}"])
        assert failed.returncode == 2
        assert failed.stdout.splitlines() == ["ran"]


@pytest.mark.parametrize("args, env", [([], {}), (["--"], {}), (["--", ""], {}), (["echo", "hi"], {}), (["--model", "h100", "echo", "hi"], {}), (["--model", "h100"], {}), (["--model"], {}), (["--count"], {}), (["--model", "--", "true"], {}), (["--count", "--", "true"], {}), (["--model", "", "--", "true"], {}), (["--model", "unknown", "--", "true"], {}), (["--model", "a100*", "--", "true"], {}), (["--model", r"h10\060", "--", "true"], {}), (["--count", "0", "--", "true"], {}), (["--count", "-1", "--", "true"], {}), (["--count", "02", "--", "true"], {}), (["--count", "abc", "--", "true"], {}), (["--model", "a100-20gb", "--count", "99999999999999999999", "--", "true"], {}), (["--model", "h200", "--count", "99999999999999999999", "--", "true"], {}), (["--gpus", "2", "--", "true"], {}), (["--max-num-seqs", "2", "--", "true"], {}), (["--cpus", "4", "--", "true"], {}), (["--duration", "0-00:30", "--", "true"], {}), (["--immediate", "5", "--", "true"], {}), (["--", "true"], {"SLURM_JOB_ID": "99"})])
def test_gpu_pool_rejects_invalid_args_and_slurm_jobs(tmp_path: Path, args: list[str], env: dict[str, str]) -> None:
    result = _run_gpu_pool(tmp_path, "echo srun\n", args, **env)
    assert result.returncode == 1
    assert result.stdout == ""
    assert result.stderr.strip() != ""


def _make_fake_lean(root: Path) -> Path:
    (root / "bin").mkdir(parents=True)
    (root / "lib/lean").mkdir(parents=True)
    (root / "bin/lean").write_text("#!/bin/sh\necho lean\n")
    (root / "bin/lean").chmod(0o755)
    (root / "lib/lean/Init.olean").write_bytes(b"init")
    return root


def test_setup_env_local_and_cache_overrides(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    script = repo / "scripts/setup-env.sh"
    (tmp_path / "srun").write_text("#!/bin/sh\nexit 0\n")
    (tmp_path / "srun").chmod(0o755)
    base = {k: v for k, v in os.environ.items() if k not in {"TINY_HARNESS_PROJECT_ROOT", "PADDLE_PDX_CACHE_HOME"}}
    blocked = subprocess.run([script, "true"], env={**base, "PATH": f"{tmp_path}:{os.environ['PATH']}", "SLURM_JOB_ID": "", "LOCAL": ""}, capture_output=True, text=True)
    assert blocked.returncode == 1 and "Slurm allocation" in blocked.stderr
    node_cache = tmp_path / "node-cache"
    pin = (repo / "lean-toolchain").read_text().strip()
    key = pin.replace("/", "--").replace(":", "---")
    elan = node_cache / f"elan-{key}-velvet-ce0dc5c4082d"
    _make_fake_lean(elan / "toolchains" / key)
    (elan / "ready").touch()
    venv_dir = node_cache / f"venv-{hashlib.sha256((repo / 'uv.lock').read_bytes()).hexdigest()[:16]}"
    venv_dir.mkdir(parents=True)
    (venv_dir / "ready").touch()
    env = {**base, "PATH": f"{tmp_path}:{os.environ['PATH']}", "SLURM_JOB_ID": "", "LOCAL": "1", "TINY_HARNESS_CACHE_DIR": str(node_cache), "ROOT": str(tmp_path / "root"), "CACHE": str(tmp_path / "custom-cache"), "HF_HOME": str(tmp_path / "custom-hf"), "UV_CACHE_DIR": str(tmp_path / "custom-uv")}
    ok = subprocess.run([script, "sh", "-c", 'printf "%s|%s|%s|%s|%s\\n" "$ROOT" "$CACHE" "$HF_HOME" "$UV_CACHE_DIR" "$PADDLE_PDX_CACHE_HOME"'], env=env, capture_output=True, text=True, check=True)
    assert ok.stdout.strip() == f"{tmp_path / 'root'}|{tmp_path / 'custom-cache'}|{tmp_path / 'custom-hf'}|{tmp_path / 'custom-uv'}|{tmp_path / 'custom-cache' / 'paddlex'}"
    override = subprocess.run([script, "sh", "-c", 'printf "%s\\n" "$PADDLE_PDX_CACHE_HOME"'], env=env | {"PADDLE_PDX_CACHE_HOME": str(tmp_path / "custom-pdx")}, capture_output=True, text=True, check=True)
    assert override.stdout.strip() == str(tmp_path / "custom-pdx")


def test_setup_env_stage_lean_uses_package_toolchain(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    installed = tmp_path / "share/tiny-harness"
    (installed / "scripts").mkdir(parents=True)
    shutil.copy(repo / "lean-toolchain", installed / "lean-toolchain")
    shutil.copy(repo / "scripts/setup-env.sh", installed / "scripts/setup-env.sh")
    (installed / "scripts/setup-env.sh").chmod(0o755)
    pin = (installed / "lean-toolchain").read_text().strip()
    key = pin.replace("/", "--").replace(":", "---")
    fake_lean = _make_fake_lean(tmp_path / "src-lean")
    node_cache = tmp_path / "node-cache"
    env = {**os.environ, "TINY_HARNESS_CACHE_DIR": str(node_cache), "TINY_HARNESS_PROJECT_ROOT": str(tmp_path / "unused")}
    result = subprocess.run([installed / "scripts/setup-env.sh", "--stage-lean", str(fake_lean)], env=env, capture_output=True, text=True, check=True)
    assert result.stdout.strip() == str(node_cache / f"elan-{key}" / "toolchains" / key)


def _stage_external_project(tmp_path: Path) -> tuple[Path, Path, Path]:
    repo = Path(__file__).resolve().parents[1]
    harness, caller, fake_bin = tmp_path / "harness", tmp_path / "caller", tmp_path / "bin"
    (harness / "scripts").mkdir(parents=True)
    caller.mkdir()
    fake_bin.mkdir()
    shutil.copy(repo / "lean-toolchain", harness / "lean-toolchain")
    for name in ("allocate-cpu.sh", "allocate-gpu.sh", "allocate-gpu-pool.sh", "setup-env.sh"):
        shutil.copy(repo / "scripts" / name, harness / "scripts" / name)
        (harness / "scripts" / name).chmod(0o555)
    (caller / "uv.lock").write_text("caller-lock-v1\n")
    (caller / "pyproject.toml").write_text("[project]\nname = 'caller'\nversion = '0.1.0'\n")
    srun = fake_bin / "srun"
    srun.write_text('#!/bin/sh\nprintf "%s\\n" "$PWD" "$@"\n')
    srun.chmod(0o755)
    return harness, caller, fake_bin


def test_external_project_root_allocation_scripts(tmp_path: Path) -> None:
    harness, caller, fake_bin = _stage_external_project(tmp_path)
    setup_env = str((harness / "scripts/setup-env.sh").resolve())
    env = {k: v for k, v in os.environ.items() if k not in {"SLURM_CPU_PARTITION", "SLURM_GPU_PARTITION", "TINY_HARNESS_GPU_POOL_MEM"}}
    env |= {"PATH": f"{fake_bin}:{os.environ['PATH']}", "SLURM_JOB_ID": "", "LOCAL": "", "TINY_HARNESS_PROJECT_ROOT": str(caller)}
    (harness / "scripts").chmod(0o555)
    harness.chmod(0o555)
    try:
        cases = [(harness / "scripts/allocate-cpu.sh", ["true"]), (harness / "scripts/allocate-gpu.sh", ["--model", "a100-80gb", "true"]), (harness / "scripts/allocate-gpu-pool.sh", ["--", "true"])]
        for script, args in cases:
            res = subprocess.run([script, *args], cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
            lines = res.stdout.splitlines()
            assert lines[0] == str(caller.resolve()) and setup_env in lines
    finally:
        harness.chmod(0o755)
        (harness / "scripts").chmod(0o755)


def test_external_project_root_setup_env_pin_and_fallback(tmp_path: Path) -> None:
    harness, caller, fake_bin = _stage_external_project(tmp_path)
    node_cache = tmp_path / "node-cache"
    venv_dir = node_cache / f"venv-{hashlib.sha256((caller / 'uv.lock').read_bytes()).hexdigest()[:16]}"
    venv_dir.mkdir(parents=True)
    (venv_dir / "ready").touch()
    harness_pin = (harness / "lean-toolchain").read_text().strip()
    caller_pin = "leanprover/lean4:v4.99.0"
    for pin in (harness_pin, caller_pin):
        key = pin.replace("/", "--").replace(":", "---")
        elan = node_cache / f"elan-{key}-velvet-ce0dc5c4082d"
        _make_fake_lean(elan / "toolchains" / key)
        (elan / "ready").touch()
    env = {**os.environ, "PATH": f"{fake_bin}:{os.environ['PATH']}", "SLURM_JOB_ID": "", "LOCAL": "1", "TINY_HARNESS_CACHE_DIR": str(node_cache), "ROOT": str(tmp_path / "root"), "TINY_HARNESS_PROJECT_ROOT": str(caller)}
    cmd = [harness / "scripts/setup-env.sh", "sh", "-c", 'printf "%s|%s|%s|%s\\n" "$PWD" "$UV_PROJECT_ENVIRONMENT" "$ELAN_HOME" "$PYTHONPATH"']
    fallback = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, check=True).stdout.strip().split("|")
    assert fallback[0] == str(caller.resolve()) and fallback[1] == str(venv_dir / "venv") and harness_pin.replace("/", "--").replace(":", "---") in fallback[2] and fallback[3].startswith(str(caller.resolve()))
    (caller / "lean-toolchain").write_text(f"{caller_pin}\n")
    override = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, check=True).stdout.strip().split("|")
    assert caller_pin.replace("/", "--").replace(":", "---") in override[2]


@pytest.mark.parametrize("bad_root", ["relative/path", "/nonexistent/tiny-harness-project"])
def test_external_project_root_rejects_invalid_paths(tmp_path: Path, bad_root: str) -> None:
    repo = Path(__file__).resolve().parents[1]
    srun = tmp_path / "srun"
    srun.write_text("#!/bin/sh\necho unexpected srun\nexit 99\n")
    srun.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "SLURM_JOB_ID": "", "LOCAL": "1", "TINY_HARNESS_PROJECT_ROOT": bad_root}
    cases = [(repo / "scripts/allocate-cpu.sh", ["true"]), (repo / "scripts/allocate-gpu.sh", ["--model", "a100-80gb", "true"]), (repo / "scripts/allocate-gpu-pool.sh", ["--", "true"]), (repo / "scripts/setup-env.sh", ["true"])]
    for script, args in cases:
        res = subprocess.run([script, *args], env=env, capture_output=True, text=True)
        assert res.returncode == 1 and "TINY_HARNESS_PROJECT_ROOT" in res.stderr and res.stdout == ""


def test_setup_env_auto_selects_gpu_paddle_venv(tmp_path: Path) -> None:
    repo = Path(__file__).resolve().parents[1]
    script = repo / "scripts/setup-env.sh"
    node_cache = tmp_path / "node-cache"
    pin = (repo / "lean-toolchain").read_text().strip()
    key = pin.replace("/", "--").replace(":", "---")
    elan = node_cache / f"elan-{key}-velvet-ce0dc5c4082d"
    _make_fake_lean(elan / "toolchains" / key)
    (elan / "ready").touch()
    lock_hash = hashlib.sha256((repo / "uv.lock").read_bytes()).hexdigest()[:16]
    for suffix in ("", "-gpu"):
        venv_dir = node_cache / f"venv-{lock_hash}{suffix}"
        venv_dir.mkdir(parents=True)
        (venv_dir / "ready").touch()
    base = {k: v for k, v in os.environ.items() if k not in {"SLURM_JOB_GPUS", "SLURM_STEP_GPUS", "CUDA_VISIBLE_DEVICES", "TINY_HARNESS_OCR_GPU", "TINY_HARNESS_PROJECT_ROOT"}}
    common = base | {"SLURM_JOB_ID": "", "LOCAL": "1", "TINY_HARNESS_CACHE_DIR": str(node_cache), "ROOT": str(tmp_path / "root")}
    cpu_out = subprocess.run([script, "sh", "-c", 'printf "%s\\n" "$UV_PROJECT_ENVIRONMENT"'], env=common, capture_output=True, text=True, check=True).stdout.strip()
    gpu_out = subprocess.run([script, "sh", "-c", 'printf "%s\\n" "$UV_PROJECT_ENVIRONMENT"'], env=common | {"SLURM_JOB_GPUS": "0"}, capture_output=True, text=True, check=True).stdout.strip()
    assert cpu_out == str(node_cache / f"venv-{lock_hash}" / "venv") and gpu_out == str(node_cache / f"venv-{lock_hash}-gpu" / "venv")
