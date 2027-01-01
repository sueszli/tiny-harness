import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import sysconfig
from contextlib import suppress
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import click


class OcrRuntime:
    _OCR_PYPDFIUM: str = "pypdfium2==5.10.1"
    _PADDLE_OCR: str = "paddleocr[doc-parser]==3.8.0"
    _PADDLE_GPU_WHEEL: str = "https://paddle-whl.cdn.bcebos.com/stable/cu126/paddlepaddle-gpu/paddlepaddle_gpu-3.2.1-cp312-cp312-linux_x86_64.whl"
    _PADDLE_CPU_PKG: str = "paddlepaddle==3.2.1"
    _SLURM_GPU_MODEL: str = "a100-20gb"
    _SLURM_CPUS: str = "2"

    @staticmethod
    def _check(condition: bool, msg: str) -> None:
        if not condition:
            assert condition, msg
            sys.exit(msg)

    @staticmethod
    def _validate_inputs(pdf: Path | str, output: Path | str, review_prompt: str, config: tuple[str, str, Path | str | None]) -> tuple[Path, Path, Path | None]:
        model, reasoning_effort, allocator = config
        OcrRuntime._check(isinstance(pdf, (str, Path)) and (not isinstance(pdf, str) or bool(pdf.strip())), "pdf must be a file path")
        OcrRuntime._check(isinstance(output, (str, Path)) and (not isinstance(output, str) or bool(output.strip())), "output must be a file path")
        pdf_path, out_path = Path(pdf), Path(output)
        OcrRuntime._check(pdf_path.is_file() and pdf_path.stat().st_size > 0, f"PDF file not found or empty: {pdf_path}")
        OcrRuntime._check(out_path.resolve() != pdf_path.resolve(), f"refusing to overwrite source PDF: {pdf_path.resolve()}")
        OcrRuntime._check(not (out_path.exists() and out_path.is_dir()), f"output path is a directory: {out_path}")
        OcrRuntime._check(isinstance(review_prompt, str) and bool(review_prompt.strip()), "review_prompt must be a non-empty string")
        OcrRuntime._check(isinstance(model, str) and bool(model.strip()), "OpenAI model must be a non-empty string")
        OcrRuntime._check(isinstance(reasoning_effort, str) and bool(reasoning_effort) and reasoning_effort == reasoning_effort.strip(), "OpenAI reasoning_effort must be a non-empty string")
        if allocator is None:
            return pdf_path, out_path, None
        OcrRuntime._check(isinstance(allocator, (str, Path)) and (not isinstance(allocator, str) or bool(allocator.strip())), "allocator must be a file path")
        alloc_path = Path(allocator)
        OcrRuntime._check(not (alloc_path.exists() and alloc_path.is_dir()), f"allocator path is a directory: {alloc_path}")
        return pdf_path, out_path, alloc_path.resolve()

    @staticmethod
    def _has_runtime() -> bool:
        for mod in ("paddle", "paddleocr", "pypdfium2"):
            if mod in sys.modules and sys.modules[mod] is None:
                return False
            if mod not in sys.modules and find_spec(mod) is None:
                return False
        return True

    @staticmethod
    def _is_executable_file(path: Path) -> bool:
        return path.is_file() and os.access(path, os.X_OK)

    @staticmethod
    def _default_allocator() -> Path | None:
        source = Path(__file__).resolve().parents[2]
        candidates = (source / "scripts/allocate-gpu.sh", source / "share/tiny-harness/scripts/allocate-gpu.sh", Path(sysconfig.get_path("data")) / "share/tiny-harness/scripts/allocate-gpu.sh", Path(sys.prefix) / "share/tiny-harness/scripts/allocate-gpu.sh")
        for candidate in candidates:
            if OcrRuntime._is_executable_file(candidate):
                return candidate
        with suppress(importlib.metadata.PackageNotFoundError):
            for entry in importlib.metadata.distribution("tiny-harness").files or ():
                if entry.parts[-3:] == ("tiny-harness", "scripts", "allocate-gpu.sh") and OcrRuntime._is_executable_file(found := Path(str(entry.locate())).resolve()):
                    return found
        return None

    @staticmethod
    def _tiny_harness_req() -> str:
        dist = importlib.metadata.distribution("tiny-harness")
        if raw := dist.read_text("direct_url.json"):
            data = json.loads(raw)
            url = data["url"]
            sub = f"#subdirectory={data['subdirectory']}" if data.get("subdirectory") else ""
            if vcs := data.get("vcs_info"):
                rev = vcs.get("commit_id") or vcs.get("requested_revision")
                return f"tiny-harness @ {vcs['vcs']}+{url}" + (f"@{rev}" if rev else "") + sub
            return f"tiny-harness @ {url}{sub}"
        return f"tiny-harness=={dist.version}"

    @staticmethod
    def _project_args() -> list[str]:
        repo = Path(__file__).resolve().parents[2]
        if (repo / "pyproject.toml").is_file() and (repo / "uv.lock").is_file():
            return ["--project", str(repo), "--frozen"]
        return ["--no-project", "--with", OcrRuntime._tiny_harness_req()]

    @staticmethod
    def _worker_module_args(pdf: Path, output: Path, review_prompt: str, reviewer: tuple[str, str]) -> list[str]:
        model, reasoning_effort = reviewer
        return ["-m", "tiny_harness.utils.ocr_runtime", f"--model={model}", f"--reasoning-effort={reasoning_effort}", f"--review-prompt={review_prompt}", "--", str(pdf.resolve()), str(output.resolve())]

    @staticmethod
    def _worker_command(pdf: Path, output: Path, review_prompt: str, config: tuple[str, str, bool]) -> list[str]:
        model, reasoning_effort, gpu = config
        module_args = OcrRuntime._worker_module_args(pdf, output, review_prompt, (model, reasoning_effort))
        if ocr_python := os.environ.get("OCR_PYTHON", "").strip():
            return [ocr_python, *module_args]
        wheel = os.environ.get("PADDLE_WHEEL") or OcrRuntime._PADDLE_GPU_WHEEL
        paddle_pkg = f"paddlepaddle-gpu @ {wheel}" if gpu else OcrRuntime._PADDLE_CPU_PKG
        return ["uv", "run", "--python", "3.12", *OcrRuntime._project_args(), "--with", OcrRuntime._OCR_PYPDFIUM, "--with", OcrRuntime._PADDLE_OCR, "--with", paddle_pkg, "--", "python", *module_args]

    @staticmethod
    def _worker_env(*, gpu: bool) -> dict[str, str]:
        keep_sync = bool(os.environ.get("UV_PROJECT_ENVIRONMENT"))
        env = {k: v for k, v in os.environ.items() if keep_sync or k != "UV_NO_SYNC"}
        return env if gpu else env | {"CUDA_VISIBLE_DEVICES": ""}

    @staticmethod
    def _run_worker(pdf: Path, output: Path, review_prompt: str, config: tuple[str, str, Path | None]) -> None:
        model, reasoning_effort, allocator = config
        device = os.environ.get("PADDLE_DEVICE", "")
        alloc = allocator if allocator is not None else OcrRuntime._default_allocator()
        if device != "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES"):
            cmd, env = OcrRuntime._worker_command(pdf, output, review_prompt, (model, reasoning_effort, True)), OcrRuntime._worker_env(gpu=True)
        elif device != "cpu" and not os.environ.get("SLURM_JOB_ID") and alloc is not None and OcrRuntime._is_executable_file(alloc) and shutil.which("srun"):
            cmd = [str(alloc), "--model", OcrRuntime._SLURM_GPU_MODEL, "--cpus", OcrRuntime._SLURM_CPUS, "--", "env", "-C", os.getcwd(), *OcrRuntime._worker_command(pdf, output, review_prompt, (model, reasoning_effort, True))]
            env = OcrRuntime._worker_env(gpu=True)
        else:
            use_gpu = device.startswith("gpu")
            cmd, env = OcrRuntime._worker_command(pdf, output, review_prompt, (model, reasoning_effort, use_gpu)), OcrRuntime._worker_env(gpu=use_gpu)
        subprocess.run(cmd, env=env, stdout=2, check=True)
        OcrRuntime._check(output.is_file(), f"OCR worker did not write {output}")

    @staticmethod
    def run_in_process(pdf: Path | str, output: Path | str, *, review_prompt: str, model: str, reasoning_effort: str) -> Path:
        pdf_path, out_path, _ = OcrRuntime._validate_inputs(pdf, output, review_prompt, (model, reasoning_effort, None))
        pdf_ocr: Any = import_module("tiny_harness.utils.ocr").PdfOcr
        openai_cls: Any = import_module("tiny_harness.llms.openai").Openai
        with openai_cls(model=model, reasoning_effort=reasoning_effort) as reviewer:
            return Path(pdf_ocr(pdf_path, out_path, reviewer=reviewer, review_prompt=review_prompt))

    def __new__(cls, pdf: Path | str, output: Path | str, *, review_prompt: str, model: str, reasoning_effort: str, allocator: Path | str | None = None) -> Path:
        pdf_path, out_path, alloc_path = cls._validate_inputs(pdf, output, review_prompt, (model, reasoning_effort, allocator))
        if os.environ.get("OCR_PYTHON", "").strip() or not cls._has_runtime():
            cls._run_worker(pdf_path, out_path, review_prompt, (model, reasoning_effort, alloc_path))
            return out_path
        return cls.run_in_process(pdf_path, out_path, review_prompt=review_prompt, model=model, reasoning_effort=reasoning_effort)


@click.command(context_settings={"help_option_names": ["-h", "--help"]})
@click.option("--model", required=True, type=str)
@click.option("--reasoning-effort", required=True, type=str)
@click.option("--review-prompt", required=True, type=str)
@click.argument("pdf", type=click.Path(path_type=Path))
@click.argument("output", type=click.Path(path_type=Path))
def main(pdf: Path, output: Path, model: str, reasoning_effort: str, review_prompt: str) -> None:
    OcrRuntime.run_in_process(pdf, output, review_prompt=review_prompt, model=model, reasoning_effort=reasoning_effort)


if __name__ == "__main__":
    main(standalone_mode=False)
