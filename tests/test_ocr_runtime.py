import importlib.metadata
import json
import shutil
import subprocess
import sys
import sysconfig
import venv
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import httpx2
import openai
import pytest
from PIL import Image

import tiny_harness.llms.openai as tiny_openai
import tiny_harness.utils.ocr_runtime as ocr_runtime
from tiny_harness.tools.tool import discover_tools
from tiny_harness.utils.ocr_runtime import OcrRuntime


def _make_pdf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"%PDF-1.4\n")
    return path


def _ocr_response_payload(text: str, model: str = "gpt-6.3-astra") -> dict[str, Any]:
    return {"id": "resp_ocr", "created_at": 0.0, "model": model, "object": "response", "parallel_tool_calls": False, "tool_choice": "none", "tools": [], "status": "completed", "output": [{"id": "msg_1", "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": text, "annotations": []}]}], "usage": {"input_tokens": 10, "input_tokens_details": {"cached_tokens": 0}, "output_tokens": 5, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 15}}


def _assert_ocr_openai_requests(reqs: list[dict[str, Any]], token: str, target: str, reviewer: tuple[str, str]) -> None:
    model, effort = reviewer
    assert len(reqs) == 2
    for req in reqs:
        assert req["url"] == "https://api.openai.com/v1/responses" and req["headers"].get("authorization") == f"Bearer {token}"
        body = req["body"]
        assert body["model"] == model and body["reasoning"] == {"effort": effort} and body["store"] is False and body["text"]["format"]["type"] == "json_schema"
    encoded_target = json.dumps(json.dumps(target))[1:-1]
    assert isinstance(reqs[0]["body"]["input"], str) and encoded_target in reqs[0]["body"]["input"]
    verify_input = reqs[1]["body"]["input"]
    assert isinstance(verify_input, list) and len(verify_input) == 1 and verify_input[0]["role"] == "user"
    parts = verify_input[0]["content"]
    assert any(p.get("type") == "input_text" and encoded_target in p["text"] for p in parts)
    assert any(p.get("type") == "input_text" and "Rendered image: page 1" in p["text"] for p in parts)
    assert any(p.get("type") == "input_image" and p["image_url"].startswith("data:image/png;base64,") for p in parts)


def _install_fake_in_process_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    img = Image.new("RGB", (40, 40), (255, 255, 255))
    page = SimpleNamespace(get_width=lambda: 40.0, render=lambda **_kw: SimpleNamespace(to_pil=lambda: img, close=lambda: None), close=lambda: None)
    doc = MagicMock()
    doc.__len__.return_value, doc.__getitem__.side_effect = 1, [page].__getitem__
    paddle = SimpleNamespace(device=SimpleNamespace(is_compiled_with_cuda=Mock(return_value=False), cuda=SimpleNamespace(device_count=Mock(return_value=0))))
    res = {"page_index": 0, "width": 40, "height": 40, "parsing_res_list": [{"block_label": "text", "block_bbox": [0, 0, 20, 20], "block_content": "Theorem 2: f(x) = x + 1."}]}
    for name, mod in (("paddle", paddle), ("pypdfium2", SimpleNamespace(PdfDocument=lambda _p: doc)), ("paddleocr", SimpleNamespace(PaddleOCRVL=lambda **_kw: SimpleNamespace(predict_iter=lambda _p: iter([SimpleNamespace(json={"res": res})]))))):
        monkeypatch.setitem(sys.modules, name, mod)


def _setup_worker_case(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    for var in ("PADDLE_DEVICE", "CUDA_VISIBLE_DEVICES", "PADDLE_WHEEL", "OCR_PYTHON", "SLURM_JOB_ID", "UV_NO_SYNC", "UV_PROJECT_ENVIRONMENT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-worker-env")
    for mod in ("paddle", "paddleocr", "pypdfium2"):
        monkeypatch.setitem(sys.modules, mod, None)
    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/srun" if cmd == "srun" and case.startswith("slurm_") else None)
    env_by_case = {"cpu": {"PADDLE_DEVICE": "cpu"}, "gpu_visible": {"CUDA_VISIBLE_DEVICES": "0"}, "gpu_device": {"PADDLE_DEVICE": "gpu:0"}, "slurm_cpu": {"SLURM_JOB_ID": "12345"}, "wheel_override": {"CUDA_VISIBLE_DEVICES": "0", "PADDLE_WHEEL": "https://example.invalid/custom.whl"}, "ocr_python": {"OCR_PYTHON": "/opt/ocr/bin/python"}, "uv_no_sync_drop": {"UV_NO_SYNC": "1"}, "uv_no_sync_keep": {"UV_NO_SYNC": "1", "UV_PROJECT_ENVIRONMENT": "/tmp/fake-venv"}}
    for key, val in env_by_case.get(case, {}).items():
        monkeypatch.setenv(key, val)


def _stage_ocr_python_venv(tmp_path: Path, model: str) -> tuple[Path, Path]:
    ocr_venv, req_log = tmp_path / "ocr_venv", tmp_path / "openai_reqs.json"
    venv.create(ocr_venv, symlinks=True, with_pip=False)
    ocr_py = ocr_venv / "bin" / "python"
    site = next(ocr_venv.glob("lib/python*/site-packages"))
    repo = Path(__file__).resolve().parents[1]
    shutil.copytree(repo / "tiny_harness", site / "tiny_harness", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    paths = list(dict.fromkeys([sysconfig.get_path("purelib"), sysconfig.get_path("platlib")]))
    (site / "deps.pth").write_text("\n".join(paths) + "\n", encoding="utf-8")
    (site / "paddle.py").write_text("class _C:\n    @staticmethod\n    def device_count(): return 0\nclass device:\n    cuda = _C\n    @staticmethod\n    def is_compiled_with_cuda(): return False\n", encoding="utf-8")
    (site / "pypdfium2.py").write_text("from PIL import Image\nclass _Bmp:\n    def to_pil(self): return Image.new('RGB', (40, 40), (255, 255, 255))\n    def close(self): pass\nclass _Page:\n    def get_width(self): return 40.0\n    def render(self, **kw): return _Bmp()\n    def close(self): pass\nclass PdfDocument:\n    def __init__(self, p): pass\n    def __len__(self): return 1\n    def __getitem__(self, i): return _Page()\n    def close(self): pass\n", encoding="utf-8")
    (site / "paddleocr.py").write_text("from types import SimpleNamespace\nclass PaddleOCRVL:\n    def __init__(self, **kw): print('noisy paddle init')\n    def predict_iter(self, p):\n        print('noisy paddle predict')\n        res = {'page_index': 0, 'width': 40, 'height': 40, 'parsing_res_list': [{'block_label': 'text', 'block_bbox': [0, 0, 20, 20], 'block_content': 'Theorem 2: f(x) = x + 1.'}]}\n        return iter([SimpleNamespace(json={'res': res})])\n", encoding="utf-8")
    payloads = [_ocr_response_payload(json.dumps({"status": "found", "target_block_ids": ["p1b1"], "context_block_ids": [], "reason": "matched"}), model=model), _ocr_response_payload(json.dumps({"status": "ok", "edits": [], "notes": ""}), model=model)]
    hook = f"import json\nfrom pathlib import Path\nimport httpx2, openai as _sdk, tiny_harness.llms.openai as _mod\nassert Path(_mod.__file__).resolve().is_relative_to(Path({str(ocr_venv)!r}).resolve())\n_LOG, _REPLIES = Path({str(req_log)!r}), {payloads!r}\ndef _handler(r):\n    prev = json.loads(_LOG.read_text(encoding='utf-8')) if _LOG.exists() else []\n    prev.append({{'url': str(r.url), 'headers': {{k.lower(): v for k, v in r.headers.items()}}, 'body': json.loads(r.content.decode())}})\n    _LOG.write_text(json.dumps(prev), encoding='utf-8')\n    return httpx2.Response(200, json=_REPLIES[len(prev) - 1])\n_mod.OpenAIClient = lambda **kw: _sdk.OpenAI(**kw, http_client=httpx2.Client(transport=httpx2.MockTransport(_handler)))\n"
    (site / "sitecustomize.py").write_text(hook, encoding="utf-8")
    return ocr_py, req_log


def test_lazy_imports_and_tool_discovery() -> None:
    check = "import sys\nimport tiny_harness.utils.ocr_runtime\nblocked = ('paddle', 'paddleocr', 'pypdfium2', 'openai', 'httpx2', 'tiny_harness.llms.openai', 'tiny_harness.utils.ocr', 'tiny_harness.sandbox')\nassert not [m for m in blocked if m in sys.modules]\n"
    proc = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert all(tool.__module__ != "tiny_harness.utils.ocr_runtime" for tool in discover_tools())


@pytest.mark.parametrize(("model", "effort"), [("gpt-6.3-astra", "low"), ("gpt-5.4", "medium")])
def test_ocr_runtime_in_process_uses_supplied_openai_model_and_effort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], model: str, effort: str) -> None:
    pdf, out = _make_pdf(tmp_path / "paper.pdf"), tmp_path / "out.md"
    _install_fake_in_process_ocr(monkeypatch)
    monkeypatch.delenv("OCR_PYTHON", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-ocr-inproc")
    replies = iter([_ocr_response_payload(json.dumps({"status": "found", "target_block_ids": ["p1b1"], "context_block_ids": [], "reason": "matched"}), model=model), _ocr_response_payload(json.dumps({"status": "ok", "edits": [], "notes": ""}), model=model)])
    reqs: list[dict[str, Any]] = []
    handler = lambda r: (reqs.append({"url": str(r.url), "headers": {k.lower(): v for k, v in r.headers.items()}, "body": json.loads(r.content.decode())}), httpx2.Response(200, json=next(replies)))[1]
    monkeypatch.setattr(tiny_openai, "OpenAIClient", lambda **kw: openai.OpenAI(**kw, http_client=httpx2.Client(transport=httpx2.MockTransport(handler))))
    target = "  Theorem 2\n"
    assert OcrRuntime(pdf, out, review_prompt=target, model=model, reasoning_effort=effort) == out
    assert capsys.readouterr().out == ""
    text = out.read_text(encoding="utf-8")
    assert "<!-- page 1 -->" in text and "Theorem 2: f(x) = x + 1." in text
    _assert_ocr_openai_requests(reqs, "sk-test-ocr-inproc", target, (model, effort))


def _assert_worker_case(case: str, cmd: list[str], kw: dict[str, Any], ctx: tuple[Path, Path]) -> None:
    work, custom_alloc = ctx
    match case:
        case "ocr_python":
            assert cmd[0] == "/opt/ocr/bin/python"
        case "slurm_gpu" | "slurm_custom_allocator":
            expected_alloc = str(custom_alloc.resolve()) if case == "slurm_custom_allocator" else str(Path(__file__).resolve().parents[1] / "scripts/allocate-gpu.sh")
            assert cmd[:8] == [expected_alloc, "--model", "a100-20gb", "--cpus", "2", "--", "env", "-C"] and cmd[8] == str(work.resolve()) and "--project" in cmd and "--frozen" in cmd and any("paddlepaddle-gpu @" in a for a in cmd)
        case "gpu_visible" | "gpu_device" | "wheel_override":
            assert "--project" in cmd and "--frozen" in cmd and any("paddlepaddle-gpu @" in a for a in cmd) and (case != "wheel_override" or any("custom.whl" in a for a in cmd))
        case "uv_no_sync_drop" | "uv_no_sync_keep":
            assert ("UV_NO_SYNC" in kw["env"]) == (case == "uv_no_sync_keep") and "paddlepaddle==3.2.1" in cmd
        case _:
            assert "--project" in cmd and "--frozen" in cmd and "paddlepaddle==3.2.1" in cmd and kw["env"]["CUDA_VISIBLE_DEVICES"] == "" and not cmd[0].endswith("allocate-gpu.sh")


@pytest.mark.parametrize("case", ["cpu", "gpu_visible", "gpu_device", "slurm_gpu", "slurm_custom_allocator", "slurm_missing_allocator", "slurm_cpu", "wheel_override", "ocr_python", "leading_dash", "uv_no_sync_drop", "uv_no_sync_keep"])
def test_ocr_runtime_worker_commands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    work = tmp_path / "work"
    pdf = _make_pdf(work / ("-paper.pdf" if case == "leading_dash" else "paper.pdf"))
    out = work / "out.md"
    monkeypatch.chdir(work)
    _setup_worker_case(monkeypatch, case)
    custom_alloc = tmp_path / "custom-allocate-gpu.sh"
    custom_alloc.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    custom_alloc.chmod(0o755)
    allocator = {"slurm_custom_allocator": custom_alloc, "slurm_missing_allocator": tmp_path / "missing-alloc.sh"}.get(case)
    seen: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: (seen.append((cmd, kw)), out.write_text("<!-- page 1 -->\n\nok\n", encoding="utf-8"), subprocess.CompletedProcess(cmd, 0))[2])
    target = "--help\n-x = 1" if case == "leading_dash" else "  Theorem 2\n"
    assert OcrRuntime(Path(pdf.name), Path(out.name), review_prompt=target, model="gpt-6.3-astra", reasoning_effort="low", allocator=allocator) == Path(out.name) and len(seen) == 1
    cmd, kw = seen[0]
    m_idx = cmd.index("-m")
    assert cmd[m_idx:] == ["-m", "tiny_harness.utils.ocr_runtime", "--model=gpt-6.3-astra", "--reasoning-effort=low", f"--review-prompt={target}", "--", str(pdf.resolve()), str(out.resolve())]
    assert "-c" not in cmd and not any("sys.path" in arg for arg in cmd) and kw["stdout"] == 2 and kw["check"] is True and kw["env"]["OPENAI_API_KEY"] == "sk-test-worker-env"
    _assert_worker_case(case, cmd, kw, (work, custom_alloc))


@pytest.mark.parametrize(("direct_url", "expected_req"), [(json.dumps({"url": "https://github.com/org/tiny-harness.git", "vcs_info": {"vcs": "git", "commit_id": "abc123", "requested_revision": "main"}}), "tiny-harness @ git+https://github.com/org/tiny-harness.git@abc123"), (json.dumps({"url": "https://github.com/org/tiny-harness.git", "vcs_info": {"vcs": "git", "requested_revision": "main"}}), "tiny-harness @ git+https://github.com/org/tiny-harness.git@main"), (json.dumps({"url": "https://github.com/org/mono.git", "subdirectory": "pkg", "vcs_info": {"vcs": "git", "commit_id": "def456"}}), "tiny-harness @ git+https://github.com/org/mono.git@def456#subdirectory=pkg"), (json.dumps({"url": "file:///opt/tiny-harness"}), "tiny-harness @ file:///opt/tiny-harness"), (None, "tiny-harness==0.1.0")])
def test_ocr_runtime_no_project_distribution_and_installed_allocator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, direct_url: str | None, expected_req: str) -> None:
    pdf, out = _make_pdf(tmp_path / "paper.pdf"), tmp_path / "out.md"
    fake_mod = tmp_path / "site-packages/tiny_harness/utils/ocr_runtime.py"
    fake_alloc = tmp_path / "installed/share/tiny-harness/scripts/allocate-gpu.sh"
    fake_alloc.parent.mkdir(parents=True)
    fake_alloc.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_alloc.chmod(0o755)
    fake_entry = SimpleNamespace(parts=("share", "tiny-harness", "scripts", "allocate-gpu.sh"), locate=lambda: fake_alloc)
    fake_dist = SimpleNamespace(version="0.1.0", files=[fake_entry], read_text=lambda name: direct_url if name == "direct_url.json" else None)
    _setup_worker_case(monkeypatch, "slurm_gpu")
    monkeypatch.setattr(ocr_runtime, "__file__", str(fake_mod))
    monkeypatch.setattr(sysconfig, "get_path", lambda _name: str(tmp_path / "empty-data"))
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "empty-prefix"))
    monkeypatch.setattr(importlib.metadata, "distribution", lambda _name: fake_dist)
    seen: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_kw: (seen.append(cmd), out.write_text("<!-- page 1 -->\n\nok\n", encoding="utf-8"), subprocess.CompletedProcess(cmd, 0))[2])
    assert OcrRuntime(pdf, out, review_prompt="Theorem 2", model="gpt-6.3-astra", reasoning_effort="low") == out and len(seen) == 1
    cmd = seen[0]
    assert cmd[0] == str(fake_alloc.resolve()) and "--no-project" in cmd and "--project" not in cmd and "--frozen" not in cmd
    assert cmd[cmd.index("--no-project") : cmd.index("--no-project") + 3] == ["--no-project", "--with", expected_req]


def test_ocr_runtime_worker_subprocess_ocr_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    model, effort = "gpt-6.3-astra", "low"
    ocr_py, req_log = _stage_ocr_python_venv(tmp_path, model)
    work = tmp_path / "other_cwd"
    pdf = _make_pdf(work / "-paper.pdf")
    monkeypatch.chdir(work)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setenv("OCR_PYTHON", str(ocr_py))
    monkeypatch.setenv("PADDLE_DEVICE", "cpu")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-worker-key")
    target = "  --help = Exact Target\n"
    out = Path("out.md")
    assert OcrRuntime(Path(pdf.name), out, review_prompt=target, model=model, reasoning_effort=effort) == out
    assert capsys.readouterr().out == ""
    text = (work / out).read_text(encoding="utf-8")
    assert "<!-- page 1 -->" in text and "Theorem 2: f(x) = x + 1." in text
    _assert_ocr_openai_requests(json.loads(req_log.read_text(encoding="utf-8")), "sk-test-worker-key", target, (model, effort))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    fail_out = work / "fail.md"
    with pytest.raises(subprocess.CalledProcessError):
        OcrRuntime(pdf, fail_out, review_prompt=target, model=model, reasoning_effort=effort)
    assert not fail_out.exists()


def test_ocr_runtime_validation_and_error_surfacing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = _make_pdf(tmp_path / "paper.pdf")
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    out_dir = tmp_path / "out_dir"
    out_dir.mkdir()
    with monkeypatch.context() as ctx:
        ctx.setattr(subprocess, "run", Mock(side_effect=AssertionError("must not spawn worker on invalid inputs")))
        bad_calls: list[tuple[tuple[Any, Any], dict[str, Any], str]] = [((tmp_path / "missing.pdf", tmp_path / "o.md"), {"review_prompt": "T", "model": "m", "reasoning_effort": "low"}, "not found or empty"), ((empty, tmp_path / "o.md"), {"review_prompt": "T", "model": "m", "reasoning_effort": "low"}, "not found or empty"), ((pdf, pdf), {"review_prompt": "T", "model": "m", "reasoning_effort": "low"}, "refusing to overwrite"), ((pdf, out_dir), {"review_prompt": "T", "model": "m", "reasoning_effort": "low"}, "output path is a directory"), ((pdf, tmp_path / "o.md"), {"review_prompt": "   ", "model": "m", "reasoning_effort": "low"}, "review_prompt"), ((pdf, tmp_path / "o.md"), {"review_prompt": "T", "model": "  ", "reasoning_effort": "low"}, "OpenAI model"), ((pdf, tmp_path / "o.md"), {"review_prompt": "T", "model": "m", "reasoning_effort": " low "}, "reasoning_effort"), ((pdf, tmp_path / "o.md"), {"review_prompt": "T", "model": "m", "reasoning_effort": "low", "allocator": "  "}, "allocator must be a file path"), ((pdf, tmp_path / "o.md"), {"review_prompt": "T", "model": "m", "reasoning_effort": "low", "allocator": out_dir}, "allocator path is a directory")]
        for args, kwargs, match in bad_calls:
            with pytest.raises(AssertionError, match=match):
                OcrRuntime(*args, **kwargs)
    _setup_worker_case(monkeypatch, "cpu")
    with monkeypatch.context() as ctx:
        ctx.setattr(subprocess, "run", lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0))
        with pytest.raises(AssertionError, match="OCR worker did not write"):
            OcrRuntime(pdf, tmp_path / "missing_out.md", review_prompt="Theorem 1", model="gpt-6.3-astra", reasoning_effort="low")
    opt_cli = subprocess.run([sys.executable, "-O", "-m", "tiny_harness.utils.ocr_runtime", "--model=m", "--reasoning-effort=low", "--review-prompt=T", "--", str(pdf), str(pdf)], capture_output=True, text=True, check=False)
    assert opt_cli.returncode != 0 and "refusing to overwrite source PDF" in opt_cli.stderr
    opt_api = subprocess.run([sys.executable, "-O", "-c", f"from tiny_harness.utils.ocr_runtime import OcrRuntime; OcrRuntime({str(pdf)!r}, {str(pdf)!r}, review_prompt='T', model='m', reasoning_effort='low')"], capture_output=True, text=True, check=False)
    assert opt_api.returncode != 0 and "refusing to overwrite source PDF" in opt_api.stderr
