import base64
import io
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock

import click
import pytest
from PIL import Image, ImageDraw

from tests import e2e_ocr
from tiny_harness.tools.tool import discover_tools
from tiny_harness.utils import ocr
from tiny_harness.utils.ocr import PdfOcr


def _fake_paddle(*, compiled: bool, count: int | Exception) -> Any:
    device_count = Mock(side_effect=count) if isinstance(count, Exception) else Mock(return_value=count)
    return SimpleNamespace(device=SimpleNamespace(is_compiled_with_cuda=Mock(return_value=compiled), cuda=SimpleNamespace(device_count=device_count)))


def _render_fake_page(img: Image.Image, record: Callable[[float], None], *, scale: float) -> Any:
    record(scale)
    return SimpleNamespace(to_pil=lambda: img, close=lambda: None)


def _make_fake_doc(pages: list[Any]) -> MagicMock:
    doc = MagicMock()
    doc.__len__.return_value = len(pages)
    doc.__getitem__.side_effect = pages.__getitem__
    return doc


def _fake_pypdfium2(images: list[Image.Image], page_width: float = 100.0) -> tuple[Any, list[float]]:
    scales: list[float] = []
    pages = [SimpleNamespace(get_width=lambda: page_width, render=lambda *, scale, im=img: _render_fake_page(im, scales.append, scale=scale), close=lambda: None) for img in images]
    return SimpleNamespace(PdfDocument=lambda _path: _make_fake_doc(pages)), scales


def _build_fake_pipeline(results: list[dict[str, Any]] | Exception, record: Callable[[dict[str, Any]], None], **kwargs: Any) -> Any:
    record(kwargs)
    if isinstance(results, Exception):
        return SimpleNamespace(predict_iter=Mock(side_effect=results))
    return SimpleNamespace(predict_iter=lambda _pdf: iter([SimpleNamespace(json={"res": item}) for item in results]))


def _fake_paddleocr(results: list[dict[str, Any]] | Exception) -> tuple[Any, list[dict[str, Any]]]:
    init_calls: list[dict[str, Any]] = []
    return SimpleNamespace(PaddleOCRVL=lambda **kwargs: _build_fake_pipeline(results, init_calls.append, **kwargs)), init_calls


def _install_fakes(monkeypatch: pytest.MonkeyPatch, *, paddle: Any, pypdfium2: Any, paddleocr: Any) -> None:
    monkeypatch.setitem(sys.modules, "paddle", paddle)
    monkeypatch.setitem(sys.modules, "pypdfium2", pypdfium2)
    monkeypatch.setitem(sys.modules, "paddleocr", paddleocr)


def _decode_inline_pngs(markdown: str) -> list[Image.Image]:
    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", markdown)
    assert links and all(link.startswith("data:image/png;base64,") for link in links)
    decoded: list[Image.Image] = []
    for payload in re.findall(r"data:image/png;base64,([A-Za-z0-9+/=]+)", markdown):
        with Image.open(io.BytesIO(base64.b64decode(payload))) as img:
            assert img.format == "PNG"
            decoded.append(img.convert("RGB"))
    return decoded


def _selected_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, paddle: Any, device: str) -> str:
    pdf = tmp_path / "dev.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    fake_pdfium, _ = _fake_pypdfium2([Image.new("RGB", (40, 40))])
    fake_ocr, init_calls = _fake_paddleocr([{"page_index": 0, "width": 40, "height": 40, "parsing_res_list": [{"block_label": "text", "block_bbox": [0, 0, 20, 20], "block_content": "ok"}]}])
    _install_fakes(monkeypatch, paddle=paddle, pypdfium2=fake_pdfium, paddleocr=fake_ocr)
    PdfOcr(pdf, tmp_path / "dev.md", device=device)
    return str(init_calls[-1]["device"])


def test_lazy_import_and_tool_discovery() -> None:
    for name in ("paddle", "paddleocr", "pypdfium2"):
        assert name not in sys.modules
    discovered = discover_tools()
    assert all(tool.__module__ != "tiny_harness.utils.ocr" for tool in discovered)


def test_resolve_device_auto_and_explicit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gpu2 = _fake_paddle(compiled=True, count=2)
    assert _selected_device(tmp_path, monkeypatch, gpu2, "cpu") == "cpu"
    assert _selected_device(tmp_path, monkeypatch, gpu2, "auto") == "gpu:0"
    assert _selected_device(tmp_path, monkeypatch, gpu2, "gpu") == "gpu:0"
    assert _selected_device(tmp_path, monkeypatch, gpu2, "gpu:1") == "gpu:1"
    with pytest.raises(AssertionError, match="not usable"):
        _selected_device(tmp_path, monkeypatch, gpu2, "gpu:2")
    cpu_only = _fake_paddle(compiled=False, count=0)
    assert _selected_device(tmp_path, monkeypatch, cpu_only, "auto") == "cpu"
    with pytest.raises(AssertionError, match="not usable"):
        _selected_device(tmp_path, monkeypatch, cpu_only, "gpu:0")
    assert _selected_device(tmp_path, monkeypatch, _fake_paddle(compiled=True, count=RuntimeError("no driver")), "auto") == "cpu"
    for bad in ("", "tpu", "cuda:0", "gpu:-1"):
        with pytest.raises(AssertionError, match="unsupported device"):
            _selected_device(tmp_path, monkeypatch, cpu_only, bad)


def test_no_silent_fallback_on_inference_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    fake_pdfium, _ = _fake_pypdfium2([Image.new("RGB", (100, 100), (255, 255, 255))])
    fake_ocr, init_calls = _fake_paddleocr(RuntimeError("CUDA OOM"))
    _install_fakes(monkeypatch, paddle=_fake_paddle(compiled=True, count=1), pypdfium2=fake_pdfium, paddleocr=fake_ocr)
    with pytest.raises(RuntimeError, match="CUDA OOM"):
        PdfOcr(pdf, device="auto")
    assert len(init_calls) == 1 and init_calls[0]["device"] == "gpu:0"
    assert not (tmp_path / "doc.md").exists()


def test_multipage_conversion_order_and_inline_pngs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    p1 = Image.new("RGB", (100, 100), (255, 255, 255))
    ImageDraw.Draw(p1).rectangle((0, 10, 99, 60), fill=(210, 20, 20))
    p2 = Image.new("RGB", (100, 100), (255, 255, 255))
    ImageDraw.Draw(p2).rectangle((20, 20, 80, 80), fill=(20, 60, 220))
    results = [{"page_index": None, "width": 100, "height": 100, "parsing_res_list": [{"block_label": "doc_title", "block_bbox": [0, 0, 50, 10], "block_content": "Main Title"}, {"block_label": "text", "block_bbox": [0, 10, 50, 20], "block_content": "Alpha body"}, {"block_label": "display_formula", "block_bbox": [0, 20, 50, 30], "block_content": "E = mc^2"}, {"block_label": "image", "block_bbox": [-5, 10, 105, 60], "block_content": ""}]}, {"page_index": 1, "width": 100, "height": 100, "parsing_res_list": [{"block_label": "table", "block_bbox": [0, 0, 80, 20], "block_content": "<table><tr><td>1</td></tr></table>"}, {"block_label": "chart", "block_bbox": [20, 20, 80, 80], "block_content": "Chart summary"}]}]
    fake_pdfium, scales = _fake_pypdfium2([p1, p2], page_width=50.0)
    fake_ocr, init_calls = _fake_paddleocr(results)
    _install_fakes(monkeypatch, paddle=_fake_paddle(compiled=False, count=0), pypdfium2=fake_pdfium, paddleocr=fake_ocr)
    monkeypatch.setenv("PADDLEOCR_LAYOUT_MODEL_DIR", "/models/layout")
    monkeypatch.setenv("PADDLEOCR_VL_MODEL_DIR", "/models/vl")
    out = PdfOcr(pdf)
    assert out == tmp_path / "paper.md"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["paper.md", "paper.pdf"]
    assert init_calls == [{"pipeline_version": "v1.8", "device": "cpu", "layout_detection_model_dir": "/models/layout", "vl_rec_model_dir": "/models/vl", "use_queues": False}]
    assert scales == [2.0, 2.0]
    text = out.read_text(encoding="utf-8")
    order = ["<!-- page 1 -->", "# Main Title", "Alpha body", "$$\nE = mc^2\n$$", "![image](data:image/png;base64,", "<!-- page 2 -->", "<table><tr><td>1</td></tr></table>", "![chart](data:image/png;base64,", "Chart summary"]
    positions = [text.index(token) for token in order]
    assert positions == sorted(positions)
    crops = _decode_inline_pngs(text)
    assert [crop.size for crop in crops] == [(100, 50), (60, 60)]
    assert crops[0].getpixel((50, 25)) == (210, 20, 20) and crops[1].getpixel((30, 30)) == (20, 60, 220)


def test_errors_missing_pages_and_source_protection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / "missing.pdf"
    with pytest.raises(AssertionError, match="not found or empty"):
        PdfOcr(missing, device="cpu")
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    with pytest.raises(AssertionError, match="not found or empty"):
        PdfOcr(empty, device="cpu")
    pdf = tmp_path / "source.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    with pytest.raises(AssertionError, match="refusing to overwrite source PDF"):
        PdfOcr(pdf, pdf, device="cpu")
    as_md = tmp_path / "source.md"
    as_md.write_bytes(b"%PDF-1.4\n")
    with pytest.raises(AssertionError, match="refusing to overwrite source PDF"):
        PdfOcr(as_md, device="cpu")
    fake_pdfium, _ = _fake_pypdfium2([Image.new("RGB", (50, 50)), Image.new("RGB", (50, 50))])
    fake_ocr, _ = _fake_paddleocr([{"page_index": 0, "width": 50, "height": 50, "parsing_res_list": [{"block_label": "text", "block_bbox": [0, 0, 10, 10], "block_content": "only page 1"}]}])
    _install_fakes(monkeypatch, paddle=_fake_paddle(compiled=False, count=0), pypdfium2=fake_pdfium, paddleocr=fake_ocr)
    with pytest.raises(AssertionError, match="missing pages \\[2\\]"):
        PdfOcr(pdf, device="cpu")
    assert not (tmp_path / "source.md").read_bytes().startswith(b"<!--")


def test_invalid_bbox_empty_content_and_missing_dep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = tmp_path / "bad.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    fake_pdfium, _ = _fake_pypdfium2([Image.new("RGB", (50, 50))])
    bad_box_ocr, _ = _fake_paddleocr([{"page_index": 0, "width": 50, "height": 50, "parsing_res_list": [{"block_label": "image", "block_bbox": [40, 40, 10, 10], "block_content": ""}]}])
    _install_fakes(monkeypatch, paddle=_fake_paddle(compiled=False, count=0), pypdfium2=fake_pdfium, paddleocr=bad_box_ocr)
    with pytest.raises(AssertionError, match="invalid bbox"):
        PdfOcr(pdf, device="cpu")
    empty_ocr, _ = _fake_paddleocr([{"page_index": 0, "width": 50, "height": 50, "parsing_res_list": []}])
    _install_fakes(monkeypatch, paddle=_fake_paddle(compiled=False, count=0), pypdfium2=fake_pdfium, paddleocr=empty_ocr)
    with pytest.raises(AssertionError, match="no content"):
        PdfOcr(pdf, device="cpu")
    monkeypatch.setattr(ocr.importlib, "import_module", Mock(side_effect=ModuleNotFoundError("No module named 'paddleocr'")))
    with pytest.raises(ModuleNotFoundError, match="paddleocr"):
        PdfOcr(pdf, device="cpu")


def test_cli_and_overwrite_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    pdf = tmp_path / "cli.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")
    out = tmp_path / "custom.md"
    fake_pdfium, _ = _fake_pypdfium2([Image.new("RGB", (40, 40))])
    fake_ocr, _ = _fake_paddleocr([{"page_index": 0, "width": 40, "height": 40, "parsing_res_list": [{"block_label": "text", "block_bbox": [0, 0, 20, 20], "block_content": "hello"}]}])
    _install_fakes(monkeypatch, paddle=_fake_paddle(compiled=False, count=0), pypdfium2=fake_pdfium, paddleocr=fake_ocr)
    ocr.main([str(pdf), "-o", str(out), "--device", "cpu"], standalone_mode=False)
    assert capsys.readouterr().out.strip() == str(out) and "hello" in out.read_text(encoding="utf-8")
    with pytest.raises(AssertionError, match="refusing to overwrite source PDF"):
        ocr.main([str(pdf), "-o", str(pdf), "--device", "cpu"], standalone_mode=False)
    assert pdf.read_bytes() == b"%PDF-1.4\n"
    with pytest.raises(click.MissingParameter, match="pdf"):
        ocr.main([], standalone_mode=False)
    with pytest.raises(click.NoSuchOption, match="--bogus"):
        ocr.main([str(pdf), "--bogus"], standalone_mode=False)


def test_e2e_smoke_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    smoke_dir = tmp_path / "smoke"
    synth_pdf = e2e_ocr.OcrSmoke.build_synthetic_pdf(smoke_dir / "synthetic.pdf")
    assert synth_pdf.is_file() and synth_pdf.stat().st_size > 1000
    synth_pdf.unlink()
    chart_img = Image.new("RGB", (100, 100), (255, 255, 255))
    ImageDraw.Draw(chart_img).rectangle((10, 10, 40, 90), fill=(220, 30, 30))
    ImageDraw.Draw(chart_img).rectangle((50, 10, 80, 90), fill=(30, 80, 225))
    buf = io.BytesIO()
    chart_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    synth_md = smoke_dir / "synthetic.md"
    synth_md.write_text(f"<!-- page 1 -->\n\nMARIGOLD COPPER\n\n<!-- page 2 -->\n\nLANTERN\n\n![chart](data:image/png;base64,{b64})\n", encoding="utf-8")
    assert e2e_ocr.OcrSmoke.verify_markdown(synth_md) == [(100, 100)]
    seen: list[tuple[str, str, Path | None, str | None]] = []
    monkeypatch.setattr(e2e_ocr, "OcrSmoke", lambda *, device="auto", generator="pillow", keep_dir=None, expect_device=None: seen.append((device, generator, keep_dir, expect_device)))
    e2e_ocr.main(["--device", "auto", "--expect-device", "gpu:0", "--generator", "pillow"], standalone_mode=False)
    assert seen == [("auto", "pillow", None, "gpu:0")]
    with pytest.raises(click.BadParameter, match=r"'latex' is not one of"):
        e2e_ocr.main(["--generator", "latex"], standalone_mode=False)
    with pytest.raises(click.NoSuchOption, match="--bogus"):
        e2e_ocr.main(["--bogus"], standalone_mode=False)


def test_e2e_smoke_device_spy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL", "1")
    p1 = Image.new("RGB", (100, 100), (255, 255, 255))
    p2 = Image.new("RGB", (100, 100), (255, 255, 255))
    ImageDraw.Draw(p2).rectangle((10, 10, 45, 90), fill=(220, 30, 30))
    ImageDraw.Draw(p2).rectangle((55, 10, 90, 90), fill=(30, 80, 225))
    results = [{"page_index": 0, "width": 100, "height": 100, "parsing_res_list": [{"block_label": "text", "block_bbox": [0, 0, 50, 20], "block_content": "MARIGOLD COPPER"}]}, {"page_index": 1, "width": 100, "height": 100, "parsing_res_list": [{"block_label": "text", "block_bbox": [0, 0, 50, 20], "block_content": "LANTERN"}, {"block_label": "chart", "block_bbox": [0, 0, 100, 100], "block_content": ""}]}]
    fake_pdfium, _ = _fake_pypdfium2([p1, p2])
    fake_ocr, _ = _fake_paddleocr(results)
    _install_fakes(monkeypatch, paddle=_fake_paddle(compiled=True, count=1), pypdfium2=fake_pdfium, paddleocr=fake_ocr)
    e2e_ocr.OcrSmoke(device="auto", expect_device="gpu:0")
    with pytest.raises(AssertionError, match="expected resolved device 'cpu', got 'gpu:0'"):
        e2e_ocr.OcrSmoke(device="auto", expect_device="cpu")


def test_source_overwrite_blocked_under_optimize(tmp_path: Path) -> None:
    pdf = tmp_path / "protected.pdf"
    pdf.write_bytes(b"%PDF-1.4\noriginal")
    cli_proc = subprocess.run([sys.executable, "-O", "-m", "tiny_harness.utils.ocr", str(pdf), "-o", str(pdf), "--device", "cpu"], capture_output=True, text=True, check=False)
    assert cli_proc.returncode != 0 and "refusing to overwrite source PDF" in cli_proc.stderr and pdf.read_bytes() == b"%PDF-1.4\noriginal"
    api_proc = subprocess.run([sys.executable, "-O", "-c", f"from tiny_harness.utils.ocr import PdfOcr; PdfOcr({str(pdf)!r}, {str(pdf)!r}, device='cpu')"], capture_output=True, text=True, check=False)
    assert api_proc.returncode != 0 and "refusing to overwrite source PDF" in api_proc.stderr and pdf.read_bytes() == b"%PDF-1.4\noriginal"
