import base64
import importlib
import io
import math
import os
import re
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import click
from PIL import Image


class PdfOcr:
    _VISUAL_LABELS: frozenset[str] = frozenset({"image", "chart", "figure"})
    _FORMULA_LABELS: frozenset[str] = frozenset({"display_formula", "formula"})
    _TITLE_PREFIXES: tuple[tuple[str, str], ...] = (("doc_title", "# "), ("paragraph_title", "## "))
    _GPU_PATTERN: re.Pattern[str] = re.compile(r"^gpu(?::(\d+))?$")
    _INSTALL_HINT: str = "install isolated OCR dependencies (see 'python -m tiny_harness.utils.ocr --help')"

    @staticmethod
    def _import_optional(name: str) -> Any:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as exc:
            assert False, f"missing optional dependency '{name}' ({exc}); {PdfOcr._INSTALL_HINT}"

    @staticmethod
    def _gpu_count(paddle: Any) -> int:
        if not paddle.device.is_compiled_with_cuda():
            return 0
        try:
            return int(paddle.device.cuda.device_count())
        except Exception:
            return 0

    @staticmethod
    def _clamp_bbox(bbox: object, width: int, height: int) -> tuple[int, int, int, int]:
        assert isinstance(bbox, (list, tuple)) and len(bbox) == 4, f"invalid bbox {bbox!r}"
        coords: list[float] = []
        for value in bbox:
            assert isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)), f"invalid bbox coordinate {value!r}"
            coords.append(float(value))
        rx1, ry1, rx2, ry2 = coords
        assert rx2 > rx1 and ry2 > ry1, f"invalid bbox {bbox!r}"
        x1 = max(0, min(width, math.floor(rx1)))
        y1 = max(0, min(height, math.floor(ry1)))
        x2 = max(0, min(width, math.ceil(rx2)))
        y2 = max(0, min(height, math.ceil(ry2)))
        assert x2 > x1 and y2 > y1, f"empty clamped bbox {bbox!r} for page {width}x{height}"
        return x1, y1, x2, y2

    @staticmethod
    def _render_page(doc: Any, page_index: int, size: tuple[int, int]) -> Image.Image:
        pdf_page = doc[page_index]
        try:
            page_width = float(pdf_page.get_width())
            assert page_width > 0, f"invalid PDF page width on page {page_index + 1}"
            bitmap = pdf_page.render(scale=size[0] / page_width)
            try:
                rendered = bitmap.to_pil().convert("RGB")
            finally:
                getattr(bitmap, "close", lambda: None)()
        finally:
            getattr(pdf_page, "close", lambda: None)()
        return rendered if rendered.size == size else rendered.resize(size, Image.Resampling.LANCZOS)

    @staticmethod
    def _encode_crop(page_image: Image.Image, bbox: object, label: str) -> str:
        box = PdfOcr._clamp_bbox(bbox, page_image.width, page_image.height)
        buf = io.BytesIO()
        page_image.crop(box).save(buf, format="PNG")
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"![{label}](data:image/png;base64,{encoded})"

    @staticmethod
    def _format_text(label: str, content: str) -> str:
        if label in PdfOcr._FORMULA_LABELS and not content.startswith("$"):
            return f"$$\n{content}\n$$"
        for name, prefix in PdfOcr._TITLE_PREFIXES:
            if label == name and not content.startswith("#"):
                return f"{prefix}{content}"
        return content

    @staticmethod
    def _format_block(block: object, page_image: Image.Image | None) -> str:
        assert isinstance(block, dict), f"invalid OCR block: {block!r}"
        label = str(block.get("block_label", "")).strip().lower()
        raw_content = block.get("block_content", "")
        content = "" if raw_content is None else str(raw_content).strip()
        if label in PdfOcr._VISUAL_LABELS:
            assert page_image is not None, "missing rendered page image for visual block"
            image_md = PdfOcr._encode_crop(page_image, block.get("block_bbox"), label)
            return f"{image_md}\n\n{content}" if content else image_md
        return PdfOcr._format_text(label, content) if content else ""

    @staticmethod
    def _extract_page(result: object, seq_index: int, total_pages: int) -> tuple[int, tuple[int, int], list[object]]:
        payload = getattr(result, "json", None)
        assert isinstance(payload, dict), f"invalid OCR result payload on page {seq_index + 1}"
        page = payload.get("res")
        assert isinstance(page, dict), f"missing 'res' in OCR result on page {seq_index + 1}"
        raw_index = page.get("page_index")
        page_index = seq_index if raw_index is None else raw_index
        assert isinstance(page_index, int) and not isinstance(page_index, bool) and 0 <= page_index < total_pages, f"invalid page_index {raw_index!r} for {total_pages} pages"
        width, height = page.get("width"), page.get("height")
        assert isinstance(width, int) and not isinstance(width, bool) and width > 0, f"invalid page width {width!r}"
        assert isinstance(height, int) and not isinstance(height, bool) and height > 0, f"invalid page height {height!r}"
        blocks = page.get("parsing_res_list")
        assert isinstance(blocks, list), f"missing parsing_res_list on page {page_index + 1}"
        return page_index, (width, height), blocks

    @staticmethod
    def _render_page_markdown(doc: Any, page_index: int, size: tuple[int, int], blocks: list[object]) -> str:
        needs_image = any(isinstance(block, dict) and str(block.get("block_label", "")).strip().lower() in PdfOcr._VISUAL_LABELS for block in blocks)
        page_image = PdfOcr._render_page(doc, page_index, size) if needs_image else None
        parts = [rendered for block in blocks if (rendered := PdfOcr._format_block(block, page_image))]
        return "\n\n".join(parts)

    @staticmethod
    def _write_atomic(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
        tmp_path = Path(tmp_name)
        written = False
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, path)
            written = True
        finally:
            if not written:
                tmp_path.unlink(missing_ok=True)

    @staticmethod
    def resolve_device(device: str = "auto") -> str:
        normalized = device.strip().lower()
        if normalized == "cpu":
            return "cpu"
        if normalized == "auto":
            paddle = PdfOcr._import_optional("paddle")
            return "gpu:0" if PdfOcr._gpu_count(paddle) > 0 else "cpu"
        matched = PdfOcr._GPU_PATTERN.fullmatch(normalized)
        assert matched is not None, f"unsupported device {device!r}: expected 'auto', 'cpu', or 'gpu:<index>'"
        index = int(matched.group(1) or 0)
        paddle = PdfOcr._import_optional("paddle")
        count = PdfOcr._gpu_count(paddle)
        assert count > index, f"requested device 'gpu:{index}' is not usable (detected {count} CUDA devices)"
        return f"gpu:{index}"

    @staticmethod
    def convert(pdf: str | Path, *, device: str = "auto") -> str:
        pdf_path = Path(pdf)
        assert pdf_path.is_file() and pdf_path.stat().st_size > 0, f"PDF file not found or empty: {pdf_path}"
        resolved_device = PdfOcr.resolve_device(device)
        pypdfium2 = PdfOcr._import_optional("pypdfium2")
        paddleocr = PdfOcr._import_optional("paddleocr")
        doc = pypdfium2.PdfDocument(str(pdf_path))
        try:
            total_pages = len(doc)
            assert total_pages > 0, f"PDF has no pages: {pdf_path}"
            pipeline = paddleocr.PaddleOCRVL(pipeline_version="v1.8", device=resolved_device, layout_detection_model_dir=os.getenv("PADDLEOCR_LAYOUT_MODEL_DIR") or None, vl_rec_model_dir=os.getenv("PADDLEOCR_VL_MODEL_DIR") or None, use_queues=False)
            pages: dict[int, str] = {}
            for seq_index, result in enumerate(pipeline.predict_iter(str(pdf_path))):
                page_index, size, blocks = PdfOcr._extract_page(result, seq_index, total_pages)
                assert page_index not in pages, f"duplicate page_index {page_index}"
                pages[page_index] = PdfOcr._render_page_markdown(doc, page_index, size, blocks)
        finally:
            doc.close()
        missing = [index + 1 for index in range(total_pages) if index not in pages]
        assert not missing, f"incomplete OCR output for {pdf_path}: missing pages {missing} of {total_pages}"
        assert any(pages[index] for index in range(total_pages)), f"OCR produced no content for {pdf_path}"
        sections = [f"<!-- page {index + 1} -->\n\n{pages[index]}" if pages[index] else f"<!-- page {index + 1} -->" for index in range(total_pages)]
        return "\n\n".join(sections) + "\n"

    def __new__(cls, pdf: str | Path, output: str | Path | None = None, *, device: str = "auto") -> Path:
        pdf_path = Path(pdf)
        assert pdf_path.is_file() and pdf_path.stat().st_size > 0, f"PDF file not found or empty: {pdf_path}"
        out_path = pdf_path.with_suffix(".md") if output is None else Path(output)
        if out_path.resolve() == pdf_path.resolve():
            msg = f"refusing to overwrite source PDF: {pdf_path.resolve()}"
            assert out_path.resolve() != pdf_path.resolve(), msg
            sys.exit(msg)
        assert not (out_path.exists() and out_path.is_dir()), f"output path is a directory: {out_path}"
        markdown = cls.convert(pdf_path, device=device)
        cls._write_atomic(out_path, markdown)
        return out_path


@click.command(
    name="python -m tiny_harness.utils.ocr",
    context_settings={"help_option_names": ["-h", "--help"]},
    help="""Convert a local PDF to a single UTF-8 Markdown file with inline PNG crops.

First run downloads PaddleOCR models (or set PADDLEOCR_LAYOUT_MODEL_DIR and PADDLEOCR_VL_MODEL_DIR).

\b
CPU:
  uv run --no-project --python 3.12 --with 'paddleocr[doc-parser]==3.8.0' --with pillow --with pypdfium2 --with click --with paddlepaddle==3.2.1 python -m tiny_harness.utils.ocr input.pdf

\b
GPU (CUDA 12.6 Linux):
  uv run --no-project --python 3.12 --with 'paddleocr[doc-parser]==3.8.0' --with pillow --with pypdfium2 --with click --with "paddlepaddle-gpu @ https://paddle-whl.cdn.bcebos.com/stable/cu126/paddlepaddle-gpu/paddlepaddle_gpu-3.2.1-cp312-cp312-linux_x86_64.whl" python -m tiny_harness.utils.ocr input.pdf""",
)
@click.argument("pdf", type=click.Path(path_type=Path))
@click.option("-o", "--output", type=click.Path(path_type=Path), default=None, help="Output Markdown path (default: <pdf>.md).")
@click.option("-d", "--device", type=str, default="auto", show_default=True, help="Inference device: auto, cpu, or gpu:<index>.")
def _cli(pdf: Path, output: Path | None, device: str) -> None:
    out_path = pdf.with_suffix(".md") if output is None else output
    if out_path.resolve() == pdf.resolve():
        click.get_current_context().fail(f"refusing to overwrite source PDF: {pdf.resolve()}")
    click.echo(str(PdfOcr(pdf, output, device=device)))


def main(argv: Sequence[str] | None = None) -> None:
    try:
        _cli.main(args=None if argv is None else list(argv), prog_name=_cli.name, standalone_mode=False)
    except click.ClickException as err:
        err.show()
        sys.exit(err.exit_code)


if __name__ == "__main__":
    main()
