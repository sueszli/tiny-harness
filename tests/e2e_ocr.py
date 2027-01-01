import base64
import importlib
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import click
from PIL import Image, ImageDraw, ImageFont

from tiny_harness.utils.ocr import PdfOcr


class OcrSmoke:
    _FONT_CANDIDATES: tuple[str, ...] = ("/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf", "/usr/share/fonts/liberation/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    _IMAGE_LINK: re.Pattern[str] = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
    _PNG_URI: re.Pattern[str] = re.compile(r"data:image/png;base64,([A-Za-z0-9+/=\s]+)")

    @staticmethod
    def _require_compute_node() -> None:
        on_login = not os.environ.get("SLURM_JOB_ID", "").strip() and os.environ.get("LOCAL") != "1" and shutil.which("srun") is not None
        if on_login:
            sys.exit("Refusing to run OCR smoke test on a Slurm login node. Use scripts/allocate-cpu.sh, scripts/allocate-gpu.sh, or set LOCAL=1.")

    @staticmethod
    def _load_font(size: int) -> Any:
        for candidate in OcrSmoke._FONT_CANDIDATES:
            if Path(candidate).is_file():
                return ImageFont.truetype(candidate, size=size)
        return ImageFont.load_default(size=size)

    @staticmethod
    def _render_pages() -> tuple[Image.Image, Image.Image]:
        title_font = OcrSmoke._load_font(54)
        body_font = OcrSmoke._load_font(40)
        page1 = Image.new("RGB", (1240, 1754), (255, 255, 255))
        draw1 = ImageDraw.Draw(page1)
        draw1.text((100, 140), "ALPHA REPORT PAGE ONE", fill=(0, 0, 0), font=title_font)
        draw1.text((100, 280), "Sentinel word: MARIGOLD", fill=(0, 0, 0), font=body_font)
        draw1.text((100, 380), "Verification token: COPPER", fill=(0, 0, 0), font=body_font)
        page2 = Image.new("RGB", (1240, 1754), (255, 255, 255))
        draw2 = ImageDraw.Draw(page2)
        draw2.text((100, 140), "BETA FIGURE PAGE TWO", fill=(0, 0, 0), font=title_font)
        draw2.text((100, 280), "Sentinel word: LANTERN", fill=(0, 0, 0), font=body_font)
        draw2.rectangle((180, 480, 1060, 1120), fill=(248, 248, 248), outline=(40, 40, 40), width=4)
        draw2.line((250, 1040, 1000, 1040), fill=(20, 20, 20), width=4)
        draw2.line((250, 540, 250, 1040), fill=(20, 20, 20), width=4)
        for box, color in (((310, 640, 430, 1038), (220, 30, 30)), ((480, 580, 600, 1038), (25, 165, 55)), ((650, 720, 770, 1038), (30, 80, 225)), ((820, 610, 940, 1038), (235, 175, 20))):
            draw2.rectangle(box, fill=color, outline=(20, 20, 20), width=2)
        draw2.text((220, 1160), "Figure 1: Quarterly Signal Distribution", fill=(0, 0, 0), font=body_font)
        return page1, page2

    @staticmethod
    def _save_reportlab(pdf_path: Path, pages: tuple[Image.Image, Image.Image]) -> None:
        rl_canvas = importlib.import_module("reportlab.pdfgen.canvas")
        rl_utils = importlib.import_module("reportlab.lib.utils")
        doc = rl_canvas.Canvas(str(pdf_path), pagesize=(595.0, 842.0))
        for page in pages:
            buf = io.BytesIO()
            page.save(buf, format="PNG")
            buf.seek(0)
            doc.drawImage(rl_utils.ImageReader(buf), 0, 0, width=595.0, height=842.0)
            doc.showPage()
        doc.save()

    @staticmethod
    def _matching_color_classes(image: Image.Image) -> int:
        thumb = image.convert("RGB")
        thumb.thumbnail((64, 64), Image.Resampling.NEAREST)
        counts = [0, 0, 0, 0]
        for y in range(thumb.height):
            for x in range(thumb.width):
                pixel = thumb.getpixel((x, y))
                assert isinstance(pixel, tuple) and len(pixel) >= 3
                r, g, b = pixel[0], pixel[1], pixel[2]
                if r > 180 and g < 80 and b < 80:
                    counts[0] += 1
                elif g > 130 and r < 80 and b < 100:
                    counts[1] += 1
                elif b > 180 and r < 80 and g < 120:
                    counts[2] += 1
                elif r > 190 and g > 140 and b < 80:
                    counts[3] += 1
        return sum(count >= 15 for count in counts)

    @staticmethod
    def _run_smoke(device: str, generator: str, out_dir: Path, check_only_output: bool) -> list[tuple[int, int]]:
        with tempfile.TemporaryDirectory(prefix="e2e-ocr-src-") as src_name:
            src_dir = Path(src_name)
            pdf_path = OcrSmoke.build_synthetic_pdf(src_dir / "synthetic.pdf", generator=generator)
            md_path = out_dir / "synthetic.md"
            proc = subprocess.run([sys.executable, "-m", "tiny_harness.utils.ocr", str(pdf_path), "-o", str(md_path), "--device", device], capture_output=True, text=True, check=False)
            assert proc.returncode == 0, f"OCR CLI failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
            assert list(src_dir.iterdir()) == [pdf_path], f"unexpected sidecar files in {src_dir}"
            pdf_path.unlink()
            return OcrSmoke.verify_markdown(md_path, check_only_output=check_only_output)

    @staticmethod
    def build_synthetic_pdf(pdf_path: Path, *, generator: str = "pillow") -> Path:
        pages = OcrSmoke._render_pages()
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        if generator == "pillow":
            pages[0].save(pdf_path, "PDF", resolution=150.0, save_all=True, append_images=[pages[1]])
            return pdf_path
        assert generator == "reportlab", f"unsupported generator: {generator!r}"
        OcrSmoke._save_reportlab(pdf_path, pages)
        return pdf_path

    @staticmethod
    def verify_markdown(md_path: Path, *, check_only_output: bool = True) -> list[tuple[int, int]]:
        assert md_path.is_file(), f"missing output markdown: {md_path}"
        if check_only_output:
            assert list(md_path.parent.iterdir()) == [md_path], f"unexpected sidecar files in {md_path.parent}"
        text = md_path.read_text(encoding="utf-8")
        p1_pos, p2_pos = text.find("<!-- page 1 -->"), text.find("<!-- page 2 -->")
        assert 0 <= p1_pos < p2_pos, "missing or out-of-order page markers"
        targets = OcrSmoke._IMAGE_LINK.findall(text)
        assert targets and all(target.startswith("data:image/png;base64,") for target in targets), f"expected inline PNG data URLs only, got {len(targets)} image links"
        page1_lower, page2_lower = text[p1_pos:p2_pos].lower(), text[p2_pos:].lower()
        assert "marigold" in page1_lower and "copper" in page1_lower and "lantern" not in page1_lower, f"page 1 sentinels mismatch: {page1_lower[:400]!r}"
        assert "lantern" in page2_lower, f"page 2 sentinel missing: {page2_lower[:400]!r}"
        sizes: list[tuple[int, int]] = []
        matched_visual = False
        for payload in OcrSmoke._PNG_URI.findall(text):
            with Image.open(io.BytesIO(base64.b64decode(payload))) as img:
                assert img.format == "PNG" and img.width >= 64 and img.height >= 64, f"invalid inline PNG: {img.format} {img.size}"
                sizes.append(img.size)
                matched_visual = matched_visual or OcrSmoke._matching_color_classes(img) >= 2
        assert matched_visual, f"no inline PNG crop matched expected chart visual colors (sizes={sizes})"
        return sizes

    def __new__(cls, *, device: str = "auto", generator: str = "pillow", keep_dir: Path | None = None, expect_device: str | None = None) -> None:
        cls._require_compute_node()
        resolved = PdfOcr.resolve_device(device)
        assert expect_device is None or resolved == expect_device, f"expected resolved device {expect_device!r}, got {resolved!r}"
        start = time.time()
        if keep_dir is not None:
            keep_dir.mkdir(parents=True, exist_ok=True)
            sizes = cls._run_smoke(device, generator, keep_dir, False)
        else:
            with tempfile.TemporaryDirectory(prefix="e2e-ocr-out-") as out_name:
                sizes = cls._run_smoke(device, generator, Path(out_name), True)
        print(f"PASS ocr-e2e: device={device} resolved={resolved} generator={generator} images={len(sizes)} sizes={sizes} elapsed={time.time() - start:.1f}s")


def _run_cli(device: str, generator: str, keep_dir: Path | None, expect_device: str | None) -> None:
    OcrSmoke(device=device, generator=generator, keep_dir=keep_dir, expect_device=expect_device)


def main(argv: Sequence[str] | None = None) -> None:
    cmd = click.Command(name="python -m tests.e2e_ocr", context_settings={"help_option_names": ["-h", "--help"]}, params=[click.Option(["-d", "--device"], type=str, default="auto", show_default=True), click.Option(["--generator"], type=click.Choice(["pillow", "reportlab"]), default="pillow", show_default=True), click.Option(["--keep-dir"], type=click.Path(path_type=Path), default=None), click.Option(["--expect-device"], type=str, default=None)], callback=_run_cli)
    try:
        cmd.main(args=None if argv is None else list(argv), prog_name="python -m tests.e2e_ocr", standalone_mode=False)
    except click.ClickException as err:
        err.show()
        sys.exit(err.exit_code)
    except click.exceptions.Exit as err:
        if err.exit_code:
            sys.exit(err.exit_code)


if __name__ == "__main__":
    main()
