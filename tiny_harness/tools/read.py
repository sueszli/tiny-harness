import json
import re
import struct
import sys
import sysconfig
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Annotated, Any, ClassVar, overload

from more_itertools import consecutive_groups, split_when
from pydantic import Field

from tiny_harness.llms.model import Model
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.tool import Tool


class _PdfReader:
    _max_pdf_pages: ClassVar[int] = 100
    _max_pdf_text_bytes: ClassVar[int] = 1 << 20
    _max_image_bytes: ClassVar[int] = 2 << 20
    _max_total_image_bytes: ClassVar[int] = 6 << 20
    _max_render_pages = 4
    _max_render_px = 1536

    def _raw(self) -> bytes:
        if self._raw_bytes is not None:
            return self._raw_bytes
        cap = 32_000_000
        raw = self._sandbox(self._path, max_bytes=cap) if self._source is None else self._source
        assert len(raw) <= cap, f"{self._path} is larger than {cap} bytes"
        self._raw_bytes = raw
        return raw

    def _run(self, argv: list[str], cap: int) -> tuple[int, bytes]:
        raw = self._raw()
        timeout = self._deadline - time.monotonic()
        assert timeout > 0, f"reading {self._path} timed out"
        code, out = self._sandbox(argv, timeout, cap + 64, stdin=raw, stdout_only=argv[0] != "pdfinfo")
        assert code is not None, f"reading {self._path} timed out"
        return code, out

    @staticmethod
    def _row(chars: list[dict[str, Any]], width: float, height: float) -> tuple[str, list[list[float]]]:
        text = ""
        boxes = []
        for char in chars:
            x, y, r, b = char["bbox"]
            if r <= 0 or b <= 0 or x >= width or y >= height:
                continue
            text += char["char"] if char["char"].isprintable() else " "
            boxes.append([round(x / width, 7), round(y / height, 7), round(r / width, 7), round(b / height, 7)])
        assert len(text) == len(boxes), "PDF character layout mismatch"
        text = text.rstrip()
        return text, boxes[: len(text)]

    @staticmethod
    def _parse_layout_rows(data: dict[str, Any]) -> list[tuple[str, list[list[float]]]]:
        width, height = data["width"], data["height"]
        rows = []
        for line in (line for block in data["blocks"] for line in block["lines"]):
            chars = (c for span in line["spans"] for c in span["chars"] if c["char"] not in ("\r", "\n"))
            for group in split_when(chars, lambda a, b: b["bbox"][0] - a["bbox"][2] > max(a["font"]["size"], b["font"]["size"])):
                text, boxes = _PdfReader._row(group, width, height)
                if text:
                    rows.append((text, boxes))
        return rows

    def _pdf_layout(self, page: int) -> list[tuple[str, list[list[float]]]]:
        base = Path(sys.base_prefix).resolve()
        python = base / "bin" / f"python{sysconfig.get_python_version()}"
        packages = Path(sysconfig.get_path("purelib")).resolve()
        cli = Path(sysconfig.get_path("scripts")).resolve() / "pdftext"
        paths = (base, packages, cli)
        assert not any(path.is_relative_to("/usr/local") for path in paths), "the sandbox hides /usr/local; install Python and pdftext outside it"
        mounts = tuple(path for path in paths if not path.is_relative_to("/usr"))
        cap = 16 << 20
        with Sandbox(temporary=True, readonly=mounts) as work:
            (work.cwd / "paper.pdf").write_bytes(self._raw())
            work.deadline = min(self._deadline, self._sandbox.deadline)
            argv = ["env", "OPENBLAS_NUM_THREADS=1", f"PYTHONPATH={packages}", str(python), "-sP", str(cli), "paper.pdf", "--json", "--keep_chars", "--page_range", str(page - 1)]
            try:
                rc, raw = work(argv, 60, cap + 64, stdout_only=True)
            finally:
                if work.fatal_error:
                    self._sandbox.record_fatal(work.fatal_error)
        assert rc is not None, f"reading {self._path} timed out"
        assert rc == 0 and len(raw) < cap, f"cannot extract PDF page {page}"
        (data,) = json.loads(raw)
        return self._parse_layout_rows(data)

    def _pdf_page_text(self, page: int) -> str:
        return "\n".join(row for row, _ in self._pdf_layout(page))

    @staticmethod
    def _parse_pages(spec: str | None, max_selected: int, limit_msg: str) -> list[int] | None:
        if spec is None:
            return None
        assert spec.strip(), "pages must not be blank"
        selected: list[int] = []
        for part in map(str.strip, spec.split(",")):
            match = re.fullmatch(r"(\d{1,9})(?:-(\d{1,9}))?", part, re.ASCII)
            assert match is not None, f"invalid page selection {spec!r}; use 1-indexed pages or ranges like '1,3-5'"
            start, end = int(match[1]), int(match[2] or match[1])
            assert 1 <= start <= end, f"page selection {part!r} is invalid"
            assert end - start + 1 <= max_selected, limit_msg
            selected += [p for p in range(start, end + 1) if p not in selected]
            assert len(selected) <= max_selected, limit_msg
        return selected

    @staticmethod
    def _png_size(png: bytes) -> tuple[int, int]:
        if len(png) < 24 or not png.startswith(b"\x89PNG\r\n\x1a\n") or png[12:16] != b"IHDR":
            return 0, 0
        width, height = struct.unpack(">II", png[16:24])
        return width, height

    def _pdf_text(self, lo: int, hi: int, budget: int, nopgbrk: bool = False) -> bytes:
        code, out = self._run(["pdftotext", "-q", "-layout", "-enc", "UTF-8", *(["-nopgbrk"] if nopgbrk else []), "-f", str(lo), "-l", str(hi), "-", "-"], budget)
        assert len(out) < budget, f"{self._path} extracted text exceeds {self._max_pdf_text_bytes} bytes; select fewer pages with pages"
        assert code == 0, f"{self._path} is not a valid PDF: pdftotext failed"
        return out

    def _extract_pdf_text(self, selected: list[int]) -> list[str]:
        bodies: list[str] = []
        used = 0
        for pages in map(list, consecutive_groups(selected)):
            parts = self._pdf_text(pages[0], pages[-1], self._max_pdf_text_bytes - used + len(pages) * 3 + 3).split(b"\x0c")
            chunks = parts[:-1] if len(parts) == len(pages) + 1 and not parts[-1] else (self._pdf_text(p, p, self._max_pdf_text_bytes - used + 3, nopgbrk=True) for p in pages)
            for part in chunks:
                body = part.decode(errors="replace").replace("\r\n", "\n").replace("\r", "\n").removesuffix("\x0c").removesuffix("\n")
                bodies.append(body if body.strip() else "")
                used += len(bodies[-1].encode())
                assert used <= self._max_pdf_text_bytes, f"{self._path} extracted text exceeds {self._max_pdf_text_bytes} bytes; select fewer pages with pages"
        return bodies

    def _render_pdf_page(self, page: int, *, crop: bool = False) -> bytes:
        px, cap = self._max_render_px, self._max_image_bytes
        code, info = self._run(["pdfinfo", "-f", str(page), "-l", str(page), "-"], 1 << 20)
        size = re.findall(rf"^Page\s+{page}\s+size:\s+(\d+(?:\.\d+)?)\s+x\s+(\d+(?:\.\d+)?)\s+pts", info.decode(errors="replace"), re.M) if code == 0 else []
        dpi = b"/UserUnit" not in self._raw() and bool(size) and 0 < max(map(float, size[-1])) * 150 / 72 <= px
        argv = ["pdftoppm", "-q", "-png", "-singlefile", *(["-cropbox"] if crop else []), "-f", str(page), "-l", str(page)]
        scaled = [*argv, "-scale-to", str(px), "-"]
        code, png = self._run([*argv, "-r", "150", "-"] if dpi else scaled, cap)
        if dpi and (code != 0 or max(self._png_size(png)) > px + 1):
            code, png = self._run(scaled, cap)
        assert len(png) <= cap, f"rendered {self._path} page {page} exceeds {cap} bytes"
        assert code == 0, f"rendering {self._path} page {page} failed"
        width, height = self._png_size(png)
        assert min(width, height) > 0, f"rendering {self._path} page {page} did not produce a PNG"
        assert max(width, height) <= px + 1, f"rendered {self._path} page {page} exceeds pixel limit ({width}x{height})"
        assert max(width, height) / min(width, height) < 200, f"rendered {self._path} page {page} has unsupported aspect ratio ({width}x{height})"
        return png

    def _format_pages(self, selected: list[int], total: int, flags: tuple[bool, bool]) -> str:
        render, number_pdf_lines = flags
        bodies = (self._pdf_page_text(p) for p in selected) if number_pdf_lines else self._extract_pdf_text(selected)
        blocks = []
        used = 0
        for p, body in zip(selected, bodies, strict=True):
            used += len(body.encode())
            assert used <= self._max_pdf_text_bytes, f"{self._path} extracted text exceeds {self._max_pdf_text_bytes} bytes; select fewer pages with pages"
            body = body or "[no extractable text]"
            header = f"--- page {p} of {total} ---"
            if number_pdf_lines and render:
                header += f" [image:{p}]"
            if number_pdf_lines and body != "[no extractable text]":
                body = "\n".join(f"[{p}:{i}] {line}" for i, line in enumerate(body.splitlines(), 1))
            blocks.append(f"{header}\n{body}")
        return "\n\n".join(blocks)

    def __init__(self, path: str, sandbox: Sandbox, raw: bytes | None = None) -> None:
        self._path = path
        self._sandbox = sandbox
        self._deadline = time.monotonic() + 60
        self._source = raw
        self._raw_bytes: bytes | None = None
        self._pages: dict[int, list[tuple[str, list[list[float]]]]] = {}

    def __getitem__(self, page: int) -> list[tuple[str, list[list[float]]]]:
        if page not in self._pages:
            assert len(self._pages) < self._max_pdf_pages, "too many cited pages"
            self._pages = self._pages | {page: self._pdf_layout(page)}
        return self._pages[page]

    def __iter__(self) -> Iterator[str]:
        total = len(self)
        assert total <= self._max_pdf_pages, f"PDF must have between 1 and {self._max_pdf_pages} pages"
        used = 0
        for page in range(1, total + 1):
            text = self._pdf_page_text(page)
            used += len(text.encode())
            assert used <= self._max_pdf_text_bytes, f"{self._path} extracted text exceeds {self._max_pdf_text_bytes} bytes"
            yield text

    def __len__(self) -> int:
        path = self._path
        code, out = self._run(["pdfinfo", "-"], 1 << 20)
        info = out.decode(errors="replace")
        assert not (code and "Incorrect password" in info) and re.findall(r"^Encrypted:\s+(\S+)", info, re.M)[-1:] != ["yes"], f"{path} is encrypted"
        assert not (code and "Invalid page count 0" in info), f"{path} has no pages"
        assert code == 0, f"{path} is not a valid PDF: {info.strip() or 'pdfinfo failed'}"
        pages = re.findall(r"^Pages:\s+(\d+)\b", info, re.M)
        assert pages, f"{path} is not a valid PDF: missing page count"
        assert int(pages[-1]) > 0, f"{path} has no pages"
        return int(pages[-1])

    def __call__(self, pages: str | None, render: bool, model: Model | None, number_pdf_lines: bool) -> tuple[str, tuple[tuple[str, bytes], ...]]:
        assert not render or (model is not None and model.supports_images), "rendered PDF pages require a multimodal model; omit render to read extracted text"
        cap = self._max_render_pages if render else self._max_pdf_pages
        limit_msg = f"can render at most {cap} pages per read; select fewer pages with pages" if render else f"select at most {cap} pages per read with pages"
        selected = self._parse_pages(pages, cap, limit_msg)
        total = len(self)
        assert selected is not None or total <= cap, f"PDF has {total} pages; {limit_msg}"
        selected = selected or list(range(1, total + 1))
        assert max(selected) <= total, f"page selection '{max(selected)}' is out of range 1-{total}"
        text = self._format_pages(selected, total, (render, number_pdf_lines))
        if not render:
            return text, ()
        pngs = [self._render_pdf_page(p, crop=number_pdf_lines) for p in selected]
        assert sum(map(len, pngs)) <= self._max_total_image_bytes, f"rendered pages exceed {self._max_total_image_bytes} bytes; select fewer pages"
        return text, tuple((f"{self._path} page {p} of {total}", png) for p, png in zip(selected, pngs, strict=True))


class Read(Tool):
    _description = "Read a UTF-8 text file up to 10 MiB or a PDF file up to 32,000,000 bytes. For text files, returns up to limit lines starting at line offset (1-indexed). For PDFs, returns delimited per-page extracted text; pass pages (e.g. '1', '2-5', '1,3,5-7') to select 1-indexed pages, and render=true on multimodal models to also attach bounded rendered page images (at most 4 pages per read)."

    _excluded_parameters = ("record_read", "number_pdf_lines", "pdf_bytes", "_split_output")

    RecordRead = Callable[[str, list[str], Iterable[int]], None]

    @staticmethod
    def _slice(path: str, text: str, offset: int, limit: int, record_read: RecordRead | None, split_output: Callable[[str], tuple[str, str, str] | None] | None) -> str:
        lines = text.removesuffix("\n").split("\n") if text else []
        start = max(offset, 1) - 1
        assert start == 0 or start < len(lines), f"offset {offset} is past the last line {len(lines)}"
        end = min(len(lines), start + limit)
        shown = "\n".join(lines[start:end])
        if end < len(lines):
            shown += f"\n[{len(lines) - end} more lines, use offset={end + 1}]"
        if record_read is not None:
            covered: Iterable[int] = range(start + 1, end + 1)
            if split_output is not None and (parts := split_output(shown)) is not None:
                head, _, tail = parts
                tail_lines = max(tail.count("\n") - (end < len(lines)), 0)
                covered = (*range(start + 1, start + head.count("\n") + 1), *range(end - tail_lines + 1, end + 1))
            record_read(path, lines, covered)
        return shown

    @staticmethod
    @overload
    def __new__(cls: type[Tool], path: str, *, sandbox: Sandbox, pdf_bytes: bytes) -> _PdfReader: ...

    @staticmethod
    @overload
    def __new__(cls: type[Tool], path: str, offset: int = 1, limit: Annotated[int, Field(ge=1)] = 2000, pages: str | None = None, render: bool = False, *, sandbox: Sandbox, model: Model | None = None, record_read: RecordRead | None = None, number_pdf_lines: bool = False, _split_output: Callable[[str], tuple[str, str, str] | None] | None = None) -> str | tuple[str, tuple[tuple[str, bytes], ...]]: ...

    def __new__(cls: type[Tool], path: str, offset: int = 1, limit: Annotated[int, Field(ge=1)] = 2000, pages: str | None = None, render: bool = False, *, sandbox: Sandbox, model: Model | None = None, record_read: RecordRead | None = None, number_pdf_lines: bool = False, _split_output: Callable[[str], tuple[str, str, str] | None] | None = None, pdf_bytes: bytes | None = None) -> str | tuple[str, tuple[tuple[str, bytes], ...]] | _PdfReader:
        if pdf_bytes is not None:
            return _PdfReader(path, sandbox, pdf_bytes)
        if Path(path).suffix.lower() == ".pdf":
            text, images = _PdfReader(path, sandbox)(pages, render, model, number_pdf_lines)
        else:
            assert pages is None and not render, "pages and render are only supported for PDF files"
            text, images = sandbox(path), ()
        shown = Read._slice(path, text, offset, limit, record_read, _split_output)
        return (shown, images) if images else shown
