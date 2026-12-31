from collections.abc import Sequence
from io import BytesIO

from reportlab.pdfgen.canvas import Canvas


def build_pdf(pages: Sequence[str]) -> bytes:
    buffer = BytesIO()
    canvas = Canvas(buffer, pagesize=(612, 792), invariant=True, pdfVersion=(1, 4))
    for page in pages:
        text = canvas.beginText(72, 720)
        text.setFont("Helvetica", 12, leading=14)
        for line in page.splitlines():
            text.textLine(line)
        canvas.drawText(text)
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()
