"""PDF ingestion.

* Digital PDFs: the embedded text layer is read with pdfplumber, keeping word coordinates.
* Pages with (almost) no extractable text are flagged ``needs_ocr`` and rendered to an image
  with pypdfium2 so the OCR engine can read them. Mixed documents are handled page by page.
* Corrupt, empty, password-protected and over-long PDFs raise clear errors.
"""
from __future__ import annotations

import io
import logging
from dataclasses import dataclass

import pdfplumber
import pypdfium2 as pdfium
from PIL import Image

from src.config import Settings
from src.ingestion.layout import Word
from src.utils.errors import CorruptDocumentError, FileValidationError

logger = logging.getLogger(__name__)

MIN_TEXT_CHARS = 25  # fewer alphanumeric characters than this -> treat the page as scanned


@dataclass
class PdfPageData:
    number: int  # 1-based
    words: list[Word]
    width: float
    height: float

    @property
    def alnum_chars(self) -> int:
        return sum(1 for w in self.words for ch in w.text if ch.isalnum())

    @property
    def needs_ocr(self) -> bool:
        return self.alnum_chars < MIN_TEXT_CHARS


def _open_pdfium(data: bytes) -> pdfium.PdfDocument:
    try:
        return pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        message = str(exc).lower()
        if "password" in message:
            raise CorruptDocumentError("The PDF is password-protected. Remove the password and try again.") from exc
        raise CorruptDocumentError("The PDF could not be opened; it appears to be corrupt.") from exc


def read_pdf(data: bytes, settings: Settings) -> list[PdfPageData]:
    """Extract embedded words for every page (empty word lists for scanned pages)."""
    doc = _open_pdfium(data)  # validates the file and detects passwords first
    try:
        count = len(doc)
    finally:
        doc.close()
    if count == 0:
        raise CorruptDocumentError("The PDF has no pages.")
    if count > settings.max_pdf_pages:
        raise FileValidationError(
            f"The PDF has {count} pages; the limit is {settings.max_pdf_pages}. Split it and try again.")
    pages: list[PdfPageData] = []
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for index, page in enumerate(pdf.pages, start=1):
                words = [
                    Word(text=w["text"], x0=float(w["x0"]), y0=float(w["top"]), x1=float(w["x1"]),
                         y1=float(w["bottom"]))
                    for w in page.extract_words(x_tolerance=2, y_tolerance=2, keep_blank_chars=False)
                ]
                pages.append(PdfPageData(index, words, float(page.width), float(page.height)))
    except (CorruptDocumentError, FileValidationError):
        raise
    except Exception as exc:  # pdfminer raises many exception types for damaged files
        logger.warning("PDF text extraction failed: %s", type(exc).__name__)
        raise CorruptDocumentError("The PDF text layer could not be read; the file may be damaged.") from exc
    return pages


def render_page(data: bytes, page_number: int, dpi: int) -> Image.Image:
    """Render one page (1-based) to an RGB image."""
    doc = _open_pdfium(data)
    try:
        bitmap = doc[page_number - 1].render(scale=dpi / 72)
        return bitmap.to_pil().convert("RGB")
    except Exception as exc:
        raise CorruptDocumentError(f"Page {page_number} could not be rendered.") from exc
    finally:
        doc.close()


def render_previews(data: bytes, max_pages: int, dpi: int = 110) -> list[Image.Image]:
    doc = _open_pdfium(data)
    try:
        return [doc[i].render(scale=dpi / 72).to_pil().convert("RGB") for i in range(min(len(doc), max_pages))]
    finally:
        doc.close()
