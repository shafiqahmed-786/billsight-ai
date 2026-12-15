"""Turn an uploaded file into position-aware text (and preview images).

PDF  -> embedded text layer when present, OCR for pages without one (decided per page)
Image -> preprocessing + OCR
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from PIL import Image

from src.config import Settings
from src.ingestion.file_handler import FileInfo, validate_upload
from src.ingestion.image_processor import load_image
from src.ingestion.layout import DocumentText, PageText, group_words_into_lines
from src.ingestion.pdf_processor import read_pdf, render_page, render_previews
from src.ocr.ocr_engine import ensure_ocr_available, ocr_image

logger = logging.getLogger(__name__)


@dataclass
class ReadResult:
    info: FileInfo
    text: DocumentText
    previews: list[Image.Image] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def read_document(data: bytes, filename: str | None, settings: Settings, *, with_previews: bool = True) -> ReadResult:
    info = validate_upload(filename, data, settings)
    notes: list[str] = []
    if info.kind == "pdf":
        pdf_pages = read_pdf(data, settings)
        pages: list[PageText] = []
        for page in pdf_pages:
            if not page.needs_ocr:
                pages.append(PageText(page.number, group_words_into_lines(page.words, page.number),
                                      "embedded", page.width, page.height))
                continue
            ensure_ocr_available(settings)
            notes.append(f"Page {page.number} has no text layer (scanned); read with OCR.")
            image = render_page(data, page.number, settings.ocr_render_dpi)
            pages.append(ocr_image(image, page.number, settings))
        previews = render_previews(data, settings.max_pdf_pages) if with_previews else []
        return ReadResult(info, DocumentText(pages), previews, notes)

    image = load_image(data, settings)
    page = ocr_image(image, 1, settings)
    notes.append("Image input; read with OCR.")
    return ReadResult(info, DocumentText([page]), [image] if with_previews else [], notes)
