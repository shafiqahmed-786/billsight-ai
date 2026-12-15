"""End-to-end processing pipeline.

    upload -> validate file -> read (PDF text layer / OCR) -> extract (LLM or rules)
           -> schema gate -> GSTIN + arithmetic + grounding validation -> confidence/cost metadata

Everything happens in memory; uploaded files are never written to disk.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from PIL import Image

from src.config import Settings, load_settings
from src.cost import estimate_cost
from src.extraction.extractor import annotate_metadata, run_extraction
from src.extraction.llm_client import ChatProvider
from src.ingestion.document_reader import read_document
from src.ingestion.file_handler import FileInfo
from src.ingestion.layout import DocumentText
from src.schemas.invoice import Invoice
from src.validation.invoice_validator import validate_invoice

logger = logging.getLogger(__name__)


@dataclass
class ProcessingResult:
    invoice: Invoice
    file_info: FileInfo
    text: DocumentText
    previews: list[Image.Image] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    prompt_text: str | None = None


def process_document(data: bytes, filename: str | None, settings: Settings | None = None, *,
                     mode: str | None = None, provider: ChatProvider | None = None,
                     with_previews: bool = True) -> ProcessingResult:
    settings = settings or load_settings()
    started = time.perf_counter()
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    read = read_document(data, filename, settings, with_previews=with_previews)
    timings["read_and_ocr_s"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    outcome = run_extraction(read.text, settings, mode, provider)
    timings["extraction_s"] = round(time.perf_counter() - t0, 3)
    invoice = outcome.invoice
    annotate_metadata(invoice, outcome)

    t0 = time.perf_counter()
    validate_invoice(invoice, read.text.full_text, settings.amount_tolerance_inr)
    timings["validation_s"] = round(time.perf_counter() - t0, 3)

    meta = invoice.extraction_metadata
    doc = read.text
    meta.text_source, meta.pages = doc.text_source, len(doc.pages)
    meta.ocr_used = doc.text_source in ("ocr", "mixed")
    meta.ocr_mean_confidence = doc.ocr_confidence
    if outcome.method == "llm":
        cost = estimate_cost(settings, outcome.provider, outcome.model, outcome.input_tokens, outcome.output_tokens)
        meta.estimated_cost_usd, meta.estimated_cost_inr, meta.cost_note = cost.usd, cost.inr, cost.note
    else:
        meta.estimated_cost_usd = meta.estimated_cost_inr = 0.0
        meta.cost_note = ("No external API cost: local rules extraction"
                          + (" and local Tesseract OCR." if meta.ocr_used else " from the PDF text layer."))
    notes = read.notes + [f"OCR preprocessing (page {p.page_number}): {', '.join(p.preprocessing)}"
                          for p in doc.pages if p.preprocessing]
    meta.notes = notes + meta.notes
    timings["total_s"] = round(time.perf_counter() - started, 3)
    meta.timings = timings
    meta.processing_time_seconds = timings["total_s"]
    # Log sizes and outcomes only, never document contents or keys.
    logger.info("Processed %s (%s, %d page(s)) via %s in %.2fs; valid=%s", read.info.kind, read.info.extension,
                len(doc.pages), outcome.method, timings["total_s"], invoice.validation.is_valid)
    return ProcessingResult(invoice=invoice, file_info=read.info, text=doc, previews=read.previews, notes=notes)
