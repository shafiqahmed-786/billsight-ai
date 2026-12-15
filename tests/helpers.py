"""Shared test helpers: a consistent invoice, fake LLM providers, tiny PDF builders."""
from __future__ import annotations

import copy
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.pdfgen import canvas  # noqa: E402

from src.config import Settings  # noqa: E402
from src.extraction.llm_client import LLMError, LLMResponse  # noqa: E402
from src.schemas.invoice import Invoice  # noqa: E402
from src.validation.gstin_validator import gstin_checksum  # noqa: E402

SAMPLES = ROOT / "sample_data" / "invoices"
TRUTH = ROOT / "sample_data" / "ground_truth"


def make_gstin(state: str = "29", pan: str = "AAKCS4821M", entity: str = "1") -> str:
    base = f"{state}{pan}{entity}Z"
    return base + gstin_checksum(base)


def base_invoice_dict() -> dict:
    """A fully consistent intra-state invoice: 200 + 150 = 350; CGST 31.50 + SGST 31.50; total 413.00."""
    return {
        "document_type": "invoice",
        "seller": {"name": "Test Seller Pvt Ltd", "gstin": make_gstin("29", "AAKCS4821M"), "address": "1 Main Rd, Bengaluru"},
        "buyer": {"name": "Test Buyer LLP", "gstin": make_gstin("29", "AAKFK3348J"), "address": "2 Lake Rd, Bengaluru"},
        "invoice_number": "INV/2026/001", "invoice_date": "2026-08-14", "currency": "INR",
        "line_items": [
            {"description": "Item A", "hsn_code": "1001", "quantity": 2, "unit": "Nos", "rate": 100.0, "amount": 200.0},
            {"description": "Item B", "hsn_code": "1002", "quantity": 3, "unit": "Nos", "rate": 50.0, "amount": 150.0},
        ],
        "taxes": {"cgst": 31.5, "sgst": 31.5, "igst": None, "cess": None, "total_tax": 63.0},
        "subtotal": 350.0, "discount": None, "other_charges": None, "round_off": None, "grand_total": 413.0,
    }


def make_invoice(**overrides) -> Invoice:
    data = copy.deepcopy(base_invoice_dict())
    for key, value in overrides.items():
        if key in ("cgst", "sgst", "igst", "cess", "total_tax"):
            data["taxes"][key] = value
        else:
            data[key] = value
    invoice, _ = Invoice.from_dict(data)
    return invoice


class FakeProvider:
    """Scripted LLM provider: returns queued replies; records every call. No network."""

    name = "fake"
    model = "fake-model-1"

    def __init__(self, replies, input_tokens=100, output_tokens=50):
        self.replies = list(replies)
        self.calls: list[tuple[str, str, list | None]] = []
        self.tokens = (input_tokens, output_tokens)

    def complete(self, system, user, history=None):
        self.calls.append((system, user, history))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(text=reply, input_tokens=self.tokens[0], output_tokens=self.tokens[1], model=self.model)


def llm_error(kind: str, message: str = "boom") -> LLMError:
    return LLMError(kind, message)


def pdf_bytes(pages: list[list[str]], password: str | None = None) -> bytes:
    """Tiny PDF with a text layer: one list of text lines per page."""
    from reportlab.lib.pdfencrypt import StandardEncryption

    buffer = io.BytesIO()
    enc = StandardEncryption(password, canPrint=1) if password else None
    c = canvas.Canvas(buffer, pagesize=A4, encrypt=enc) if enc else canvas.Canvas(buffer, pagesize=A4)
    for lines in pages:
        y = 780
        for line in lines:
            c.drawString(50, y, line)
            y -= 16
        c.showPage()
    c.save()
    return buffer.getvalue()


def blank_pdf_bytes() -> bytes:
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    c.showPage()
    c.save()
    return buffer.getvalue()


def settings(**kwargs) -> Settings:
    return Settings(**kwargs)
