"""Runs every validator on an invoice and builds the ValidationReport shown in the UI.

Besides GSTIN and arithmetic checks this adds *grounding* checks: key values (GSTINs, invoice
number, grand total, line amounts) must literally appear in the source text. An LLM can produce
a plausible-looking value that is not on the document; this catches it.
"""
from __future__ import annotations

import re

from src.schemas.invoice import Invoice
from src.schemas.validation import FAIL, PASS, SKIPPED, WARN, CheckResult
from src.utils.parsing import find_amounts
from src.validation.arithmetic_validator import validate_arithmetic
from src.validation.gstin_validator import validate_gstin

REQUIRED_FIELDS = {
    "seller.name": lambda inv: inv.seller.name,
    "buyer.name": lambda inv: inv.buyer.name,
    "invoice_number": lambda inv: inv.invoice_number,
    "invoice_date": lambda inv: inv.invoice_date,
    "line_items": lambda inv: inv.line_items or None,
    "grand_total": lambda inv: inv.grand_total,
}


def _alnum(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def grounding_checks(invoice: Invoice, source_text: str | None) -> list[CheckResult]:
    if not source_text:
        return [CheckResult("grounding", "Values found in document text", SKIPPED,
                            "Source text not available for grounding checks.")]
    haystack = _alnum(source_text)
    numbers = find_amounts(source_text, ocr_tolerant=True)
    results: list[CheckResult] = []

    def text_check(name: str, label: str, value: str | None) -> None:
        if not value:
            return
        ok = _alnum(value) in haystack
        results.append(CheckResult(
            "grounding", label, PASS if ok else WARN,
            f"'{value}' appears in the document text." if ok else
            f"'{value}' was not found verbatim in the document text (OCR correction, typo, or "
            "a value not present on the document). Review before use."))

    def number_check(label: str, value: float | None) -> None:
        if value is None:
            return
        ok = any(abs(abs(n) - abs(value)) < 0.005 for n in numbers)
        results.append(CheckResult(
            "grounding", label, PASS if ok else WARN,
            f"{value:,.2f} appears in the document text." if ok else
            f"{value:,.2f} was not found in the document text. Review before use.", reported=value))

    text_check("seller_gstin", "Seller GSTIN found in text", invoice.seller.gstin)
    text_check("buyer_gstin", "Buyer GSTIN found in text", invoice.buyer.gstin)
    text_check("invoice_number", "Invoice number found in text", invoice.invoice_number)
    number_check("Grand total found in text", invoice.grand_total)
    missing_lines = [i + 1 for i, item in enumerate(invoice.line_items)
                     if item.line_value is not None
                     and not any(abs(n - item.line_value) < 0.005 for n in numbers)]
    if invoice.line_items:
        results.append(CheckResult(
            "grounding", "Line amounts found in text", PASS if not missing_lines else WARN,
            "Every line amount appears in the document text." if not missing_lines else
            f"Amounts of line(s) {missing_lines} were not found in the document text."))
    return results


def compute_confidence(invoice: Invoice, checks: list[CheckResult], gstin_statuses: list[str],
                       ocr_confidence: float | None) -> float:
    """Heuristic 0-1 score (NOT a calibrated probability).

    completeness (share of required fields present)
      x OCR factor (mean Tesseract word confidence, floored at 0.5; 1.0 for embedded PDF text)
      x 0.85 per failed check and 0.95 per warning (floored at 0.4).
    """
    present = sum(1 for getter in REQUIRED_FIELDS.values() if getter(invoice))
    completeness = present / len(REQUIRED_FIELDS)
    ocr_factor = 1.0 if ocr_confidence is None else max(0.5, min(1.0, ocr_confidence / 100))
    fails = sum(1 for c in checks if c.status == FAIL) + gstin_statuses.count("invalid")
    warns = sum(1 for c in checks if c.status == WARN)
    penalty = max(0.4, (0.85 ** fails) * (0.95 ** warns))
    return round(completeness * ocr_factor * penalty, 2)


def validate_invoice(invoice: Invoice, source_text: str | None = None, tolerance: float = 0.50) -> Invoice:
    """Populate invoice.validation and invoice.extraction_metadata.confidence in place."""
    seller_check = validate_gstin(invoice.seller.gstin, "seller")
    buyer_check = validate_gstin(invoice.buyer.gstin, "buyer")
    if buyer_check.status == "missing":
        buyer_check.message = ("No buyer GSTIN on the document. This is normal for a B2C sale to an "
                               "unregistered buyer; required for B2B input-tax credit.")

    arithmetic = validate_arithmetic(invoice, tolerance,
                                     (seller_check.state_code, buyer_check.state_code))
    grounding = grounding_checks(invoice, source_text)

    warnings: list[str] = []
    for name, getter in REQUIRED_FIELDS.items():
        if not getter(invoice):
            warnings.append(f"Missing required field: {name}.")
    for number, item in enumerate(invoice.line_items, start=1):
        gaps = [name for name, value in (("HSN/SAC code", item.hsn_code), ("quantity", item.quantity),
                                         ("rate", item.rate), ("amount", item.line_value)) if value is None]
        if gaps:
            warnings.append(f"Line {number}: {', '.join(gaps)} not found; verify against the document.")
    if seller_check.status == "missing":
        warnings.append("Seller GSTIN missing: a GST tax invoice must show the supplier's GSTIN.")
    for check in (seller_check, buyer_check):
        if check.status == "invalid":
            warnings.append(f"{check.role.capitalize()} GSTIN '{check.normalized}' failed format checks.")
    for check in arithmetic + grounding:
        if check.status in (FAIL, WARN):
            warnings.append(f"{check.label}: {check.message}")

    fails = [c for c in arithmetic if c.status == FAIL]
    warns = [c for c in arithmetic + grounding if c.status == WARN]
    gstin_invalid = [c for c in (seller_check, buyer_check) if c.status == "invalid"]
    missing_required = [w for w in warnings if w.startswith("Missing required field")]

    report = invoice.validation
    report.gstin_checks = [seller_check.to_dict(), buyer_check.to_dict()]
    report.arithmetic_checks = [c.to_dict() for c in arithmetic]
    report.grounding_checks = [c.to_dict() for c in grounding]
    report.warnings = warnings
    report.is_valid = not fails and not gstin_invalid and seller_check.status == "valid" and not missing_required
    report.needs_review = bool(fails or warns or gstin_invalid or missing_required
                               or seller_check.status != "valid")
    report.summary = {
        "arithmetic_passed": sum(1 for c in arithmetic if c.status == PASS),
        "arithmetic_failed": len(fails),
        "arithmetic_warnings": sum(1 for c in arithmetic if c.status == WARN),
        "arithmetic_skipped": sum(1 for c in arithmetic if c.status == SKIPPED),
        "arithmetic_mismatch_detected": bool(fails),
        "gstin_invalid": len(gstin_invalid),
        "grounding_warnings": sum(1 for c in grounding if c.status == WARN),
        "missing_required_fields": len(missing_required),
    }
    meta = invoice.extraction_metadata
    meta.confidence = compute_confidence(invoice, arithmetic + grounding,
                                         [seller_check.status, buyer_check.status],
                                         meta.ocr_mean_confidence)
    meta.confidence_basis = ("Heuristic: required-field completeness x OCR confidence x penalties for "
                             "failed checks/warnings. Not a calibrated probability.")
    return invoice
