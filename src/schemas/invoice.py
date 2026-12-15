"""Structured invoice schema.

Implemented with standard-library dataclasses plus an explicit coercion layer
(``Invoice.from_dict``). That layer is the single gate every extraction result passes through,
whether it came from the LLM, the rules engine or a user edit in the UI:

* wrong container types raise ``SchemaError`` (the result is rejected),
* loosely-typed values ("1,234.50", "18%", "10 Nos") are converted,
* values that cannot be converted become ``None`` and a warning records the original text.
Nothing is ever invented to fill a gap.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from src.utils.parsing import is_null_string, parse_amount, parse_date, parse_percent, parse_quantity


class SchemaError(ValueError):
    """Raised when extraction output does not have the expected structure."""


@dataclass
class Party:
    name: str | None = None
    gstin: str | None = None
    address: str | None = None


@dataclass
class LineItem:
    description: str | None = None
    hsn_code: str | None = None
    quantity: float | None = None
    unit: str | None = None
    rate: float | None = None
    taxable_amount: float | None = None
    tax_rate: float | None = None
    amount: float | None = None

    @property
    def line_value(self) -> float | None:
        """Pre-tax value of the line as printed (taxable value column if present, else amount)."""
        return self.taxable_amount if self.taxable_amount is not None else self.amount


@dataclass
class Taxes:
    cgst: float | None = None
    sgst: float | None = None
    igst: float | None = None
    cess: float | None = None
    total_tax: float | None = None

    def components(self) -> dict[str, float | None]:
        return {"cgst": self.cgst, "sgst": self.sgst, "igst": self.igst, "cess": self.cess}


@dataclass
class ValidationReport:
    gstin_checks: list[dict] = field(default_factory=list)
    arithmetic_checks: list[dict] = field(default_factory=list)
    grounding_checks: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    is_valid: bool = False
    needs_review: bool = True
    summary: dict = field(default_factory=dict)


@dataclass
class ExtractionMetadata:
    method: str | None = None  # "llm" or "rules"
    provider: str | None = None
    model: str | None = None
    is_fallback: bool = False
    fallback_reason: str | None = None
    prompt_version: str | None = None
    text_source: str | None = None  # embedded | ocr | mixed
    pages: int | None = None
    ocr_used: bool = False
    ocr_mean_confidence: float | None = None
    confidence: float | None = None
    confidence_basis: str | None = None
    processing_time_seconds: float | None = None
    timings: dict = field(default_factory=dict)
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost_usd: float | None = None
    estimated_cost_inr: float | None = None
    cost_note: str | None = None
    edited_by_user: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class Invoice:
    document_type: str = "invoice"
    seller: Party = field(default_factory=Party)
    buyer: Party = field(default_factory=Party)
    invoice_number: str | None = None
    invoice_date: str | None = None  # ISO YYYY-MM-DD when parsed
    invoice_date_raw: str | None = None  # exactly as printed
    currency: str = "INR"
    line_items: list[LineItem] = field(default_factory=list)
    taxes: Taxes = field(default_factory=Taxes)
    subtotal: float | None = None
    discount: float | None = None
    other_charges: float | None = None
    round_off: float | None = None
    grand_total: float | None = None
    extraction_warnings: list[str] = field(default_factory=list)
    validation: ValidationReport = field(default_factory=ValidationReport)
    extraction_metadata: ExtractionMetadata = field(default_factory=ExtractionMetadata)

    # ------------------------------------------------------------------ serialisation
    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for item in data["line_items"]:
            for key in ("rate", "taxable_amount", "amount"):
                item[key] = _round(item[key], 2)
            item["quantity"] = _round(item["quantity"], 3)
        for key in ("cgst", "sgst", "igst", "cess", "total_tax"):
            data["taxes"][key] = _round(data["taxes"][key], 2)
        for key in ("subtotal", "discount", "other_charges", "round_off", "grand_total"):
            data[key] = _round(data[key], 2)
        return data

    @classmethod
    def from_dict(cls, data: Any) -> tuple["Invoice", list[str]]:
        """Build an Invoice from loosely-typed data. Returns (invoice, coercion warnings)."""
        if not isinstance(data, dict):
            raise SchemaError("Extraction result must be a JSON object.")
        warnings: list[str] = []
        inv = cls()
        inv.document_type = _text(data.get("document_type"), "document_type", warnings) or "invoice"
        inv.seller = _party(data.get("seller"), "seller", warnings)
        inv.buyer = _party(data.get("buyer"), "buyer", warnings)
        inv.invoice_number = _text(data.get("invoice_number"), "invoice_number", warnings)
        inv.currency = (_text(data.get("currency"), "currency", warnings) or "INR").upper()

        raw_date = data.get("invoice_date_raw") or data.get("invoice_date")
        inv.invoice_date_raw = _text(raw_date, "invoice_date", warnings)
        iso, note = parse_date(data.get("invoice_date")) if data.get("invoice_date") else (None, None)
        if iso is None and inv.invoice_date_raw:
            iso, note = parse_date(inv.invoice_date_raw)
        inv.invoice_date = iso
        if inv.invoice_date_raw and iso is None:
            warnings.append(f"invoice_date: could not parse '{inv.invoice_date_raw}'; kept original text only.")

        items = data.get("line_items")
        if items is None:
            items = []
        if not isinstance(items, list):  # a wrong type (even an empty {} or "") is rejected, not defaulted
            raise SchemaError("line_items must be a list.")
        for index, raw_item in enumerate(items):
            if not isinstance(raw_item, dict):
                raise SchemaError(f"line_items[{index}] must be an object.")
            inv.line_items.append(_line_item(raw_item, f"line_items[{index}]", warnings))

        taxes = data.get("taxes")
        if taxes is None:
            taxes = {}
        if not isinstance(taxes, dict):
            raise SchemaError("taxes must be an object.")
        inv.taxes = Taxes(**{k: _number(taxes.get(k), f"taxes.{k}", warnings)
                             for k in ("cgst", "sgst", "igst", "cess", "total_tax")})
        for key in ("subtotal", "discount", "other_charges", "round_off", "grand_total"):
            setattr(inv, key, _number(data.get(key), key, warnings))
        if inv.discount is not None:
            inv.discount = abs(inv.discount)  # stored as a positive deduction

        for key in ("extraction_warnings",):
            existing = data.get(key) or []
            if isinstance(existing, list):
                inv.extraction_warnings.extend(str(w) for w in existing if w)
        meta = data.get("extraction_metadata")
        if isinstance(meta, dict):
            inv.extraction_metadata = _known_fields(ExtractionMetadata, meta)
        if note:
            inv.extraction_metadata.notes.append(note)
        return inv, warnings


# ---------------------------------------------------------------------- helpers
def _round(value: float | None, digits: int) -> float | None:
    return None if value is None else round(float(value), digits)


def _text(value: Any, path: str, warnings: list[str]) -> str | None:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        warnings.append(f"{path}: expected text, got {type(value).__name__}; ignored.")
        return None
    text = " ".join(str(value).split())
    return None if is_null_string(text) else text


def _number(value: Any, path: str, warnings: list[str]) -> float | None:
    if value is None or (isinstance(value, str) and is_null_string(value)):
        return None
    number = parse_amount(value)
    if number is None:
        warnings.append(f"{path}: could not read '{value}' as a number; left empty.")
    return number


def _gstin(value: Any, path: str, warnings: list[str]) -> str | None:
    text = _text(value, path, warnings)
    if text is None:
        return None
    # Normalising case/whitespace is safe; character substitutions are not done here.
    return "".join(text.split()).upper()


def _party(value: Any, path: str, warnings: list[str]) -> Party:
    if value is None:
        return Party()
    if not isinstance(value, dict):
        raise SchemaError(f"{path} must be an object.")
    return Party(
        name=_text(value.get("name"), f"{path}.name", warnings),
        gstin=_gstin(value.get("gstin"), f"{path}.gstin", warnings),
        address=_text(value.get("address"), f"{path}.address", warnings),
    )


def _line_item(raw: dict, path: str, warnings: list[str]) -> LineItem:
    quantity, unit_from_qty = parse_quantity(raw.get("quantity"))
    if raw.get("quantity") not in (None, "") and quantity is None:
        warnings.append(f"{path}.quantity: could not read '{raw.get('quantity')}'; left empty.")
    unit = _text(raw.get("unit"), f"{path}.unit", warnings) or unit_from_qty
    hsn = _text(raw.get("hsn_code"), f"{path}.hsn_code", warnings)
    if hsn:
        hsn = hsn.replace(" ", "")
    tax_rate = parse_percent(raw.get("tax_rate"))
    if raw.get("tax_rate") not in (None, "") and tax_rate is None:
        warnings.append(f"{path}.tax_rate: could not read '{raw.get('tax_rate')}'; left empty.")
    return LineItem(
        description=_text(raw.get("description"), f"{path}.description", warnings),
        hsn_code=hsn,
        quantity=quantity,
        unit=unit,
        rate=_number(raw.get("rate"), f"{path}.rate", warnings),
        taxable_amount=_number(raw.get("taxable_amount"), f"{path}.taxable_amount", warnings),
        tax_rate=tax_rate,
        amount=_number(raw.get("amount"), f"{path}.amount", warnings),
    )


def _known_fields(cls: type, data: dict) -> Any:
    allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
    return cls(**{k: v for k, v in data.items() if k in allowed})
