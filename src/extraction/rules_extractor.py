"""Deterministic, rules-based invoice extractor (the local FALLBACK path).

This is NOT equivalent to LLM extraction and is always labelled as a fallback in the output.
It works from word positions, not just text:

* header region  : labels such as "Invoice No", "Date", "Bill To", "Supplier", "GSTIN" are found and
                   their values are read from the same segment, the next segment, or the line below
                   in the same column (so side-by-side Supplier | Receiver blocks work);
* line-item table: the header row defines column boundaries (description, HSN, qty, rate, ...); each
                   row's words are assigned to the nearest column;
* totals block   : labelled rows (Sub Total, CGST, SGST, IGST, Cess, Round Off, Grand Total ...).

It never invents values: anything it cannot find stays ``None`` and is reported in warnings.
Layouts it has not seen may fail; that is exactly what the evaluation measures.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from src.ingestion.layout import DocumentText, Line, Segment, Word
from src.schemas.invoice import Invoice
from src.utils.parsing import find_amounts, find_date, parse_amount, parse_percent, parse_quantity
from src.validation.gstin_validator import normalize_gstin, repair_ocr_gstin

TITLE_RE = re.compile(r"\b(tax\s*invoice|invoice|original|duplicate|triplicate|bill\s*of\s*supply|cash\s*memo|"
                      r"credit\s*note|debit\s*note|proforma|estimate|for\s*recipient)\b", re.I)
NOT_NAME_RE = re.compile(r"gstin|invoice\s*(no|date|#)|bill\s*no|\bdate\b|phone|mobile|e-?mail|state\s*:|pan\s*:|"
                         r"^ph\b|^tel\b|^\+?\d[\d\s-]{6,}$", re.I)
SELLER_LABEL_RE = re.compile(r"^(?:seller|supplier|sold\s*by|billed\s*by|vendor|from)\s*(?:\([^)]*\))?\s*[:\-]?\s*(.*)$", re.I)
BUYER_LABEL_RE = re.compile(
    r"^(?:bill(?:ed)?\s*to|buyer|customer|details\s*of\s*receiver(?:\s*\([^)]*\))?|receiver|sold\s*to|"
    r"client|recipient)\s*(?:\([^)]*\))?\s*[:\-]?\s*(.*)$", re.I)
ADDRESS_STOP_RE = re.compile(r"gstin|gst\s*no|phone|mobile|e-?mail|state|pan\b|place\s*of\s*supply|invoice|"
                             r"s\.?\s*no|^sr\b|bill\s*no|dated?\b|description|customer|particulars", re.I)
GSTIN_STRICT_RE = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9]\b")
GSTIN_LABEL_RE = re.compile(r"\b(?:gstin(?:\s*/\s*uin)?|gst\s*(?:no|number|in)\.?|uin)\b\s*[:\-.]?\s*", re.I)

INVOICE_NO_RE = re.compile(r"(?:tax\s*)?(?:invoice|inv|bill)\s*(?:no\b|number\b|num\b|#)\.?\s*[:#\-]?\s*(.*)$", re.I)
DATE_LABELS = [
    re.compile(r"\binvoice\s*date\b\s*[:\-]?\s*(.*)$", re.I),
    re.compile(r"\bdate\s*of\s*invoice\b\s*[:\-]?\s*(.*)$", re.I),
    re.compile(r"\bbill\s*date\b\s*[:\-]?\s*(.*)$", re.I),
    re.compile(r"\bdated\b\s*[:\-]?\s*(.*)$", re.I),
    re.compile(r"^date\b\s*[:\-]?\s*(.*)$", re.I),
]
NON_INVOICE_DATE_RE = re.compile(r"due|order|\bpo\b|delivery|payment|ship|supply", re.I)

HEADER_CLASSES = [
    ("hsn", re.compile(r"^(hsn|sac)", re.I)),
    ("qty", re.compile(r"^(qty|quantity|qnty|quan)\.?$", re.I)),
    ("gst", re.compile(r"^(gst|tax|igst|vat)\s*%?$", re.I)),
    ("rate", re.compile(r"^(rate|price|mrp)", re.I)),
    ("unit", re.compile(r"^(unit|uom)$", re.I)),
    ("amount", re.compile(r"^(amount|value|taxable|total|amt)", re.I)),
    ("sno", re.compile(r"^(s\.?\s?no\.?|sr\.?|sl\.?|sno|#)$", re.I)),
    ("desc", re.compile(r"^(description|particulars|item|items|goods|product|details)$", re.I)),
]

TABLE_END_RE = re.compile(
    r"^(sub[\s-]*total|total\b|grand|cgst|sgst|utgst|igst|cess|round|discount|less\b|freight|net\s*amount|"
    r"amount\s*in\s*words|total\s*invoice|bank\b|for\b|authori[sz]ed|taxable|rupees)", re.I)
SKIP_LINE_RE = re.compile(r"continued|page\s*\d+\s*of\s*\d+|synthetic sample|carried forward|e\s*&\s*o\s*\.?e", re.I)
WORDS_LINE_RE = re.compile(r"in\s*words|\brupees\b.*\bonly\b", re.I)

TOTAL_RULES: list[tuple[str, re.Pattern]] = [
    ("total_tax", re.compile(r"\b(?:total\s*(?:gst|tax)(?:\s*amount)?|(?:gst|tax)\s*total)\b", re.I)),
    ("cess", re.compile(r"\bcess\b", re.I)),
    ("cgst", re.compile(r"\bcgst\b", re.I)),
    ("sgst", re.compile(r"\b(?:sgst|utgst)\b", re.I)),
    ("igst", re.compile(r"\bigst\b", re.I)),
    ("discount", re.compile(r"\bdiscount\b", re.I)),
    ("other", re.compile(r"\b(?:freight|shipping|packing|forwarding|delivery\s*charges?|handling|transport|courier|"
                         r"other\s*charges?|installation\s*charges?)\b", re.I)),
    ("round_off", re.compile(r"\bround(?:ed|ing)?[\s-]*off\b|\brounding\b", re.I)),
    ("subtotal", re.compile(r"\bsub[\s-]*total\b|\btotal\s*taxable(?:\s*value|\s*amount)?\b|"
                            r"\btaxable\s*(?:value|amount)\b|\btotal\s*before\s*tax\b", re.I)),
    ("grand_total", re.compile(r"\b(?:grand\s*total|invoice\s*total|invoice\s*value|net\s*amount(?:\s*payable)?|"
                               r"total\s*amount\s*payable|amount\s*payable|net\s*payable|total\s*payable|"
                               r"total\s*due|balance\s*due)\b", re.I)),
    ("grand_total_fallback", re.compile(r"^total\b(?!\s*(?:qty|quantity|tax|gst|taxable))", re.I)),
]


@dataclass
class Column:
    cls: str
    x0: float
    x1: float


class RulesExtractor:
    def __init__(self, doc: DocumentText):
        self.doc = doc
        self.ocr = any(p.source == "ocr" for p in doc.pages)
        self.page_width = {p.page_number: p.width or 1.0 for p in doc.pages}
        self.lines: list[Line] = doc.lines
        self.warnings: list[str] = []

    # ------------------------------------------------------------------ public
    def extract(self) -> tuple[dict, list[str]]:
        table = self._find_table_header()
        header_end = table[0] if table else min(len(self.lines), max(12, len(self.lines) // 3))
        seller_name, buyer_name, buyer_ref, seller_ref = self._parties(header_end)
        gstins = self._gstins(header_end, buyer_ref, seller_ref)
        number = self._invoice_number(header_end)
        date_raw = self._invoice_date(header_end)
        items, table_end = self._line_items(table) if table else ([], None)
        if not table:
            self.warnings.append("Could not locate the line-item table header; no line items extracted.")
        totals = self._totals(table_end if table_end is not None else header_end)
        payload = {
            "document_type": "bill_of_supply" if re.search(r"bill\s*of\s*supply", self.doc.full_text, re.I) else "invoice",
            "seller": {"name": seller_name, "gstin": gstins.get("seller"),
                       "address": self._address(seller_ref, header_end, buyer_ref)},
            "buyer": {"name": buyer_name, "gstin": gstins.get("buyer"),
                      "address": self._address(buyer_ref, header_end, None)},
            "invoice_number": number, "invoice_date": date_raw, "invoice_date_raw": date_raw,
            "currency": "INR", "line_items": items,
            "taxes": {k: totals.get(k) for k in ("cgst", "sgst", "igst", "cess", "total_tax")},
            "subtotal": totals.get("subtotal"), "discount": totals.get("discount"),
            "other_charges": totals.get("other"), "round_off": totals.get("round_off"),
            "grand_total": totals.get("grand_total"),
        }
        return payload, self.warnings

    # ------------------------------------------------------------------ helpers
    def _rel(self, x: float, line: Line) -> float:
        return x / self.page_width.get(line.page, 1.0)

    def _num(self, text: str) -> float | None:
        return parse_amount(text, ocr_tolerant=self.ocr)

    def _column_segment(self, line: Line, rel_x0: float, tol: float = 0.07) -> Segment | None:
        best, best_d = None, 9.0
        for seg in line.segments:
            d = abs(self._rel(seg.x0, line) - rel_x0)
            if d < best_d:
                best, best_d = seg, d
        return best if best is not None and best_d <= tol else None

    # ------------------------------------------------------------------ line-item table
    def _classify_header(self, line: Line) -> list[Column] | None:
        words = [w for w in line.words if w.text.strip("|")]
        columns: list[Column] = []
        for i, word in enumerate(words):
            token = re.sub(r"^[^A-Za-z#]+|[^A-Za-z%.#]+$", "", word.text)  # OCR junk such as '=item'
            cls = next((name for name, rx in HEADER_CLASSES if rx.match(token)), None)
            if cls == "unit" and i + 1 < len(words) and re.match(r"^(price|rate)", words[i + 1].text, re.I) \
                    and words[i + 1].x0 - word.x1 < 0.8 * word.height:  # same phrase: "Unit Price"
                cls = "rate"
            if cls is None:
                if columns:
                    columns[-1].x1 = max(columns[-1].x1, word.x1)
                continue
            if columns and columns[-1].cls == cls:
                columns[-1].x1 = max(columns[-1].x1, word.x1)
            else:
                columns.append(Column(cls, word.x0, word.x1))
        for left, right in zip(columns, columns[1:]):
            if left.cls == "desc":  # long descriptions run far beyond the short header text
                left.x1 = max(left.x1, right.x0 - 1)
        classes = {c.cls for c in columns}
        if "desc" in classes and len(classes & {"hsn", "qty", "rate", "amount"}) >= 2:
            return columns
        return None

    def _find_table_header(self) -> tuple[int, list[Column]] | None:
        for index, line in enumerate(self.lines):
            columns = self._classify_header(line)
            if columns:
                return index, columns
        return None

    def _assign_columns(self, line: Line, columns: list[Column]) -> dict[str, list[Word]]:
        cells: dict[str, list[Word]] = {c.cls: [] for c in columns}
        for word in line.words:
            if not word.text.strip("|"):
                continue
            best, best_key = None, (9e9, 9e9)
            for col in columns:
                dist = 0.0 if col.x0 <= word.x1 and word.x0 <= col.x1 else min(abs(word.x0 - col.x1), abs(word.x1 - col.x0))
                key = (dist, abs(word.xc - (col.x0 + col.x1) / 2))
                if key < best_key:
                    best, best_key = col, key
            cells[best.cls].append(word)  # type: ignore[union-attr]
        return cells

    def _line_items(self, table: tuple[int, list[Column]]) -> tuple[list[dict], int]:
        start, columns = table
        items: list[dict] = []
        last_y: float | None = None
        index = start + 1
        row_height = None
        while index < len(self.lines):
            line = self.lines[index]
            text = line.text.strip()
            first = line.segments[0].text if line.segments else ""
            if self._classify_header(line):  # repeated header on the next page
                index += 1
                continue
            if SKIP_LINE_RE.search(text):
                index += 1
                continue
            if TABLE_END_RE.match(first) and items:
                break
            cells = self._assign_columns(line, columns)
            joined = {cls: " ".join(w.text for w in ws).strip() for cls, ws in cells.items()}
            numeric_present = any(joined.get(c) and re.search(r"\d", joined[c]) for c in ("qty", "rate", "amount"))
            if numeric_present:
                item = self._parse_row(joined)
                if item["description"] or item["amount"] is not None:
                    items.append(item)
                    last_y = line.y
                    row_height = row_height or max(w.height for w in line.words)
            elif items and joined.get("desc") and last_y is not None and row_height and (line.y - last_y) < 2.4 * row_height \
                    and not any(joined.get(c) for c in ("hsn", "qty", "rate", "amount")):
                items[-1]["description"] = f"{items[-1]['description'] or ''} {joined['desc']}".strip()
                last_y = line.y
            elif items:
                break
            index += 1
        return items, index

    def _parse_row(self, cells: dict[str, str]) -> dict:
        desc = re.sub(r"\s*\|\s*", " ", cells.get("desc", "")).strip() or None
        hsn_raw = re.sub(r"[\s|]", "", cells.get("hsn", ""))
        if self.ocr:
            hsn_raw = hsn_raw.translate(str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1"}))
        hsn = hsn_raw if re.fullmatch(r"\d{4,8}", hsn_raw) else None
        qty, unit = parse_quantity(cells.get("qty", "").replace("|", "").strip() or None)
        if cells.get("unit"):
            unit = cells["unit"].strip("| ") or unit
        gst = cells.get("gst", "")
        return {
            "description": desc, "hsn_code": hsn, "quantity": qty, "unit": unit,
            "rate": self._num(cells.get("rate", "")), "taxable_amount": None,
            "tax_rate": parse_percent(gst) if gst else None,
            "amount": self._num(cells.get("amount", "")),
        }

    # ------------------------------------------------------------------ parties
    def _find_label(self, regex: re.Pattern, limit: int, skip_gst: bool = True) -> tuple[int, Segment, str] | None:
        for index in range(min(limit, len(self.lines))):
            for seg in self.lines[index].segments:
                match = regex.match(seg.text.strip())
                if match:
                    rest = match.group(1).strip(" :-")
                    if skip_gst and re.match(r"(gstin|gst|mobile|phone|ph\b|state|pan)", rest, re.I):
                        rest = ""
                        if regex is BUYER_LABEL_RE and re.match(r"customer\s*(gstin|mobile)", seg.text.strip(), re.I):
                            continue
                    if regex is BUYER_LABEL_RE and re.match(r"customer\s*(gstin|mobile|phone)", seg.text.strip(), re.I):
                        continue
                    return index, seg, rest
        return None

    def _next_in_column(self, line_index: int, seg: Segment, limit: int, *, name: bool = False) -> str | None:
        """Text of the first segment below ``seg`` in the same column (optionally name-like only)."""
        rel = self._rel(seg.x0, self.lines[line_index])
        for index in range(line_index + 1, min(limit, len(self.lines))):
            candidate = self._column_segment(self.lines[index], rel)
            text = candidate.text.strip(" |") if candidate else ""
            if text and (not name or self._looks_like_name(text)):
                return text
        return None

    def _looks_like_name(self, text: str) -> bool:
        letters = sum(ch.isalpha() for ch in text)
        return letters >= 3 and not NOT_NAME_RE.search(text) and not TITLE_RE.fullmatch(text.strip())

    def _parties(self, limit: int):
        buyer_hit = self._find_label(BUYER_LABEL_RE, limit)
        seller_hit = self._find_label(SELLER_LABEL_RE, limit)
        buyer_name = buyer_ref = seller_name = seller_ref = None
        if buyer_hit:
            idx, seg, rest = buyer_hit
            rest = re.sub(r"^name\s*[:\-]\s*", "", rest, flags=re.I)
            buyer_name = rest or self._next_in_column(idx, seg, limit, name=True)
            if buyer_name:
                buyer_name = re.sub(r"^name\s*[:\-]\s*", "", buyer_name, flags=re.I).strip()
                buyer_name = re.sub(r"^[^\w(]+|[\s|,;:]+$", "", buyer_name) or None
            buyer_ref = (idx, self._rel(seg.x0, self.lines[idx]))
        else:
            self.warnings.append("No 'Bill To' / 'Buyer' / 'Customer' label found; buyer not extracted.")
        if seller_hit:
            idx, seg, rest = seller_hit
            seller_name = rest or self._next_in_column(idx, seg, limit, name=True)
            seller_name = re.sub(r"^[^\w(]+|[\s|,;:]+$", "", seller_name or "") or None
            seller_ref = (idx, self._rel(seg.x0, self.lines[idx]))
        else:
            heights = sorted(w.height for ln in self.lines[:limit] for w in ln.words)
            typical = heights[len(heights) // 2] if heights else 0.0
            for idx in range(min(limit, len(self.lines))):
                for seg in self.lines[idx].segments:
                    seg_height = sorted(w.height for w in seg.words)[len(seg.words) // 2]
                    # the business name is printed larger than body text; small print is not a candidate
                    if seg_height < 0.95 * typical:
                        continue
                    if self._looks_like_name(seg.text) and not TITLE_RE.search(seg.text) \
                            and not BUYER_LABEL_RE.match(seg.text):
                        seller_name, seller_ref = seg.text.strip(), (idx, self._rel(seg.x0, self.lines[idx]))
                        break
                if seller_name:
                    break
            if seller_name:
                self.warnings.append("Seller name taken from the first text line (no 'Seller'/'Supplier' label).")
        return seller_name, buyer_name, buyer_ref, seller_ref

    def _address(self, ref: tuple[int, float] | None, limit: int, other_ref: tuple[int, float] | None) -> str | None:
        if not ref:
            return None
        idx, rel_x = ref
        parts: list[str] = []
        start = idx + 1
        # when the party name is on its own line below a label, skip the name line
        first = self._column_segment(self.lines[start], rel_x) if start < len(self.lines) else None
        label_line = self.lines[idx]
        label_seg = self._column_segment(label_line, rel_x)
        if label_seg and (BUYER_LABEL_RE.match(label_seg.text) or SELLER_LABEL_RE.match(label_seg.text)):
            rest = (BUYER_LABEL_RE.match(label_seg.text) or SELLER_LABEL_RE.match(label_seg.text)).group(1).strip(" :-")  # type: ignore[union-attr]
            if not rest and first:
                start += 1
        for index in range(start, min(limit, len(self.lines))):
            seg = self._column_segment(self.lines[index], rel_x)
            if not seg:
                break
            text = seg.text.strip(" |")
            if not text or ADDRESS_STOP_RE.search(text):
                break
            parts.append(text)
            if len(parts) >= 3:
                break
        return ", ".join(parts) or None

    # ------------------------------------------------------------------ GSTIN
    def _gstins(self, limit: int, buyer_ref, seller_ref) -> dict[str, str]:
        found: list[tuple[int, float, str]] = []
        for index in range(min(limit, len(self.lines))):
            line = self.lines[index]
            for seg in line.segments:
                value = None
                label = GSTIN_LABEL_RE.search(seg.text)
                if label:
                    parts = re.split(r"\s+", seg.text[label.end():].strip()) if seg.text[label.end():].strip() else []
                    token = re.sub(r"[^A-Za-z0-9]", "", parts[0]) if parts else ""
                    for extra in parts[1:3]:  # OCR sometimes breaks a GSTIN with a space: '27AAHCV5590E 1Z1'
                        if len(token) >= 15:
                            break
                        token += re.sub(r"[^A-Za-z0-9]", "", extra)
                    if 12 <= len(token) <= 16:
                        value = token
                if value is None:
                    strict = GSTIN_STRICT_RE.search(seg.text)
                    value = strict.group(0) if strict else None
                if value:
                    found.append((index, self._rel(seg.x0, line), value.upper()))
        result: dict[str, str] = {}
        for index, rel_x, value in found:
            role = "seller"
            if buyer_ref and index >= buyer_ref[0] and rel_x >= buyer_ref[1] - 0.07:
                role = "buyer"
            if role in result:
                continue
            result[role] = self._maybe_repair(role, value)
        if not buyer_ref and len(found) > 1 and "buyer" not in result:
            result["buyer"] = self._maybe_repair("buyer", found[1][2])
        return result

    def _maybe_repair(self, role: str, value: str) -> str:
        normalized = normalize_gstin(value) or value
        if self.ocr:
            repaired, changed = repair_ocr_gstin(normalized)
            if changed:
                diffs = ", ".join(f"position {i + 1}: '{a}'->'{b}'" for i, (a, b) in enumerate(zip(normalized, repaired)) if a != b)
                if len(normalized) != len(repaired):
                    diffs = f"removed a stray character ({len(normalized)} -> {len(repaired)} characters)"
                self.warnings.append(
                    f"{role.capitalize()} GSTIN read by OCR as '{normalized}' was corrected to '{repaired}' "
                    f"({diffs}); the corrected value passes the checksum. Verify against the document.")
                return repaired
        return normalized

    # ------------------------------------------------------------------ number and date
    def _invoice_number(self, limit: int) -> str | None:
        for index in range(min(limit, len(self.lines))):
            line = self.lines[index]
            for s_idx, seg in enumerate(line.segments):
                match = INVOICE_NO_RE.search(seg.text)
                if not match:
                    continue
                rest = match.group(1).strip()
                if not rest and s_idx + 1 < len(line.segments):
                    rest = line.segments[s_idx + 1].text.strip()
                if not rest:
                    rest = self._next_in_column(index, seg, limit) or ""
                token = re.split(r"\s+", rest)[0].strip(".,;:") if rest else ""
                if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9/\-_.]{2,39}", token) and re.search(r"\d", token):
                    return token
        self.warnings.append("Invoice number not found.")
        return None

    def _invoice_date(self, limit: int) -> str | None:
        for regex in DATE_LABELS:
            for index in range(min(limit, len(self.lines))):
                line = self.lines[index]
                for s_idx, seg in enumerate(line.segments):
                    match = regex.search(seg.text)
                    if not match or NON_INVOICE_DATE_RE.search(seg.text[: match.start()] + seg.text[match.start(): match.end()].split(":")[0]):
                        continue
                    rest = match.group(1)
                    candidate = find_date(rest)
                    if not candidate and s_idx + 1 < len(line.segments):
                        candidate = find_date(line.segments[s_idx + 1].text)
                    if candidate:
                        return candidate
        for index in range(min(limit, len(self.lines))):
            candidate = find_date(self.lines[index].text)
            if candidate:
                self.warnings.append("Invoice date taken from an unlabelled date in the header.")
                return candidate
        for regex in DATE_LABELS:  # labelled but unreadable (e.g. OCR-damaged): keep the text, flag it
            for index in range(min(limit, len(self.lines))):
                line = self.lines[index]
                for s_idx, seg in enumerate(line.segments):
                    match = regex.search(seg.text)
                    if match and not NON_INVOICE_DATE_RE.search(seg.text[: match.end()]):
                        rest = match.group(1) or (line.segments[s_idx + 1].text if s_idx + 1 < len(line.segments) else "")
                        raw = find_date(rest, require_valid=False)
                        if raw:
                            return raw
        self.warnings.append("Invoice date not found.")
        return None

    # ------------------------------------------------------------------ totals
    def _totals(self, start: int) -> dict[str, float]:
        out: dict[str, float] = {}
        others: list[float] = []
        fallback_total: float | None = None
        for index in range(start, len(self.lines)):
            line = self.lines[index]
            text = line.text
            if WORDS_LINE_RE.search(text) or SKIP_LINE_RE.search(text):
                continue
            for key, regex in TOTAL_RULES:
                if not regex.search(text):
                    continue
                amounts = find_amounts(text, ocr_tolerant=self.ocr)
                if not amounts:
                    break
                value = amounts[-1]
                if key == "other":
                    others.append(abs(value))
                elif key == "grand_total_fallback":
                    fallback_total = value
                elif key == "grand_total":
                    out["grand_total"] = value
                elif key == "discount":
                    out.setdefault("discount", abs(value))
                else:
                    out.setdefault(key, value)
                break
        if others:
            out["other"] = round(sum(others), 2)
        if "grand_total" not in out and fallback_total is not None:
            out["grand_total"] = fallback_total
            self.warnings.append("Grand total taken from a plain 'Total' row; verify.")
        return out


def extract_with_rules(doc: DocumentText) -> tuple[Invoice, list[str]]:
    """Run the rules extractor and pass its result through the same schema gate as the LLM path."""
    payload, warnings = RulesExtractor(doc).extract()
    invoice, coercion = Invoice.from_dict(payload)
    return invoice, warnings + coercion
