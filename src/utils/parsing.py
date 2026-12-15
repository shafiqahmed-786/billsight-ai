"""Parsing helpers for Indian invoice conventions.

These functions never guess: when a value cannot be parsed confidently they return ``None``
and the caller keeps the original text.
"""
from __future__ import annotations

import math
import re
from datetime import datetime

_CURRENCY_TOKENS = re.compile(r"(?i)(?:₹|\bINR\b|\bRs\b\.?|/-)")
_NUMERIC_BODY = re.compile(r"^(?:\d+(?:\.\d+)?|\.\d+)$")
# Only the most common, low-risk OCR confusions inside numbers (O->0, l/I/|->1).
_OCR_DIGIT_MAP = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "|": "1"})
_NULL_STRINGS = {"", "null", "none", "n/a", "na", "nil", "-", "--", "not available"}


def is_null_string(value: str) -> bool:
    return value.strip().lower() in _NULL_STRINGS


def parse_amount(value: object, *, ocr_tolerant: bool = False) -> float | None:
    """Parse an amount such as '₹1,23,456.50', 'Rs. 1,234/-', '(-) 0.40' or '(120.00)'.

    Indian digit grouping (1,23,456) and western grouping (123,456) are both accepted because
    commas are simply removed. Returns None when the text is not a clean number.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    s = str(value).strip()
    if is_null_string(s):
        return None
    s = _CURRENCY_TOKENS.sub("", s)
    s = s.replace("\u00a0", "").replace(" ", "")
    negative = False
    if s.startswith("(-)"):
        negative, s = True, s[3:]
    elif s.startswith("(+)"):
        s = s[3:]
    if s.startswith("(") and s.endswith(")"):
        negative, s = True, s[1:-1]
    if s[:1] in ("-", "\u2212", "\u2013"):
        negative, s = True, s[1:]
    elif s.startswith("+"):
        s = s[1:]
    if ocr_tolerant:
        s = s.lstrip("\u2014_|~=\u2018\u2019'")  # table borders / stray marks read as leading characters
        s = s.translate(_OCR_DIGIT_MAP)
        s = re.sub(r"(?<=\d);(?=\d)", ",", s)  # OCR reads a grouping comma as a semicolon
    s = s.rstrip(".,;:").replace(",", "")
    if s.count(".") > 1:  # OCR sometimes reads a grouping comma as a period: 1.23,456.00
        head, _, tail = s.rpartition(".")
        s = head.replace(".", "") + "." + tail
    if not _NUMERIC_BODY.match(s):
        return None
    number = float(s)
    return -number if negative else number


_QTY_RE = re.compile(r"^\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*([A-Za-z][A-Za-z.]{0,9})?\s*$")


def parse_quantity(value: object) -> tuple[float | None, str | None]:
    """'10 Nos' -> (10.0, 'Nos'); '2.5kg' -> (2.5, 'kg'); '12' -> (12.0, None)."""
    if value is None or isinstance(value, bool):
        return None, None
    if isinstance(value, (int, float)):
        return (float(value) if math.isfinite(value) else None), None
    s = str(value).strip()
    if is_null_string(s):
        return None, None
    match = _QTY_RE.match(s)
    if not match:
        return None, None
    qty = float(match.group(1).replace(",", ""))
    unit = match.group(2).rstrip(".") if match.group(2) else None
    return qty, unit


def parse_percent(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.fullmatch(r"\s*(\d{1,2}(?:\.\d+)?)\s*%?\s*", str(value))
    return float(match.group(1)) if match else None


_DATE_FORMATS = [
    "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d/%m/%y", "%d-%m-%y", "%d.%m.%y",
    "%Y-%m-%d", "%Y/%m/%d",
    "%d-%b-%Y", "%d-%b-%y", "%d %b %Y", "%d %B %Y", "%d-%B-%Y", "%d/%b/%Y",
    "%d %b, %Y", "%d %B, %Y", "%b %d, %Y", "%B %d, %Y", "%b %d %Y", "%B %d %Y",
]
_NUMERIC_DMY = re.compile(r"^(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})$")


def parse_date(value: object) -> tuple[str | None, str | None]:
    """Return (ISO date, note). Numeric dates are read as DD/MM/YYYY (Indian convention).

    The note is set when a numeric date could also be read as MM/DD, so the UI can show it.
    """
    if value is None:
        return None, None
    s = str(value).strip()
    if is_null_string(s):
        return None, None
    s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s, flags=re.IGNORECASE)
    s = re.sub(r"\bSept\b", "Sep", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip(" .,")
    numeric = re.fullmatch(r"(\d{1,2})[\s./-](\d{1,2})[\s./-](\d{2,4})", s)
    if numeric:  # tolerate OCR dropping or changing a separator: '07 12.2026' -> '07/12/2026'
        s = "/".join(numeric.groups())
    for fmt in _DATE_FORMATS:
        try:
            parsed = datetime.strptime(s, fmt)
        except ValueError:
            continue
        if not 1990 <= parsed.year <= 2100:
            continue
        note = None
        numeric = _NUMERIC_DMY.match(s)
        if numeric and fmt.startswith("%d"):
            day, month = int(numeric.group(1)), int(numeric.group(2))
            if day <= 12 and month <= 12 and day != month:
                note = f"'{s}' read as DD/MM/YYYY (Indian convention); MM/DD would give a different date."
        return parsed.date().isoformat(), note
    return None, None


_DATE_SEARCH = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}"
    r"|\d{1,2}[\s/.-]\d{1,2}[\s/.-]\d{2,4}"
    r"|\d{1,2}(?:st|nd|rd|th)?[\s-]+[A-Za-z]{3,9},?[\s-]+\d{2,4}"
    r"|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})\b"
)


def find_date(text: str, *, require_valid: bool = True) -> str | None:
    """Find the first date-looking substring in free text (raw, as printed).

    With ``require_valid=False`` a date-shaped string that is not a real date (e.g. an OCR-damaged
    '42-Jan-2026') is returned too, so the original text can be kept and flagged.
    """
    for match in _DATE_SEARCH.finditer(text or ""):
        candidate = match.group(1)
        if not require_valid or parse_date(candidate)[0]:
            return candidate
    return None


_AMOUNT_TOKEN = re.compile(
    r"(?<![\w.])(?:\(-\)|\(\+\)|-|\u2212)?\s?(?:₹|Rs\.?|INR)?\s?"
    r"\(?\d{1,3}(?:,\s?\d{2,3})+(?:\.\d{1,2})?\)?(?![\w%])"
    r"|(?<![\w.])(?:\(-\)|\(\+\)|-|\u2212)?\s?(?:₹|Rs\.?|INR)?\s?\(?\d+(?:\.\d{1,2})?\)?(?![\w%.,])"
)


def find_amounts(text: str, *, ocr_tolerant: bool = False) -> list[float]:
    """All amount-like numbers in a line, left to right, ignoring percentages."""
    values: list[float] = []
    if ocr_tolerant:
        text = re.sub(r"(?<=\d);(?=\d)", ",", text or "")
    for match in _AMOUNT_TOKEN.finditer(text or ""):
        token = match.group(0).replace(", ", ",")
        number = parse_amount(token, ocr_tolerant=ocr_tolerant)
        if number is not None:
            values.append(number)
    return values


def round_money(value: float | None) -> float | None:
    return None if value is None else round(value + 0.0, 2)
