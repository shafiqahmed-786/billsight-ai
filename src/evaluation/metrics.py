"""Pure functions for comparing an extracted invoice with ground truth.

Normalisation and tolerance rules (also documented in evaluation_report.md):
* names / descriptions : case-folded, punctuation removed, whitespace collapsed
* invoice number, GSTIN, HSN : upper-cased, whitespace removed (punctuation kept: SE/2026-27/0142 != SE202627 0142)
* dates                : compared as ISO YYYY-MM-DD after parsing (DD/MM/YYYY convention for numeric dates)
* amounts              : equal if |difference| <= 0.01 INR. Values are copied from the document, never
                         computed, so exact equality to the paisa is the right bar.
* optional values (CGST/SGST/IGST/cess, discount, other charges, round-off): "not printed" (None) and 0 are equal.
* total_tax            : None means "not printed", so None must match None.
Nothing is "forgiven" beyond these rules: an OCR slip such as '3 m' -> '3m' counts as wrong.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

AMOUNT_TOLERANCE = 0.01
OPTIONAL_ZERO_FIELDS = ("cgst", "sgst", "igst", "cess")


def norm_name(value) -> str | None:
    if value is None:
        return None
    text = re.sub(r"[^\w\s]", " ", str(value).casefold())
    return " ".join(text.split()) or None


def norm_code(value) -> str | None:
    if value is None:
        return None
    return re.sub(r"\s+", "", str(value)).upper() or None


def numbers_equal(a, b, *, none_is_zero: bool = False, tol: float = AMOUNT_TOLERANCE) -> bool:
    if none_is_zero:
        a, b = a or 0.0, b or 0.0
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol + 1e-9


def similarity(a, b) -> float:
    a, b = norm_name(a) or "", norm_name(b) or ""
    return SequenceMatcher(None, a, b).ratio() if (a or b) else 1.0


def match_line_items(pred: list[dict], gt: list[dict], threshold: float = 0.6) -> list[tuple[int, int]]:
    """Pair each ground-truth item with its most similar unused predicted item (ties: closest position).

    Matching on description similarity (not list position) means one missed or spurious row does not
    shift and spoil every following row.
    """
    pairs: list[tuple[int, int]] = []
    used: set[int] = set()
    for gi, g in enumerate(gt):
        best, best_key = None, (0.0, 0.0)
        for pi, p in enumerate(pred):
            if pi in used:
                continue
            score = similarity(p.get("description"), g.get("description"))
            key = (score, -abs(pi - gi))
            if score >= threshold and key > best_key:
                best, best_key = pi, key
        if best is not None:
            pairs.append((gi, best))
            used.add(best)
    return pairs


def _line_value(item: dict):
    return item.get("taxable_amount") if item.get("taxable_amount") is not None else item.get("amount")


def compare_line_items(pred: list[dict], gt: list[dict]) -> dict:
    pairs = dict(match_line_items(pred, gt))
    counts = {k: 0 for k in ("description", "hsn_code", "quantity", "unit", "rate", "amount", "full")}
    mismatches: list[dict] = []
    for gi, g in enumerate(gt):
        p = pred[pairs[gi]] if gi in pairs else None
        if p is None:
            mismatches.append({"field": f"line_{gi + 1}", "expected": g.get("description"), "predicted": None,
                               "note": "line item not found"})
            continue
        ok = {
            "description": norm_name(p.get("description")) == norm_name(g.get("description")),
            "hsn_code": norm_code(p.get("hsn_code")) == norm_code(g.get("hsn_code")),
            "quantity": numbers_equal(p.get("quantity"), g.get("quantity"), tol=0.0005),
            "unit": norm_name(p.get("unit")) == norm_name(g.get("unit")),
            "rate": numbers_equal(p.get("rate"), g.get("rate")),
            "amount": numbers_equal(_line_value(p), _line_value(g)),
        }
        for key, value in ok.items():
            counts[key] += int(value)
            if not value:
                pk = _line_value(p) if key == "amount" else p.get(key)
                gk = _line_value(g) if key == "amount" else g.get(key)
                mismatches.append({"field": f"line_{gi + 1}.{key}", "expected": gk, "predicted": pk})
        counts["full"] += int(all(ok[k] for k in ("description", "hsn_code", "quantity", "rate", "amount")))
    return {"gt_items": len(gt), "pred_items": len(pred), "matched": len(pairs), "field_correct": counts,
            "count_match": len(gt) == len(pred), "mismatches": mismatches}


def compare_document(pred: dict, gt: dict) -> dict:
    """Compare one extracted invoice dict with its ground-truth dict."""
    fields: dict[str, bool] = {}
    mismatches: list[dict] = []

    def record(name: str, ok: bool, expected, predicted) -> None:
        fields[name] = ok
        if not ok:
            mismatches.append({"field": name, "expected": expected, "predicted": predicted})

    for role in ("seller", "buyer"):
        record(f"{role}_name", norm_name(pred[role]["name"]) == norm_name(gt[role]["name"]),
               gt[role]["name"], pred[role]["name"])
        record(f"{role}_gstin", norm_code(pred[role]["gstin"]) == norm_code(gt[role]["gstin"]),
               gt[role]["gstin"], pred[role]["gstin"])
    record("invoice_number", norm_code(pred["invoice_number"]) == norm_code(gt["invoice_number"]),
           gt["invoice_number"], pred["invoice_number"])
    record("invoice_date", pred["invoice_date"] == gt["invoice_date"], gt["invoice_date"], pred["invoice_date"])
    for key in OPTIONAL_ZERO_FIELDS:
        record(key, numbers_equal(pred["taxes"][key], gt["taxes"][key], none_is_zero=True),
               gt["taxes"][key], pred["taxes"][key])
    record("total_tax", numbers_equal(pred["taxes"]["total_tax"], gt["taxes"]["total_tax"]),
           gt["taxes"]["total_tax"], pred["taxes"]["total_tax"])
    for key in ("discount", "other_charges", "round_off"):
        record(key, numbers_equal(pred[key], gt[key], none_is_zero=True), gt[key], pred[key])
    for key in ("subtotal", "grand_total"):
        record(key, numbers_equal(pred[key], gt[key]), gt[key], pred[key])

    lines = compare_line_items(pred["line_items"], gt["line_items"])
    mismatches.extend(lines["mismatches"])
    all_lines_ok = (lines["count_match"] and lines["field_correct"]["full"] == lines["gt_items"])
    if not lines["count_match"]:
        mismatches.append({"field": "line_item_count", "expected": lines["gt_items"], "predicted": lines["pred_items"]})
    return {"fields": fields, "lines": lines, "exact_match": all(fields.values()) and all_lines_ok,
            "mismatches": mismatches}


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if precision is not None and recall is not None else None)
    return {"precision": precision, "recall": recall, "f1": f1}


def rate(correct: int, total: int) -> float | None:
    return correct / total if total else None
