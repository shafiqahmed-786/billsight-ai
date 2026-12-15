"""Independent arithmetic validation of an extracted invoice.

Principles
* Extracted ("reported") and recomputed ("calculated") values are kept side by side; nothing is
  corrected.
* Every mismatch becomes its own CheckResult, so three wrong lines produce three failures.
* A check whose inputs are missing is reported as "skipped" with the reason. Missing numbers are
  never silently treated as zero, except for optional adjustments (discount, other charges,
  round-off) and tax components that are simply not printed; both are stated in the message.

Grand-total identity used:
    grand_total = subtotal - discount + (CGST + SGST + IGST + cess) + other_charges + round_off
"""
from __future__ import annotations

from src.schemas.invoice import Invoice
from src.schemas.validation import FAIL, PASS, SKIPPED, WARN, CheckResult


def _close(a: float, b: float, tolerance: float) -> bool:
    return abs(a - b) <= tolerance + 1e-9


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:,.2f}"


def validate_arithmetic(invoice: Invoice, tolerance: float = 0.50,
                        state_codes: tuple[str | None, str | None] = (None, None)) -> list[CheckResult]:
    results: list[CheckResult] = []
    results.extend(_check_lines(invoice, tolerance))
    results.append(_check_subtotal(invoice, tolerance))
    results.append(_check_total_tax(invoice, tolerance))
    results.append(_check_grand_total(invoice, tolerance))
    results.append(_check_cgst_sgst(invoice, tolerance))
    results.extend(_check_tax_regime(invoice, state_codes))
    results.append(_check_line_tax_rates(invoice, tolerance))
    return results


# ------------------------------------------------------------------ individual checks
def _check_lines(invoice: Invoice, tolerance: float) -> list[CheckResult]:
    results = []
    if not invoice.line_items:
        return [CheckResult("line_items_present", "Line items found", FAIL,
                            "No line items were extracted, so line arithmetic cannot be checked.")]
    for i, item in enumerate(invoice.line_items):
        label = f"Line {i + 1}: quantity x rate"
        value = item.line_value
        missing = [name for name, v in (("quantity", item.quantity), ("rate", item.rate),
                                        ("amount", value)) if v is None]
        if missing:
            results.append(CheckResult("line_qty_x_rate", label, SKIPPED,
                                       f"Cannot check: missing {', '.join(missing)}.", line_index=i,
                                       reported=value))
            continue
        calculated = item.quantity * item.rate
        diff = value - calculated
        if _close(value, calculated, tolerance):
            results.append(CheckResult("line_qty_x_rate", label, PASS,
                                       f"{item.quantity:g} x {_fmt(item.rate)} = {_fmt(calculated)} matches.",
                                       value, calculated, diff, i))
        else:
            results.append(CheckResult("line_qty_x_rate", label, FAIL,
                                       f"Printed amount {_fmt(value)} differs from {item.quantity:g} x "
                                       f"{_fmt(item.rate)} = {_fmt(calculated)} by {_fmt(diff)}.",
                                       value, calculated, diff, i))
        if (item.taxable_amount is not None and item.amount is not None and item.tax_rate is not None
                and not _close(item.amount, item.taxable_amount, tolerance)):
            expected = item.taxable_amount * (1 + item.tax_rate / 100)
            ok = _close(item.amount, expected, tolerance)
            results.append(CheckResult(
                "line_amount_incl_tax", f"Line {i + 1}: amount including tax", PASS if ok else FAIL,
                f"Line total {_fmt(item.amount)} vs taxable {_fmt(item.taxable_amount)} + "
                f"{item.tax_rate:g}% = {_fmt(expected)}.", item.amount, expected, item.amount - expected, i))
    return results


def _check_subtotal(invoice: Invoice, tolerance: float) -> CheckResult:
    label = "Subtotal = sum of line amounts"
    values = [item.line_value for item in invoice.line_items]
    if invoice.subtotal is None:
        return CheckResult("subtotal_vs_lines", label, SKIPPED,
                           "Subtotal / taxable value was not found on the document.")
    if not values or any(v is None for v in values):
        missing = sum(1 for v in values if v is None)
        return CheckResult("subtotal_vs_lines", label, SKIPPED,
                           f"Cannot check: {missing or 'all'} line amount(s) missing.", invoice.subtotal)
    calculated = sum(values)  # type: ignore[arg-type]
    diff = invoice.subtotal - calculated
    if _close(invoice.subtotal, calculated, tolerance):
        return CheckResult("subtotal_vs_lines", label, PASS,
                           f"Sum of {len(values)} line amounts = {_fmt(calculated)} matches.",
                           invoice.subtotal, calculated, diff)
    return CheckResult("subtotal_vs_lines", label, FAIL,
                       f"Printed subtotal {_fmt(invoice.subtotal)} differs from the sum of line amounts "
                       f"{_fmt(calculated)} by {_fmt(diff)}.", invoice.subtotal, calculated, diff)


def _component_sum(invoice: Invoice) -> tuple[float | None, list[str]]:
    present = {k: v for k, v in invoice.taxes.components().items() if v is not None}
    if not present:
        return None, []
    return sum(present.values()), sorted(present)


def _check_total_tax(invoice: Invoice, tolerance: float) -> CheckResult:
    label = "Total tax = CGST + SGST + IGST + cess"
    calculated, names = _component_sum(invoice)
    reported = invoice.taxes.total_tax
    if reported is None:
        return CheckResult("total_tax_vs_components", label, SKIPPED,
                           "No separate total-tax figure is printed; components are used directly.")
    if calculated is None:
        return CheckResult("total_tax_vs_components", label, SKIPPED,
                           "Total tax is printed but no tax components were found.", reported)
    diff = reported - calculated
    if _close(reported, calculated, tolerance):
        return CheckResult("total_tax_vs_components", label, PASS,
                           f"{' + '.join(n.upper() for n in names)} = {_fmt(calculated)} matches.",
                           reported, calculated, diff)
    return CheckResult("total_tax_vs_components", label, FAIL,
                       f"Printed total tax {_fmt(reported)} differs from {' + '.join(n.upper() for n in names)}"
                       f" = {_fmt(calculated)} by {_fmt(diff)}.", reported, calculated, diff)


def _check_grand_total(invoice: Invoice, tolerance: float) -> CheckResult:
    label = "Grand total reconciles"
    notes: list[str] = []
    if invoice.grand_total is None:
        return CheckResult("grand_total_reconciliation", label, SKIPPED,
                           "Grand total was not found on the document.")
    base = invoice.subtotal
    if base is None:
        values = [item.line_value for item in invoice.line_items]
        if values and all(v is not None for v in values):
            base = sum(values)  # type: ignore[arg-type]
            notes.append("subtotal not printed, used sum of line amounts")
        else:
            return CheckResult("grand_total_reconciliation", label, SKIPPED,
                               "Cannot check: neither a subtotal nor complete line amounts are available.",
                               invoice.grand_total)
    tax = invoice.taxes.total_tax
    if tax is None:
        tax, _ = _component_sum(invoice)
        if tax is None:
            tax = 0.0
            notes.append("no tax lines found, tax taken as 0")
    discount = invoice.discount or 0.0
    other = invoice.other_charges or 0.0
    round_off = invoice.round_off or 0.0
    calculated = base - discount + tax + other + round_off
    formula = (f"{_fmt(base)} - discount {_fmt(discount)} + tax {_fmt(tax)} + other {_fmt(other)}"
               f" + round-off {_fmt(round_off)} = {_fmt(calculated)}")
    suffix = f" ({'; '.join(notes)})" if notes else ""
    diff = invoice.grand_total - calculated
    if _close(invoice.grand_total, calculated, tolerance):
        return CheckResult("grand_total_reconciliation", label, PASS, f"{formula} matches.{suffix}",
                           invoice.grand_total, calculated, diff)
    return CheckResult("grand_total_reconciliation", label, FAIL,
                       f"Printed grand total {_fmt(invoice.grand_total)} differs from {formula} "
                       f"by {_fmt(diff)}.{suffix}", invoice.grand_total, calculated, diff)


def _check_cgst_sgst(invoice: Invoice, tolerance: float) -> CheckResult:
    label = "CGST equals SGST/UTGST"
    cgst, sgst = invoice.taxes.cgst, invoice.taxes.sgst
    if not cgst and not sgst:
        return CheckResult("cgst_equals_sgst", label, SKIPPED, "No CGST/SGST on this invoice.")
    if cgst is None or sgst is None:
        return CheckResult("cgst_equals_sgst", label, FAIL,
                           "Only one of CGST / SGST was found; intra-state tax is always split equally.",
                           cgst if cgst is not None else sgst)
    diff = cgst - sgst
    if _close(cgst, sgst, tolerance):
        return CheckResult("cgst_equals_sgst", label, PASS, f"CGST {_fmt(cgst)} = SGST {_fmt(sgst)}.",
                           cgst, sgst, diff)
    return CheckResult("cgst_equals_sgst", label, FAIL,
                       f"CGST {_fmt(cgst)} and SGST {_fmt(sgst)} differ by {_fmt(diff)}; they must be equal.",
                       cgst, sgst, diff)


def _check_tax_regime(invoice: Invoice, state_codes: tuple[str | None, str | None]) -> list[CheckResult]:
    label = "Tax type matches supply type"
    t = invoice.taxes
    has_igst = bool(t.igst)
    has_split = bool(t.cgst) or bool(t.sgst)
    if has_igst and has_split:
        return [CheckResult("tax_regime", label, FAIL,
                            "Both IGST and CGST/SGST are charged; a supply is either inter-state (IGST) "
                            "or intra-state (CGST+SGST).")]
    seller_state, buyer_state = state_codes
    if not (has_igst or has_split):
        return [CheckResult("tax_regime", label, SKIPPED, "No GST components found.")]
    if not seller_state or not buyer_state:
        return [CheckResult("tax_regime", label, SKIPPED,
                            "Need valid seller and buyer GSTIN state codes to compare with the tax type.")]
    same_state = seller_state == buyer_state
    if same_state and has_igst:
        return [CheckResult("tax_regime", label, WARN,
                            f"Seller and buyer are both in state {seller_state} but IGST is charged. "
                            "Valid only for special cases (e.g. SEZ, different place of supply); review.")]
    if not same_state and has_split:
        return [CheckResult("tax_regime", label, WARN,
                            f"Seller state {seller_state} differs from buyer state {buyer_state} but "
                            "CGST+SGST is charged. Check the place of supply; review.")]
    kind = "intra-state CGST+SGST" if same_state else "inter-state IGST"
    return [CheckResult("tax_regime", label, PASS, f"GSTIN state codes are consistent with {kind}.")]


def _check_line_tax_rates(invoice: Invoice, tolerance: float) -> CheckResult:
    label = "Tax matches line-item GST rates"
    items = invoice.line_items
    if not items or any(i.tax_rate is None or i.line_value is None for i in items):
        return CheckResult("tax_vs_line_rates", label, SKIPPED,
                           "Per-line GST rates are not printed for every line.")
    if invoice.discount:
        return CheckResult("tax_vs_line_rates", label, SKIPPED,
                           "Invoice-level discount present; its allocation across rates is not printed.")
    expected = sum(i.line_value * i.tax_rate / 100 for i in items)  # type: ignore[operator]
    gst = sum(v for v in (invoice.taxes.cgst, invoice.taxes.sgst, invoice.taxes.igst) if v)
    if not gst:
        return CheckResult("tax_vs_line_rates", label, SKIPPED, "No GST amounts found to compare.")
    # Per-line rounding can add up to half a paisa per line per component.
    allowed = tolerance + 0.01 * len(items)
    diff = gst - expected
    status = PASS if abs(diff) <= allowed else FAIL
    return CheckResult("tax_vs_line_rates", label, status,
                       f"GST charged {_fmt(gst)} vs sum of line value x rate = {_fmt(expected)}"
                       f"{'' if status == PASS else f' (difference {_fmt(diff)})'}.", gst, expected, diff)


ARITHMETIC_MISMATCH_CHECKS = {
    "line_qty_x_rate", "line_amount_incl_tax", "subtotal_vs_lines", "total_tax_vs_components",
    "grand_total_reconciliation", "cgst_equals_sgst", "tax_vs_line_rates", "line_items_present",
}
