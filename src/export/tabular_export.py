"""CSV and Excel export.

* CSV: one row per line item, invoice-level fields repeated (easy to load into pandas / Excel).
* Excel: Summary (one row per invoice), Line items, Checks (every validation result), GSTIN.
Text cells that start with = + - @ are prefixed with an apostrophe so that content copied from an
untrusted invoice can never run as a spreadsheet formula (CSV/formula injection).
"""
from __future__ import annotations

import csv
import io
from typing import Iterable

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

CSV_COLUMNS = [
    "source_file", "invoice_number", "invoice_date", "seller_name", "seller_gstin", "seller_gstin_status",
    "buyer_name", "buyer_gstin", "buyer_gstin_status", "line_no", "description", "hsn_code", "quantity", "unit",
    "rate", "tax_rate_percent", "line_amount", "subtotal", "discount", "other_charges", "cgst", "sgst", "igst",
    "cess", "total_tax", "round_off", "grand_total", "arithmetic_checks_failed", "needs_review",
    "confidence", "extraction_method", "is_fallback",
]


def safe_cell(value):
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def _gstin_status(inv: dict, role: str) -> str | None:
    for check in inv.get("validation", {}).get("gstin_checks", []):
        if check.get("role") == role:
            return check.get("status")
    return None


def invoice_rows(inv: dict, source_file: str = "") -> list[dict]:
    meta, validation = inv.get("extraction_metadata", {}), inv.get("validation", {})
    base = {
        "source_file": source_file, "invoice_number": inv.get("invoice_number"),
        "invoice_date": inv.get("invoice_date") or inv.get("invoice_date_raw"),
        "seller_name": inv["seller"]["name"], "seller_gstin": inv["seller"]["gstin"],
        "seller_gstin_status": _gstin_status(inv, "seller"),
        "buyer_name": inv["buyer"]["name"], "buyer_gstin": inv["buyer"]["gstin"],
        "buyer_gstin_status": _gstin_status(inv, "buyer"),
        "subtotal": inv.get("subtotal"), "discount": inv.get("discount"), "other_charges": inv.get("other_charges"),
        "cgst": inv["taxes"]["cgst"], "sgst": inv["taxes"]["sgst"], "igst": inv["taxes"]["igst"],
        "cess": inv["taxes"]["cess"], "total_tax": inv["taxes"]["total_tax"], "round_off": inv.get("round_off"),
        "grand_total": inv.get("grand_total"),
        "arithmetic_checks_failed": validation.get("summary", {}).get("arithmetic_failed"),
        "needs_review": validation.get("needs_review"), "confidence": meta.get("confidence"),
        "extraction_method": meta.get("method"), "is_fallback": meta.get("is_fallback"),
    }
    items = inv.get("line_items") or [None]
    rows = []
    for number, item in enumerate(items, start=1):
        row = dict(base)
        if item:
            row.update(line_no=number, description=item["description"], hsn_code=item["hsn_code"],
                       quantity=item["quantity"], unit=item["unit"], rate=item["rate"],
                       tax_rate_percent=item["tax_rate"],
                       line_amount=item["taxable_amount"] if item["taxable_amount"] is not None else item["amount"])
        rows.append(row)
    return rows


def to_csv(invoices: Iterable[tuple[str, dict]]) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for name, inv in invoices:
        for row in invoice_rows(inv, name):
            writer.writerow({k: safe_cell(v) for k, v in row.items()})
    return buffer.getvalue().encode("utf-8-sig")  # BOM so Excel opens UTF-8 correctly


_HEADER_FILL = PatternFill("solid", fgColor="2B2F77")
_STATUS_FILL = {"fail": "F8D7D4", "warn": "FBE9C6", "pass": "DDF0E4", "skipped": "ECEEF4", "invalid": "F8D7D4",
                "valid": "DDF0E4", "missing": "FBE9C6"}


def _sheet(ws, headers: list[str], rows: list[list], widths: list[int] | None = None) -> None:
    ws.append(headers)
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = _HEADER_FILL
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    for row in rows:
        ws.append([safe_cell(v) for v in row])
    ws.freeze_panes = "A2"
    for i, header in enumerate(headers, start=1):
        ws.column_dimensions[get_column_letter(i)].width = (widths[i - 1] if widths else max(12, min(40, len(header) + 4)))


def to_xlsx(invoices: Iterable[tuple[str, dict]]) -> bytes:
    invoices = list(invoices)
    wb = Workbook()
    summary = wb.active
    summary.title = "Summary"
    line_ws, checks_ws, gstin_ws = (wb.create_sheet(n) for n in ("Line items", "Checks", "GSTIN"))

    summary_rows, line_rows, check_rows, gstin_rows = [], [], [], []
    for name, inv in invoices:
        meta, val = inv["extraction_metadata"], inv["validation"]
        summary_rows.append([
            name, inv["invoice_number"], inv["invoice_date"] or inv["invoice_date_raw"], inv["seller"]["name"],
            inv["seller"]["gstin"], inv["buyer"]["name"], inv["buyer"]["gstin"], inv["subtotal"], inv["discount"],
            inv["taxes"]["cgst"], inv["taxes"]["sgst"], inv["taxes"]["igst"], inv["taxes"]["cess"],
            inv["taxes"]["total_tax"], inv["other_charges"], inv["round_off"], inv["grand_total"],
            "Needs review" if val["needs_review"] else "OK", val["summary"].get("arithmetic_failed"),
            meta.get("confidence"), meta.get("method") + (" (fallback)" if meta.get("is_fallback") else "")])
        for n, item in enumerate(inv["line_items"], start=1):
            line_rows.append([name, n, item["description"], item["hsn_code"], item["quantity"], item["unit"],
                              item["rate"], item["tax_rate"],
                              item["taxable_amount"] if item["taxable_amount"] is not None else item["amount"]])
        for check in val["arithmetic_checks"]:
            check_rows.append([name, check["label"], check["status"], check["reported"], check["calculated"],
                               check["difference"], check["message"]])
        for check in val["gstin_checks"]:
            gstin_rows.append([name, check["role"], check["normalized"], check["status"], check["state_name"],
                               check["message"]])

    _sheet(summary, ["Source file", "Invoice no.", "Date", "Seller", "Seller GSTIN", "Buyer", "Buyer GSTIN",
                     "Subtotal", "Discount", "CGST", "SGST", "IGST", "Cess", "Total tax", "Other charges",
                     "Round off", "Grand total", "Review status", "Failed arithmetic checks", "Confidence", "Method"],
           summary_rows, [34, 20, 12, 30, 18, 30, 18] + [12] * 10 + [14, 12, 12, 22])
    _sheet(line_ws, ["Source file", "#", "Description", "HSN/SAC", "Qty", "Unit", "Rate", "GST %", "Amount"],
           line_rows, [34, 5, 40, 12, 10, 8, 14, 8, 14])
    _sheet(checks_ws, ["Source file", "Check", "Status", "Reported", "Calculated", "Difference", "Explanation"],
           check_rows, [34, 34, 10, 14, 14, 14, 90])
    _sheet(gstin_ws, ["Source file", "Party", "GSTIN", "Status", "State", "Explanation"], gstin_rows,
           [34, 10, 20, 10, 22, 90])
    for ws, status_col in ((checks_ws, 3), (gstin_ws, 4)):
        for row in ws.iter_rows(min_row=2):
            fill = _STATUS_FILL.get(str(row[status_col - 1].value))
            if fill:
                row[status_col - 1].fill = PatternFill("solid", fgColor=fill)
    for ws in (summary, line_ws, checks_ws):
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                if isinstance(cell.value, float):
                    cell.number_format = "#,##0.00"
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
