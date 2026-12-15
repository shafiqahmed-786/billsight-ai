"""JSON / CSV / Excel export, including spreadsheet-formula injection protection."""
import csv
import io
import json
import logging
import unittest

import openpyxl

from tests.helpers import make_invoice
from src.export.json_export import to_json
from src.export.tabular_export import CSV_COLUMNS, invoice_rows, safe_cell, to_csv, to_xlsx
from src.utils.logging_config import RedactSecretsFilter
from src.validation.invoice_validator import validate_invoice


def validated(**kw) -> dict:
    inv = make_invoice(**kw)
    validate_invoice(inv, None)
    inv.extraction_metadata.method = "rules"
    return inv.to_dict()


class TestJson(unittest.TestCase):
    def test_json_round_trips_exactly(self):
        d = validated()
        self.assertEqual(json.loads(to_json(d)), d)

    def test_unicode_is_preserved(self):
        d = validated(invoice_number="INV-₹1")
        self.assertIn("₹", to_json(d))


class TestCsv(unittest.TestCase):
    def rows(self, d):
        text = to_csv([("a.pdf", d)]).decode("utf-8-sig")
        return list(csv.DictReader(io.StringIO(text)))

    def test_one_row_per_line_item_with_header_fields_repeated(self):
        rows = self.rows(validated())
        self.assertEqual(len(rows), 2)
        self.assertEqual(list(rows[0].keys()), CSV_COLUMNS)
        self.assertEqual({r["invoice_number"] for r in rows}, {"INV/2026/001"})
        self.assertEqual([r["line_no"] for r in rows], ["1", "2"])
        self.assertEqual(rows[0]["hsn_code"], "1001")
        self.assertEqual(rows[1]["line_amount"], "150.0")

    def test_invoice_without_line_items_still_exports_one_row(self):
        rows = self.rows(validated(line_items=[]))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["grand_total"], "413.0")

    def test_multiple_invoices_in_one_file(self):
        text = to_csv([("a.pdf", validated()), ("b.pdf", validated(invoice_number="X"))]).decode("utf-8-sig")
        self.assertEqual(len(list(csv.DictReader(io.StringIO(text)))), 4)

    def test_has_bom_for_excel(self):
        self.assertTrue(to_csv([("a", validated())]).startswith(b"\xef\xbb\xbf"))

    def test_formula_injection_is_neutralised(self):
        d = validated()
        d["line_items"][0]["description"] = '=HYPERLINK("http://evil","click")'
        d["seller"]["name"] = "+cmd|' /C calc'!A0"
        rows = self.rows(d)
        self.assertTrue(rows[0]["description"].startswith("'="))
        self.assertTrue(rows[0]["seller_name"].startswith("'+"))

    def test_negative_numbers_are_not_altered(self):
        self.assertEqual(safe_cell(-0.4), -0.4)
        self.assertEqual(safe_cell("-abc"), "'-abc")
        self.assertEqual(safe_cell("normal"), "normal")

    def test_invoice_rows_status_columns(self):
        row = invoice_rows(validated(grand_total=999.0), "f.pdf")[0]
        self.assertEqual(row["arithmetic_checks_failed"], 1)
        self.assertTrue(row["needs_review"])
        self.assertEqual(row["seller_gstin_status"], "valid")


class TestExcel(unittest.TestCase):
    def workbook(self, d):
        return openpyxl.load_workbook(io.BytesIO(to_xlsx([("a.pdf", d)])))

    def test_sheets_and_contents(self):
        wb = self.workbook(validated(grand_total=999.0))
        self.assertEqual(wb.sheetnames, ["Summary", "Line items", "Checks", "GSTIN"])
        self.assertEqual(wb["Summary"]["A2"].value, "a.pdf")
        self.assertEqual(wb["Summary"]["Q2"].value, 999.0)
        self.assertEqual(wb["Summary"]["R2"].value, "Needs review")
        self.assertEqual(wb["Line items"].max_row, 3)
        statuses = {row[2].value for row in wb["Checks"].iter_rows(min_row=2)}
        self.assertIn("fail", statuses)
        self.assertIn("pass", statuses)

    def test_failed_checks_are_highlighted(self):
        ws = self.workbook(validated(grand_total=999.0))["Checks"]
        fills = {row[2].value: row[2].fill.fgColor.rgb for row in ws.iter_rows(min_row=2)}
        self.assertNotEqual(fills["fail"], fills["pass"])

    def test_formula_text_stays_text(self):
        d = validated()
        d["line_items"][0]["description"] = "=1+1"
        cell = self.workbook(d)["Line items"]["C2"]
        self.assertEqual(cell.value, "'=1+1")
        self.assertNotEqual(cell.data_type, "f")


class TestLoggingRedaction(unittest.TestCase):
    def test_keys_are_redacted_from_log_records(self):
        import os
        os.environ["MY_TEST_API_KEY"] = "abcd1234secretvalue"
        try:
            record = logging.LogRecord("x", logging.INFO, "f", 1, "calling with key abcd1234secretvalue and Bearer zzzzzzzzzzzzzzzzzzzz", None, None)
            RedactSecretsFilter().filter(record)
            self.assertNotIn("abcd1234secretvalue", record.msg)
            self.assertNotIn("zzzzzzzzzzzz", record.msg)
            self.assertIn("[REDACTED]", record.msg)
        finally:
            del os.environ["MY_TEST_API_KEY"]


if __name__ == "__main__":
    unittest.main()
