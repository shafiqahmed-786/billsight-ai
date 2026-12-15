"""End-to-end pipeline and the Flask API (upload -> extract -> validate -> export)."""
import io
import json
import unittest

import openpyxl

from tests.helpers import FakeProvider, SAMPLES, base_invoice_dict, pdf_bytes
from app import create_app
from src.config import Settings
from src.ocr.ocr_engine import ocr_status
from src.pipeline import process_document
from src.utils.errors import CorruptDocumentError, FileValidationError

OCR_OK = ocr_status(Settings())["available"]
SAMPLE = "inv05_classic_digital_wrong_total.pdf"


class TestPipeline(unittest.TestCase):
    def test_digital_pdf_end_to_end(self):
        res = process_document((SAMPLES / SAMPLE).read_bytes(), SAMPLE, Settings(), mode="auto", with_previews=True)
        inv = res.invoice
        meta = inv.extraction_metadata
        self.assertEqual((meta.text_source, meta.ocr_used, meta.method, meta.is_fallback), ("embedded", False, "rules", True))
        self.assertEqual(meta.estimated_cost_usd, 0.0)
        self.assertIn("No external API cost", meta.cost_note)
        self.assertIsNotNone(meta.processing_time_seconds)
        self.assertEqual(len(res.previews), 1)
        self.assertTrue(inv.validation.summary["arithmetic_mismatch_detected"])

    @unittest.skipUnless(OCR_OK, "Tesseract not installed")
    def test_photo_end_to_end_records_ocr_details(self):
        name = "img19_classic_photo_sgst_mismatch.jpeg"
        res = process_document((SAMPLES / name).read_bytes(), name, Settings(), mode="rules", with_previews=False)
        meta = res.invoice.extraction_metadata
        self.assertTrue(meta.ocr_used)
        self.assertGreater(meta.ocr_mean_confidence, 70)
        self.assertTrue(any(n.startswith("OCR preprocessing") for n in meta.notes))
        failed = {c["check"] for c in res.invoice.validation.arithmetic_checks if c["status"] == "fail"}
        self.assertIn("cgst_equals_sgst", failed)  # the deliberate SGST error is caught on a photo

    def test_invalid_inputs_raise_user_facing_errors(self):
        s = Settings()
        with self.assertRaises(FileValidationError):
            process_document(b"", "a.pdf", s)
        with self.assertRaises(FileValidationError):
            process_document(b"hello", "a.txt", s)
        with self.assertRaises(CorruptDocumentError):
            process_document(b"%PDF-1.4 not really", "a.pdf", s)

    def test_nothing_is_written_to_disk(self):
        import os
        import tempfile
        before = set(os.listdir(tempfile.gettempdir()))
        process_document((SAMPLES / SAMPLE).read_bytes(), SAMPLE, Settings(), mode="rules", with_previews=False)
        self.assertEqual(set(os.listdir(tempfile.gettempdir())) - before, set())


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app(Settings(max_file_size_mb=2))
        cls.c = cls.app.test_client()

    def extract_sample(self, name=SAMPLE, mode="rules"):
        r = self.c.post("/api/extract", data={"sample": name, "mode": mode})
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True)[:300])
        return r.get_json()

    def test_health_never_exposes_secrets(self):
        app = create_app(Settings(llm_provider="gemini", llm_model="m", llm_base_url="https://x", llm_api_key="TOP-SECRET-KEY"))
        text = app.test_client().get("/api/health").get_data(as_text=True)
        self.assertNotIn("TOP-SECRET-KEY", text)
        self.assertIn('"llm_configured":true', text.replace(" ", ""))
        body = self.c.get("/api/health").get_json()
        self.assertEqual(body["status"], "ok")
        self.assertFalse(body["engine"]["llm_configured"])

    def test_samples_listing(self):
        samples = self.c.get("/api/samples").get_json()
        kinds = {s["kind"] for s in samples}
        self.assertGreaterEqual(len(samples), 20)
        self.assertEqual(kinds, {"pdf", "image"})
        self.assertGreaterEqual(sum(s["kind"] == "pdf" for s in samples), 10)
        self.assertGreaterEqual(sum(s["kind"] == "image" for s in samples), 10)
        self.assertTrue(all(s["has_ground_truth"] for s in samples))

    def test_index_page_and_static_assets(self):
        page = self.c.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b"BillSight AI", page.data)
        for asset in ("/static/app.js", "/static/app.css"):
            response = self.c.get(asset)
            self.assertEqual(response.status_code, 200)
            response.close()

    def test_security_headers(self):
        h = self.c.get("/").headers
        self.assertEqual(h["X-Content-Type-Options"], "nosniff")
        self.assertIn("script-src 'self'", h["Content-Security-Policy"])
        self.assertNotIn("unsafe-inline", h["Content-Security-Policy"])
        self.assertEqual(self.c.get("/api/health").headers["Cache-Control"], "no-store")

    def test_extract_returns_invoice_document_and_previews(self):
        body = self.extract_sample()
        self.assertEqual(body["document"]["kind"], "pdf")
        self.assertTrue(body["document"]["previews"][0].startswith("data:image/jpeg;base64,"))
        self.assertIn("Sahyadri", self.extract_sample("inv01_classic_digital.pdf")["document"]["text"])
        inv = body["invoice"]
        for key in ("seller", "buyer", "invoice_number", "invoice_date", "line_items", "taxes", "subtotal", "grand_total",
                    "validation", "extraction_metadata"):
            self.assertIn(key, inv)

    def test_upload_via_multipart(self):
        data = (SAMPLES / "inv01_classic_digital.pdf").read_bytes()
        r = self.c.post("/api/extract", data={"file": (io.BytesIO(data), "my invoice.pdf"), "mode": "rules"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["document"]["filename"], "my invoice.pdf")

    def test_editing_triggers_full_revalidation(self):
        body = self.extract_sample()
        inv = body["invoice"]
        self.assertTrue(inv["validation"]["summary"]["arithmetic_mismatch_detected"])
        # a user fixes the wrong total: all checks are recomputed server-side
        truth = json.loads((SAMPLES.parent / "ground_truth" / "inv05_classic_digital_wrong_total.json").read_text())
        inv["grand_total"] = str(truth["grand_total"] - 100)
        r = self.c.post("/api/validate", json={"invoice": inv, "source_text": body["document"]["text"], "edited": True})
        fixed = r.get_json()["invoice"]
        self.assertFalse(fixed["validation"]["summary"]["arithmetic_mismatch_detected"])
        self.assertTrue(fixed["extraction_metadata"]["edited_by_user"])
        # and breaking a value makes the corresponding check fail again: edits cannot bypass validation
        fixed["line_items"][0]["amount"] = "1.00"
        again = self.c.post("/api/validate", json={"invoice": fixed, "source_text": body["document"]["text"]}).get_json()
        self.assertGreater(again["invoice"]["validation"]["summary"]["arithmetic_failed"], 0)

    def test_edited_value_that_is_not_in_the_document_is_flagged(self):
        body = self.extract_sample("inv01_classic_digital.pdf")
        inv = body["invoice"]
        inv["invoice_number"] = "TOTALLY-DIFFERENT-99"
        out = self.c.post("/api/validate", json={"invoice": inv, "source_text": body["document"]["text"]}).get_json()
        labels = [c["label"] for c in out["invoice"]["validation"]["grounding_checks"] if c["status"] == "warn"]
        self.assertIn("Invoice number found in text", labels)

    def test_exports_revalidate_and_match_the_ui_data(self):
        body = self.extract_sample("inv01_classic_digital.pdf")
        payload = {"invoice": body["invoice"], "source_text": body["document"]["text"], "filename": "inv01.pdf"}
        r = self.c.post("/api/export/json", json=payload)
        self.assertEqual(r.status_code, 200)
        self.assertIn("inv01_billsight.json", r.headers["Content-Disposition"])
        exported = json.loads(r.data)
        self.assertEqual(exported["invoice_number"], body["invoice"]["invoice_number"])
        self.assertEqual(exported["line_items"], body["invoice"]["line_items"])
        csv_text = self.c.post("/api/export/csv", json=payload).data.decode("utf-8-sig")
        self.assertEqual(csv_text.count("\n") - 1, len(body["invoice"]["line_items"]))
        wb = openpyxl.load_workbook(io.BytesIO(self.c.post("/api/export/xlsx", json=payload).data))
        self.assertEqual(wb.sheetnames, ["Summary", "Line items", "Checks", "GSTIN"])
        self.assertEqual(self.c.post("/api/export/pdf", json=payload).status_code, 400)

    def test_error_responses_are_json_with_codes(self):
        cases = [
            (dict(data={"file": (io.BytesIO(b"hello"), "x.txt")}), 400, "invalid_file"),
            (dict(data={"file": (io.BytesIO(b"not a pdf"), "x.pdf")}), 400, "invalid_file"),
            (dict(data={"file": (io.BytesIO(b"%PDF-1.4 garbage"), "x.pdf")}), 422, "corrupt_document"),
            (dict(data={}), 400, "invalid_file"),
            (dict(data={"sample": "nope.pdf"}), 400, "invalid_file"),
            (dict(data={"sample": SAMPLE, "mode": "llm"}), 400, "configuration_error"),
            (dict(data={"sample": SAMPLE, "mode": "weird"}), 400, "configuration_error"),
        ]
        for kwargs, status, code in cases:
            with self.subTest(code=code, data=list(kwargs["data"])):
                r = self.c.post("/api/extract", **kwargs)
                self.assertEqual((r.status_code, r.get_json()["error"]["code"]), (status, code))
                self.assertTrue(r.get_json()["error"]["message"])

    def test_oversized_upload_is_rejected(self):
        big = b"%PDF-1.4" + b"0" * (3 * 1024 * 1024)
        r = self.c.post("/api/extract", data={"file": (io.BytesIO(big), "big.pdf")})
        self.assertEqual(r.status_code, 413)
        self.assertEqual(r.get_json()["error"]["code"], "file_too_large")

    def test_path_traversal_is_blocked(self):
        self.assertEqual(self.c.get("/sample-files/..%2Fapp.py").status_code, 404)
        r = self.c.post("/api/extract", data={"sample": "../app.py"})
        self.assertEqual(r.status_code, 400)

    def test_bad_validate_payloads(self):
        for body in (None, {}, {"invoice": "x"}, {"invoice": {"line_items": "x"}}):
            with self.subTest(body=body):
                r = self.c.post("/api/validate", json=body) if body is not None else self.c.post("/api/validate", data="x")
                self.assertEqual(r.status_code, 400)

    def test_llm_path_through_the_api_with_a_mock_provider(self):
        reply = json.dumps(base_invoice_dict())
        app = create_app(Settings(llm_provider="fake", llm_model="m", llm_base_url="http://x", llm_api_key="k"),
                         provider=FakeProvider([reply], 500, 200))
        r = app.test_client().post("/api/extract", data={"sample": SAMPLE, "mode": "llm"})
        meta = r.get_json()["invoice"]["extraction_metadata"]
        self.assertEqual((meta["method"], meta["is_fallback"], meta["input_tokens"], meta["output_tokens"]),
                         ("llm", False, 500, 200))

    def test_unexpected_errors_do_not_leak_details(self):
        app = create_app(Settings())

        @app.get("/boom")
        def boom():
            raise RuntimeError("secret path /home/user/x")

        r = app.test_client().get("/boom")
        self.assertEqual(r.status_code, 500)
        self.assertNotIn("secret path", r.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
