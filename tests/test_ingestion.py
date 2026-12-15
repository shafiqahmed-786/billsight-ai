"""File validation, PDF text/scan detection, image loading, OCR preprocessing and OCR error handling."""
import io
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tests.helpers import SAMPLES, blank_pdf_bytes, pdf_bytes, settings
from src.config import Settings
from src.ingestion.document_reader import read_document
from src.ingestion.file_handler import safe_filename, validate_upload
from src.ingestion.image_processor import load_image
from src.ingestion.layout import Word, build_segments, group_words_into_lines
from src.ingestion.pdf_processor import read_pdf
from src.ocr.ocr_engine import ocr_status
from src.ocr.preprocessing import _deskew, _despeckle, preprocess_for_ocr
from src.utils.errors import CorruptDocumentError, FileValidationError, OCRUnavailableError

OCR_OK = ocr_status(Settings())["available"]


def png_bytes(size=(600, 800), color=(255, 255, 255), fmt="PNG", mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, fmt)
    return buf.getvalue()


class TestFileValidation(unittest.TestCase):
    def setUp(self):
        self.s = Settings(max_file_size_mb=1)

    def test_accepts_supported_types(self):
        self.assertEqual(validate_upload("a.pdf", b"%PDF-1.4 x", self.s).kind, "pdf")
        self.assertEqual(validate_upload("a.PNG", png_bytes(), self.s).kind, "image")
        self.assertEqual(validate_upload("a.jpeg", png_bytes(fmt="JPEG"), self.s).mime_type, "image/jpeg")

    def test_rejects_unsupported_extension(self):
        for name in ("a.txt", "a.exe", "a", "a.pdf.exe", "a.gif"):
            with self.subTest(name=name), self.assertRaises(FileValidationError):
                validate_upload(name, b"%PDF-1.4", self.s)

    def test_rejects_empty_and_oversized(self):
        with self.assertRaises(FileValidationError):
            validate_upload("a.pdf", b"", self.s)
        with self.assertRaisesRegex(FileValidationError, "limit"):
            validate_upload("a.pdf", b"%PDF-" + b"0" * 1_100_000, self.s)

    def test_rejects_content_that_does_not_match_extension(self):
        with self.assertRaisesRegex(FileValidationError, "signature"):
            validate_upload("a.pdf", png_bytes(), self.s)
        with self.assertRaisesRegex(FileValidationError, "signature"):
            validate_upload("a.png", b"%PDF-1.4", self.s)
        with self.assertRaises(FileValidationError):
            validate_upload("a.jpg", b"<html>not an image</html>", self.s)

    def test_filename_is_stripped_of_directories(self):
        self.assertEqual(safe_filename("../../etc/passwd.pdf"), "passwd.pdf")
        self.assertEqual(safe_filename("C:\\temp\\inv.pdf"), "inv.pdf")
        self.assertEqual(safe_filename(None), "upload")


class TestLayout(unittest.TestCase):
    def words(self):
        return [Word("Invoice", 10, 10, 60, 20), Word("No:", 64, 10, 80, 20), Word("A/1", 300, 11, 330, 21),
                Word("Date", 10, 40, 40, 50)]

    def test_lines_and_column_segments(self):
        lines = group_words_into_lines(self.words(), 1)
        self.assertEqual(len(lines), 2)
        self.assertEqual([s.text for s in lines[0].segments], ["Invoice No:", "A/1"])  # wide gap splits columns
        self.assertEqual(lines[0].text, "Invoice No:   A/1")

    def test_slightly_misaligned_words_stay_on_one_row(self):
        words = [Word("Label", 10, 100, 60, 112), Word("Value", 400, 106, 450, 118)]
        self.assertEqual(len(group_words_into_lines(words, 1)), 1)

    def test_empty(self):
        self.assertEqual(group_words_into_lines([], 1), [])
        self.assertEqual(build_segments([]), [])


class TestPdfReading(unittest.TestCase):
    def test_digital_pdf_text_is_extracted_with_positions(self):
        pdf = pdf_bytes([["TAX INVOICE", "Invoice No: ABC/123", "Grand Total 1,234.00"]])
        pages = read_pdf(pdf, Settings())
        self.assertFalse(pages[0].needs_ocr)
        self.assertIn("ABC/123", " ".join(w.text for w in pages[0].words))

    def test_blank_page_is_flagged_for_ocr(self):
        self.assertTrue(read_pdf(blank_pdf_bytes(), Settings())[0].needs_ocr)

    def test_multi_page_text_keeps_page_context(self):
        pdf = pdf_bytes([["Page one text here for the invoice header"], ["Page two continues the line items"]])
        read = read_document(pdf, "m.pdf", Settings(), with_previews=True)
        text = read.text.full_text
        self.assertEqual(len(read.text.pages), 2)
        self.assertIn("--- Page 1 ---", text)
        self.assertIn("--- Page 2 ---", text)
        self.assertLess(text.index("Page one"), text.index("Page two"))
        self.assertEqual(len(read.previews), 2)
        self.assertEqual(read.text.text_source, "embedded")

    def test_page_limit(self):
        pdf = pdf_bytes([["page text number one"], ["page text number two"], ["page text number three"]])
        with self.assertRaisesRegex(FileValidationError, "limit"):
            read_pdf(pdf, Settings(max_pdf_pages=2))

    def test_corrupt_pdfs(self):
        for data in (b"%PDF-1.4 garbage garbage", b"%PDF-1.7\n%%EOF", b"%PDF-" + b"\x00" * 200):
            with self.subTest(data=data[:12]), self.assertRaises(CorruptDocumentError):
                read_pdf(data, Settings())

    def test_password_protected_pdf_gives_a_clear_message(self):
        with self.assertRaisesRegex(CorruptDocumentError, "password"):
            read_pdf(pdf_bytes([["secret invoice text goes here"]], password="pw"), Settings())

    def test_real_sample_text_layer(self):
        read = read_document((SAMPLES / "inv01_classic_digital.pdf").read_bytes(), "x.pdf", Settings(), with_previews=False)
        self.assertEqual(read.text.text_source, "embedded")
        self.assertIn("Sahyadri Electricals", read.text.full_text)


class TestImageLoading(unittest.TestCase):
    def test_loads_png_and_jpeg(self):
        for fmt in ("PNG", "JPEG"):
            img = load_image(png_bytes(fmt=fmt), Settings())
            self.assertEqual(img.mode, "RGB")

    def test_rgba_is_flattened_onto_white(self):
        img = load_image(png_bytes(color=(0, 0, 0, 0), mode="RGBA"), Settings())
        self.assertEqual(img.getpixel((5, 5)), (255, 255, 255))

    def test_exif_orientation_is_applied(self):
        im = Image.new("RGB", (600, 400), "white")
        exif = Image.Exif()
        exif[274] = 6  # rotate 90 deg clockwise when displayed
        buf = io.BytesIO()
        im.save(buf, "JPEG", exif=exif)
        self.assertEqual(load_image(buf.getvalue(), Settings()).size, (400, 600))

    def test_corrupt_and_truncated_images(self):
        good = png_bytes()
        for data in (good[:60], b"\x89PNG\r\n\x1a\n" + b"junk" * 20, b"\xff\xd8\xff" + b"junk" * 20):
            with self.subTest(data=data[:8]), self.assertRaises(CorruptDocumentError):
                load_image(data, Settings())

    def test_tiny_image_is_rejected_with_advice(self):
        with self.assertRaisesRegex(FileValidationError, "too small"):
            load_image(png_bytes(size=(100, 100)), Settings())

    def test_pixel_bomb_guard(self):
        with self.assertRaises(FileValidationError):
            load_image(png_bytes(size=(2000, 2000)), Settings(max_image_pixels=1_000_000))


def text_image(angle=0.0):
    img = Image.new("L", (1200, 1600), 255)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
    for i in range(24):
        draw.text((80, 80 + i * 60), f"Row {i} Item description 1,234.00 and more text here", fill=0, font=font)
    return img.rotate(angle, expand=False, fillcolor=255) if angle else img


class TestPreprocessing(unittest.TestCase):
    def test_deskew_recovers_small_rotation(self):
        skewed = np.array(text_image(angle=2.5))
        fixed, angle = _deskew(skewed)
        self.assertAlmostEqual(abs(angle), 2.5, delta=0.5)

    def test_straight_page_is_not_rotated(self):
        _, angle = _deskew(np.array(text_image()))
        self.assertEqual(angle, 0.0)

    def test_despeckle_removes_isolated_dust_but_keeps_decimal_points(self):
        img = np.full((300, 300), 255, np.uint8)
        cv2.rectangle(img, (50, 100), (70, 160), 0, -1)       # a glyph-sized blob
        cv2.circle(img, (75, 155), 1, 0, -1)                   # a decimal point right next to it
        cv2.circle(img, (250, 40), 1, 0, -1)                   # isolated dust
        cleaned, removed = _despeckle(img)
        self.assertEqual(removed, 1)
        self.assertLess(cleaned[155, 75], 128)                 # decimal point kept
        self.assertEqual(cleaned[40, 250], 255)                # dust removed

    def test_pipeline_reports_its_steps(self):
        gray, steps = preprocess_for_ocr(Image.fromarray(np.array(text_image(1.5))).convert("RGB"), use_osd=False)
        self.assertEqual(gray.ndim, 2)
        self.assertTrue(any("shadow" in s for s in steps))
        self.assertTrue(any("deskew" in s for s in steps))


class TestOCR(unittest.TestCase):
    def test_missing_tesseract_gives_actionable_error(self):
        s = Settings(tesseract_cmd="/definitely/not/tesseract")
        self.assertFalse(ocr_status(s)["available"])
        with self.assertRaises(OCRUnavailableError) as ctx:
            read_document(png_bytes(size=(800, 1000)), "p.png", s)
        self.assertIn("Tesseract", ctx.exception.message)
        self.assertIn("apt install", ctx.exception.message)

    def test_digital_pdf_does_not_need_ocr_even_if_tesseract_is_missing(self):
        s = Settings(tesseract_cmd="/definitely/not/tesseract")
        read = read_document((SAMPLES / "inv01_classic_digital.pdf").read_bytes(), "x.pdf", s, with_previews=False)
        self.assertEqual(read.text.text_source, "embedded")

    def test_scanned_pdf_without_tesseract_fails_clearly_instead_of_returning_empty(self):
        s = Settings(tesseract_cmd="/definitely/not/tesseract")
        with self.assertRaises(OCRUnavailableError):
            read_document(blank_pdf_bytes(), "scan.pdf", s)

    def test_windows_tesseract_cmd_is_ignored_on_posix_and_falls_back(self):
        from unittest import mock
        from src.ocr import ocr_engine

        s = Settings(tesseract_cmd=r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        with mock.patch.object(ocr_engine.os, "name", "posix"), \
             mock.patch.object(ocr_engine.shutil, "which", return_value="/usr/bin/tesseract"):
            self.assertEqual(ocr_engine._resolve_tesseract_cmd(s), "/usr/bin/tesseract")

    @unittest.skipUnless(OCR_OK, "Tesseract not installed")
    def test_photo_is_read_by_ocr(self):
        read = read_document((SAMPLES / "img11_classic_photo.jpg").read_bytes(), "p.jpg", Settings(), with_previews=False)
        self.assertEqual(read.text.text_source, "ocr")
        self.assertGreater(read.text.ocr_confidence, 70)
        text = read.text.full_text
        self.assertIn("Sahyadri", text)
        self.assertIn("SE/2026-27/0310", text)
        self.assertTrue(any("perspective" in step for step in read.text.pages[0].preprocessing))

    @unittest.skipUnless(OCR_OK, "Tesseract not installed")
    def test_scanned_pdf_is_read_by_ocr_per_page(self):
        read = read_document((SAMPLES / "inv10_modern_scanned_missing_hsn.pdf").read_bytes(), "s.pdf", Settings(),
                             with_previews=False)
        self.assertEqual(read.text.text_source, "ocr")
        self.assertTrue(any("no text layer" in n for n in read.notes))
        self.assertIn("Marudhar", read.text.full_text)


if __name__ == "__main__":
    unittest.main()
