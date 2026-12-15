"""GSTIN validation: valid, invalid, missing, malformed, normalisation, OCR repair."""
import random
import unittest

from tests.helpers import make_gstin
from src.validation.gstin_validator import (STATE_CODES, gstin_checksum, normalize_gstin, repair_ocr_gstin,
                                            validate_gstin)

# Widely published example GSTINs (format-valid, used in GST documentation/tutorials).
KNOWN_VALID = ["27AAPFU0939F1ZV", "29AAGCB7383J1Z4"]


class TestGstinValid(unittest.TestCase):
    def test_known_valid_examples(self):
        for g in KNOWN_VALID:
            with self.subTest(g=g):
                r = validate_gstin(g)
                self.assertEqual(r.status, "valid", r.message)
                self.assertEqual(r.pan, g[2:12])

    def test_state_name_reported(self):
        r = validate_gstin("27AAPFU0939F1ZV")
        self.assertEqual((r.state_code, r.state_name), ("27", "Maharashtra"))

    def test_normalises_case_whitespace_and_hyphens(self):
        for raw in (" 27aapfu0939f1zv ", "27 AAPFU 0939 F1ZV", "27-AAPFU-0939-F1ZV"):
            with self.subTest(raw=raw):
                r = validate_gstin(raw)
                self.assertEqual(r.status, "valid")
                self.assertEqual(r.normalized, "27AAPFU0939F1ZV")

    def test_generated_gstins_round_trip(self):
        rng = random.Random(7)
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        for _ in range(200):
            pan = "".join(rng.choice(letters) for _ in range(3)) + rng.choice("PCHFATBLJG") + rng.choice(letters) \
                  + f"{rng.randint(0, 9999):04d}" + rng.choice(letters)
            g = make_gstin(rng.choice(sorted(STATE_CODES)), pan, rng.choice("123456789ABC"))
            self.assertEqual(validate_gstin(g).status, "valid", g)

    def test_message_does_not_claim_registration(self):
        self.assertIn("not proof of registration", validate_gstin(KNOWN_VALID[0]).message)


class TestGstinMissing(unittest.TestCase):
    def test_missing_is_not_invalid(self):
        for raw in (None, "", "   ", "-"):  # a lone '-' is a "not applicable" placeholder
            with self.subTest(raw=raw):
                self.assertEqual(validate_gstin(raw, "buyer").status, "missing")
        self.assertIn("buyer", validate_gstin(None, "buyer").message)


class TestGstinInvalid(unittest.TestCase):
    def rules(self, raw):
        r = validate_gstin(raw)
        return r.status, {x["rule"] for x in r.rule_results if not x["passed"]}

    def test_wrong_length(self):
        status, failed = self.rules("27AAPFU0939F1Z")
        self.assertEqual(status, "invalid")
        self.assertIn("length", failed)
        self.assertIn("length", self.rules("27AAPFU0939F1ZVV")[1])

    def test_bad_state_code(self):
        for code in ("00", "39", "40", "98"):
            with self.subTest(code=code):
                self.assertIn("state_code", self.rules(code + "AAPFU0939F1ZV")[1])

    def test_pan_pattern(self):
        self.assertIn("pan_pattern", self.rules("2711PFU0939F1ZV")[1])   # digits where letters belong
        self.assertIn("pan_pattern", self.rules("27AAPFUA939F1ZV")[1])   # letter where a digit belongs

    def test_unknown_pan_holder_type(self):
        self.assertIn("pan_holder_type", self.rules("27AAPXU0939F1ZV")[1])

    def test_entity_code_cannot_be_zero(self):
        self.assertIn("entity_code", self.rules("27AAPFU0939F0ZV")[1])

    def test_fourteenth_char_must_be_z(self):
        self.assertIn("default_z", self.rules("27AAPFU0939F1XV")[1])

    def test_checksum_mismatch(self):
        status, failed = self.rules("27AAPFU0939F1ZX")
        self.assertEqual(status, "invalid")
        self.assertEqual(failed, {"checksum"})
        self.assertIn("computed 'V'", validate_gstin("27AAPFU0939F1ZX").message)

    def test_illegal_characters(self):
        self.assertIn("characters", self.rules("27AAPFU0939F1Z*")[1])


class TestChecksumAndRepair(unittest.TestCase):
    def test_checksum_function(self):
        self.assertEqual(gstin_checksum("27AAPFU0939F1Z"), "V")

    def test_normalize(self):
        self.assertIsNone(normalize_gstin(None))
        self.assertIsNone(normalize_gstin("  "))

    def test_repairs_o_for_zero_and_reports_change(self):
        fixed, changed = repair_ocr_gstin("27AAPFUO939F1ZV")  # digit position 8 read as the letter O
        self.assertTrue(changed)
        self.assertEqual(fixed, "27AAPFU0939F1ZV")

    def test_repairs_stray_extra_character(self):
        fixed, changed = repair_ocr_gstin("27AAPFU0939F1ZVV")  # 16 characters
        self.assertEqual((fixed, changed), ("27AAPFU0939F1ZV", True))

    def test_does_not_repair_a_genuinely_wrong_checksum(self):
        value = "27AAPFU0939F1ZX"
        self.assertEqual(repair_ocr_gstin(value), (value, False))

    def test_valid_value_is_left_alone(self):
        self.assertEqual(repair_ocr_gstin("27AAPFU0939F1ZV"), ("27AAPFU0939F1ZV", False))

    def test_unfixable_value_is_returned_unchanged(self):
        self.assertEqual(repair_ocr_gstin("40AAPFU0939F1ZV"), ("40AAPFU0939F1ZV", False))


if __name__ == "__main__":
    unittest.main()
