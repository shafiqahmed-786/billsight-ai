"""Arithmetic validation: reconciliation, per-mismatch reporting, missing data, tolerance."""
import copy
import unittest

from tests.helpers import make_gstin, make_invoice
from src.schemas.invoice import Invoice
from src.validation.arithmetic_validator import validate_arithmetic
from src.validation.invoice_validator import validate_invoice


def by_check(results, name):
    return [r for r in results if r.check == name]


def statuses(results, name):
    return [r.status for r in by_check(results, name)]


class TestConsistentInvoices(unittest.TestCase):
    def test_cgst_sgst_invoice_reconciles(self):
        results = validate_arithmetic(make_invoice())
        self.assertFalse([r for r in results if r.status == "fail"], [r.message for r in results if r.status == "fail"])
        self.assertEqual(statuses(results, "grand_total_reconciliation"), ["pass"])
        self.assertEqual(statuses(results, "cgst_equals_sgst"), ["pass"])

    def test_igst_invoice_reconciles(self):
        inv = make_invoice(cgst=None, sgst=None, igst=63.0)
        results = validate_arithmetic(inv, state_codes=("29", "27"))
        self.assertFalse([r for r in results if r.status == "fail"])
        self.assertEqual(statuses(results, "tax_regime"), ["pass"])
        self.assertEqual(statuses(results, "cgst_equals_sgst"), ["skipped"])

    def test_discount_other_charges_and_round_off(self):
        # 350 - 50 discount = 300 taxable; tax 54 (9%+9%); + 20 freight + (-0.40) rounding = 373.60? use exact numbers
        inv = make_invoice(discount=50.0, cgst=27.0, sgst=27.0, total_tax=54.0, other_charges=20.0,
                           round_off=-0.40, grand_total=373.60)
        res = by_check(validate_arithmetic(inv), "grand_total_reconciliation")[0]
        self.assertEqual(res.status, "pass", res.message)
        self.assertAlmostEqual(res.calculated, 373.60)

    def test_cess_is_part_of_total_tax(self):
        inv = make_invoice(cess=10.0, total_tax=73.0, grand_total=423.0)
        results = validate_arithmetic(inv)
        self.assertEqual(statuses(results, "total_tax_vs_components"), ["pass"])
        self.assertEqual(statuses(results, "grand_total_reconciliation"), ["pass"])

    def test_total_tax_not_printed_uses_components(self):
        inv = make_invoice(total_tax=None)
        results = validate_arithmetic(inv)
        self.assertEqual(statuses(results, "total_tax_vs_components"), ["skipped"])
        self.assertEqual(statuses(results, "grand_total_reconciliation"), ["pass"])

    def test_values_are_never_modified(self):
        inv = make_invoice(grand_total=999.0)
        before = copy.deepcopy(inv.to_dict())
        validate_arithmetic(inv)
        self.assertEqual(inv.to_dict(), before)


class TestEveryMismatchIsFlagged(unittest.TestCase):
    def test_wrong_grand_total_reports_reported_calculated_difference(self):
        res = by_check(validate_arithmetic(make_invoice(grand_total=513.0)), "grand_total_reconciliation")[0]
        self.assertEqual(res.status, "fail")
        self.assertEqual((res.reported, res.calculated), (513.0, 413.0))
        self.assertAlmostEqual(res.difference, 100.0)
        self.assertIn("513.00", res.message)
        self.assertIn("413.00", res.message)

    def test_wrong_line_amount_fails_only_that_line(self):
        inv = make_invoice()
        inv.line_items[1].amount = 160.0
        lines = by_check(validate_arithmetic(inv), "line_qty_x_rate")
        self.assertEqual([r.status for r in lines], ["pass", "fail"])
        self.assertEqual(lines[1].line_index, 1)
        self.assertAlmostEqual(lines[1].difference, 10.0)

    def test_three_wrong_lines_give_three_failures(self):
        data = {"line_items": [{"description": f"L{i}", "quantity": 2, "rate": 10.0, "amount": 99.0} for i in range(3)]}
        inv = make_invoice(**data)
        fails = [r for r in validate_arithmetic(inv) if r.check == "line_qty_x_rate" and r.status == "fail"]
        self.assertEqual(len(fails), 3)

    def test_wrong_subtotal(self):
        res = by_check(validate_arithmetic(make_invoice(subtotal=400.0)), "subtotal_vs_lines")[0]
        self.assertEqual((res.status, res.calculated), ("fail", 350.0))

    def test_wrong_total_tax(self):
        res = by_check(validate_arithmetic(make_invoice(total_tax=70.0)), "total_tax_vs_components")[0]
        self.assertEqual((res.status, res.reported, res.calculated), ("fail", 70.0, 63.0))

    def test_cgst_must_equal_sgst(self):
        res = by_check(validate_arithmetic(make_invoice(sgst=40.0, total_tax=71.5)), "cgst_equals_sgst")[0]
        self.assertEqual(res.status, "fail")

    def test_only_one_of_cgst_sgst(self):
        res = by_check(validate_arithmetic(make_invoice(sgst=None, total_tax=31.5)), "cgst_equals_sgst")[0]
        self.assertEqual(res.status, "fail")

    def test_several_independent_errors_are_all_reported(self):
        inv = make_invoice(subtotal=400.0, total_tax=70.0, grand_total=999.0)
        failed = {r.check for r in validate_arithmetic(inv) if r.status == "fail"}
        self.assertEqual(failed, {"subtotal_vs_lines", "total_tax_vs_components", "grand_total_reconciliation"})

    def test_every_failure_becomes_a_warning_in_the_report(self):
        inv = make_invoice(subtotal=400.0, grand_total=999.0)
        validate_invoice(inv, None)
        text = " ".join(inv.validation.warnings)
        self.assertIn("Subtotal = sum of line amounts", text)
        self.assertIn("Grand total reconciles", text)
        self.assertTrue(inv.validation.summary["arithmetic_mismatch_detected"])
        self.assertFalse(inv.validation.is_valid)
        self.assertTrue(inv.validation.needs_review)


class TestTaxRegime(unittest.TestCase):
    def test_igst_and_cgst_together_fail(self):
        res = by_check(validate_arithmetic(make_invoice(igst=10.0)), "tax_regime")[0]
        self.assertEqual(res.status, "fail")

    def test_igst_within_same_state_warns(self):
        inv = make_invoice(cgst=None, sgst=None, igst=63.0)
        res = by_check(validate_arithmetic(inv, state_codes=("29", "29")), "tax_regime")[0]
        self.assertEqual(res.status, "warn")

    def test_cgst_sgst_across_states_warns(self):
        res = by_check(validate_arithmetic(make_invoice(), state_codes=("29", "27")), "tax_regime")[0]
        self.assertEqual(res.status, "warn")

    def test_regime_skipped_without_state_codes(self):
        self.assertEqual(statuses(validate_arithmetic(make_invoice()), "tax_regime"), ["skipped"])


class TestMissingAndIncompleteData(unittest.TestCase):
    def test_missing_grand_total_is_skipped_not_passed(self):
        res = by_check(validate_arithmetic(make_invoice(grand_total=None)), "grand_total_reconciliation")[0]
        self.assertEqual(res.status, "skipped")

    def test_missing_rate_skips_the_line_instead_of_assuming_zero(self):
        inv = make_invoice()
        inv.line_items[0].rate = None
        lines = by_check(validate_arithmetic(inv), "line_qty_x_rate")
        self.assertEqual(lines[0].status, "skipped")
        self.assertIn("rate", lines[0].message)

    def test_missing_line_amount_blocks_subtotal_check(self):
        inv = make_invoice()
        inv.line_items[1].amount = None
        self.assertEqual(statuses(validate_arithmetic(inv), "subtotal_vs_lines"), ["skipped"])

    def test_subtotal_missing_falls_back_to_line_sum_and_says_so(self):
        res = by_check(validate_arithmetic(make_invoice(subtotal=None)), "grand_total_reconciliation")[0]
        self.assertEqual(res.status, "pass")
        self.assertIn("subtotal not printed", res.message)

    def test_no_subtotal_and_no_lines_is_skipped(self):
        res = by_check(validate_arithmetic(make_invoice(subtotal=None, line_items=[])), "grand_total_reconciliation")[0]
        self.assertEqual(res.status, "skipped")

    def test_no_line_items_is_a_failure(self):
        self.assertEqual(statuses(validate_arithmetic(make_invoice(line_items=[])), "line_items_present"), ["fail"])

    def test_missing_tax_lines_with_nonmatching_total_fails_rather_than_hiding(self):
        inv = make_invoice(cgst=None, sgst=None, total_tax=None, grand_total=413.0)
        res = by_check(validate_arithmetic(inv), "grand_total_reconciliation")[0]
        self.assertEqual(res.status, "fail")
        self.assertIn("no tax lines found", res.message)

    def test_incomplete_invoice_is_flagged_for_review(self):
        inv = Invoice()
        validate_invoice(inv, None)
        self.assertTrue(inv.validation.needs_review)
        self.assertFalse(inv.validation.is_valid)
        self.assertTrue(any("Missing required field" in w for w in inv.validation.warnings))


class TestTolerance(unittest.TestCase):
    def test_within_tolerance_passes(self):
        res = by_check(validate_arithmetic(make_invoice(grand_total=413.40), tolerance=0.50), "grand_total_reconciliation")[0]
        self.assertEqual(res.status, "pass")

    def test_outside_tolerance_fails(self):
        res = by_check(validate_arithmetic(make_invoice(grand_total=413.40), tolerance=0.10), "grand_total_reconciliation")[0]
        self.assertEqual(res.status, "fail")


class TestLineTaxRates(unittest.TestCase):
    def rated(self, **kw):
        inv = make_invoice(**kw)
        for item in inv.line_items:
            item.tax_rate = 18.0
        return inv

    def test_matches_rates(self):
        self.assertEqual(statuses(validate_arithmetic(self.rated()), "tax_vs_line_rates"), ["pass"])

    def test_detects_wrong_tax_for_rate(self):
        inv = self.rated(cgst=20.0, sgst=20.0, total_tax=40.0, grand_total=390.0)
        self.assertEqual(statuses(validate_arithmetic(inv), "tax_vs_line_rates"), ["fail"])

    def test_skipped_when_discount_present(self):
        self.assertEqual(statuses(validate_arithmetic(self.rated(discount=10.0)), "tax_vs_line_rates"), ["skipped"])


class TestGroundingAndGstinInReport(unittest.TestCase):
    def test_invalid_gstin_is_reported(self):
        inv = make_invoice()
        inv.seller.gstin = "29AAKCS4821M1ZX"  # wrong checksum
        validate_invoice(inv, None)
        self.assertEqual(inv.validation.summary["gstin_invalid"], 1)
        self.assertFalse(inv.validation.is_valid)

    def test_missing_buyer_gstin_is_not_an_error_for_b2c(self):
        inv = make_invoice()
        inv.buyer.gstin = None
        validate_invoice(inv, None)
        self.assertEqual(inv.validation.summary["gstin_invalid"], 0)
        self.assertIn("B2C", inv.validation.gstin_checks[1]["message"])

    def test_value_not_in_source_text_is_flagged(self):
        inv = make_invoice()
        text = f"Invoice INV/2026/001\nGSTIN {inv.seller.gstin}\nTotal 413.00\nItem A 200.00 Item B 150.00"
        validate_invoice(inv, text)
        warned = [c["label"] for c in inv.validation.grounding_checks if c["status"] == "warn"]
        self.assertIn("Buyer GSTIN found in text", warned)  # buyer GSTIN is not in this text
        self.assertNotIn("Seller GSTIN found in text", warned)

    def test_hallucinated_total_is_flagged(self):
        inv = make_invoice(grand_total=413.0)
        validate_invoice(inv, "Item A 200.00 Item B 150.00 Total 400.00")
        self.assertTrue(any("Grand total" in c["label"] and c["status"] == "warn" for c in inv.validation.grounding_checks))

    def test_confidence_drops_with_failures(self):
        good, bad = make_invoice(), make_invoice(grand_total=999.0)
        validate_invoice(good, None)
        validate_invoice(bad, None)
        self.assertGreater(good.extraction_metadata.confidence, bad.extraction_metadata.confidence)


if __name__ == "__main__":
    unittest.main()
