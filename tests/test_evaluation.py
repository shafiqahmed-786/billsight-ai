"""Evaluation metrics, aggregation, ground-truth sanity, cost estimation and the report."""
import json
import unittest
from pathlib import Path

from tests.helpers import SAMPLES, TRUTH, base_invoice_dict
from src.config import Settings
from src.cost import estimate_cost, estimate_tokens, get_price
from src.evaluation.evaluator import DocResult, aggregate, cost_summary, load_ground_truth, oracle_validation
from src.evaluation.metrics import (compare_document, compare_line_items, match_line_items, norm_code, norm_name,
                                    numbers_equal, prf, rate, similarity)
from src.evaluation.report import build_report, failures_csv, per_document_csv
from src.schemas.invoice import Invoice


def invoice_dict(**kw) -> dict:
    inv, _ = Invoice.from_dict({**base_invoice_dict(), **kw})
    return inv.to_dict()


class TestNormalisation(unittest.TestCase):
    def test_names(self):
        self.assertEqual(norm_name("  Sahyadri  Electricals, Pvt. Ltd. "), "sahyadri electricals pvt ltd")
        self.assertIsNone(norm_name(None))
        self.assertIsNone(norm_name("  "))

    def test_codes_keep_punctuation_but_ignore_case_and_space(self):
        self.assertEqual(norm_code("se/2026-27/0142"), norm_code(" SE/2026-27/0142 "))
        self.assertNotEqual(norm_code("SE/2026-27/0142"), norm_code("SE202627 0142"))

    def test_numbers(self):
        self.assertTrue(numbers_equal(10.0, 10.004))
        self.assertFalse(numbers_equal(10.0, 10.02))
        self.assertTrue(numbers_equal(None, 0, none_is_zero=True))
        self.assertFalse(numbers_equal(None, 0))
        self.assertTrue(numbers_equal(None, None))

    def test_similarity(self):
        self.assertEqual(similarity("A4 Paper", "a4 paper"), 1.0)
        self.assertLess(similarity("Cable", "Chair"), 0.8)

    def test_prf_and_rate(self):
        r = prf(8, 2, 2)
        self.assertAlmostEqual(r["precision"], 0.8)
        self.assertAlmostEqual(r["f1"], 0.8)
        self.assertIsNone(prf(0, 0, 0)["precision"])
        self.assertIsNone(rate(0, 0))


class TestLineMatching(unittest.TestCase):
    GT = [{"description": d, "hsn_code": "1", "quantity": 1, "rate": 1.0, "amount": 1.0}
          for d in ("Black Pepper", "Turmeric Powder", "Green Cardamom")]

    def test_one_missed_row_does_not_shift_the_rest(self):
        pred = [self.GT[0], self.GT[2]]
        self.assertEqual(dict(match_line_items(pred, self.GT)), {0: 0, 2: 1})
        result = compare_line_items(pred, self.GT)
        self.assertEqual((result["matched"], result["field_correct"]["full"]), (2, 2))
        self.assertFalse(result["count_match"])

    def test_extra_spurious_row_is_not_matched(self):
        pred = [self.GT[0], {"description": "TOTAL", "amount": 5}, self.GT[1], self.GT[2]]
        self.assertEqual(len(match_line_items(pred, self.GT)), 3)

    def test_field_level_errors_are_counted(self):
        pred = [dict(self.GT[0], quantity=2), self.GT[1], self.GT[2]]
        r = compare_line_items(pred, self.GT)
        self.assertEqual((r["field_correct"]["quantity"], r["field_correct"]["full"]), (2, 2))
        self.assertEqual(r["mismatches"][0]["field"], "line_1.quantity")


class TestCompareDocument(unittest.TestCase):
    def test_identical_is_exact(self):
        d = invoice_dict()
        self.assertTrue(compare_document(d, json.loads(json.dumps(d)))["exact_match"])

    def test_each_error_is_reported_and_breaks_exactness(self):
        gt = invoice_dict()
        for mutate, field in [(lambda d: d.update(grand_total=1.0), "grand_total"),
                              (lambda d: d["seller"].update(name="Other"), "seller_name"),
                              (lambda d: d["buyer"].update(gstin=None), "buyer_gstin"),
                              (lambda d: d.update(invoice_date="2026-01-01"), "invoice_date"),
                              (lambda d: d["taxes"].update(cgst=1.0), "cgst"),
                              (lambda d: d.update(invoice_number="X"), "invoice_number")]:
            with self.subTest(field=field):
                pred = json.loads(json.dumps(gt))
                mutate(pred)
                r = compare_document(pred, gt)
                self.assertFalse(r["exact_match"])
                self.assertFalse(r["fields"][field])

    def test_gstin_comparison_ignores_case_and_spaces(self):
        gt = invoice_dict()
        pred = json.loads(json.dumps(gt))
        pred["seller"]["gstin"] = " " + gt["seller"]["gstin"].lower() + " "
        self.assertTrue(compare_document(pred, gt)["fields"]["seller_gstin"])

    def test_optional_amounts_treat_none_and_zero_alike_but_total_tax_does_not(self):
        gt = invoice_dict()
        gt["discount"] = 0.0
        pred = json.loads(json.dumps(gt))
        pred["discount"] = None
        self.assertTrue(compare_document(pred, gt)["fields"]["discount"])
        gt["taxes"]["total_tax"] = None
        pred["taxes"]["total_tax"] = 0.0
        self.assertFalse(compare_document(pred, gt)["fields"]["total_tax"])

    def test_missing_line_item_count_is_reported(self):
        gt = invoice_dict()
        pred = json.loads(json.dumps(gt))
        pred["line_items"].pop()
        r = compare_document(pred, gt)
        self.assertFalse(r["exact_match"])
        self.assertIn("line_item_count", [m["field"] for m in r["mismatches"]])


def doc_result(name, ok=True, mismatch_expected=False, detected=False, kind="photo", expected_checks=(), failed=()):
    gt = invoice_dict()
    pred = json.loads(json.dumps(gt))
    if not ok:
        pred["grand_total"] = 1.0
    cmp = compare_document(pred, gt)
    return DocResult(name=name, source_kind=kind, template="classic", split="development", processed=True,
                     seconds=1.0, comparison=cmp, predicted=pred, gstin_expected={"seller": "valid", "buyer": "valid"},
                     gstin_predicted={"seller": "valid", "buyer": "valid"}, mismatch_expected=mismatch_expected,
                     mismatch_detected=detected, expected_checks=list(expected_checks), failed_checks=list(failed),
                     gt_items=len(gt["line_items"]))


class TestAggregation(unittest.TestCase):
    def test_counts_and_confusion_matrix(self):
        results = [doc_result("a"), doc_result("b", ok=False),
                   doc_result("c", mismatch_expected=True, detected=True, expected_checks=["x"], failed=["x"]),
                   doc_result("d", mismatch_expected=True, detected=False, expected_checks=["y"]),
                   doc_result("e", detected=True)]
        agg = aggregate(results)
        self.assertEqual(agg["documents"], 5)
        self.assertEqual(agg["document_exact_match"]["correct"], 4)
        self.assertEqual(agg["fields"]["grand_total"]["correct"], 4)
        a = agg["arithmetic_detection"]
        self.assertEqual((a["tp"], a["fp"], a["fn"], a["tn"]), (1, 1, 1, 2))
        self.assertAlmostEqual(a["precision"], 0.5)
        self.assertAlmostEqual(a["recall"], 0.5)
        self.assertEqual(a["expected_check_recall"]["correct"], 1)
        self.assertEqual(a["false_negative_documents"], ["d"])

    def test_failed_documents_stay_in_denominators(self):
        broken = DocResult(name="x", source_kind="photo", template="classic", split="development", processed=False,
                           error="boom", seconds=0.5, gstin_expected={"seller": "valid", "buyer": "valid"}, gt_items=2)
        agg = aggregate([doc_result("a"), broken])
        self.assertEqual(agg["processing_success_rate"], 0.5)
        self.assertEqual(agg["fields"]["seller_name"]["total"], 2)
        self.assertEqual(agg["fields"]["seller_name"]["correct"], 1)
        self.assertEqual(agg["line_items"]["items_in_ground_truth"], 4)  # the broken document's rows count as missed
        self.assertAlmostEqual(agg["line_items"]["recall"], 0.5)

    def test_invalid_gstin_detection_metrics(self):
        r = doc_result("a")
        r.gstin_expected["seller"] = "invalid"
        r.gstin_predicted["seller"] = "valid"
        inv = aggregate([r])["gstin"]["invalid_detection"]
        self.assertEqual((inv["tp"], inv["fn"]), (0, 1))


class TestGroundTruthDataset(unittest.TestCase):
    def test_dataset_meets_the_brief(self):
        truths = load_ground_truth(TRUTH)
        files = sorted(p for p in SAMPLES.iterdir() if p.suffix)
        self.assertGreaterEqual(len(truths), 20)
        self.assertEqual(len(files), len(truths))
        kinds = [t["_meta"]["source_kind"] for t in truths.values()]
        self.assertGreaterEqual(kinds.count("digital_pdf") + kinds.count("scanned_pdf"), 10)
        self.assertGreaterEqual(kinds.count("photo"), 10)
        self.assertTrue(all(t["_meta"]["synthetic"] for t in truths.values()))
        self.assertGreaterEqual(sum(not t["expected_validation"]["arithmetic_consistent"] for t in truths.values()), 5)
        self.assertGreaterEqual(sum("invalid" in (t["expected_validation"]["seller_gstin_status"], t["expected_validation"]["buyer_gstin_status"])
                                    for t in truths.values()), 3)

    def test_every_truth_has_a_document_and_unique_invoice_number(self):
        truths = load_ground_truth(TRUTH)
        names = {p.stem for p in SAMPLES.iterdir()}
        self.assertEqual(names, set(truths))
        numbers = [t["invoice_number"] for t in truths.values()]
        self.assertEqual(len(numbers), len(set(numbers)))

    def test_validators_agree_with_the_independently_built_ground_truth(self):
        result = oracle_validation(TRUTH, 0.50)
        self.assertEqual(result["failures"], [], result["failures"])
        self.assertEqual(result["mismatch_detection"]["accuracy"], 1.0)


class TestCost(unittest.TestCase):
    def test_cost_from_usage_and_configured_price(self):
        s = Settings(price_input_per_mtok_override=0.10, price_output_per_mtok_override=0.40, usd_to_inr=100)
        c = estimate_cost(s, "any", "model", 1_000_000, 500_000)
        self.assertAlmostEqual(c.usd, 0.30)
        self.assertAlmostEqual(c.inr, 30.0)

    def test_pricing_from_file(self):
        price = get_price(Settings(), "gemini", "gemini-2.5-flash-lite")
        self.assertEqual((price.input_per_mtok, price.output_per_mtok), (0.10, 0.40))
        self.assertIn("ai.google.dev", price.source_url)

    def test_unknown_model_says_pricing_not_configured_instead_of_inventing(self):
        c = estimate_cost(Settings(), "gemini", "made-up-model", 1000, 100)
        self.assertIsNone(c.usd)
        self.assertIn("pricing not configured", c.note)

    def test_missing_usage_is_not_guessed(self):
        c = estimate_cost(Settings(), "gemini", "gemini-2.5-flash-lite", None, None)
        self.assertIsNone(c.usd)
        self.assertIn("did not report", c.note)

    def test_local_ollama_is_free(self):
        self.assertEqual(estimate_cost(Settings(), "ollama", "llama3", 1000, 1000).usd, 0.0)

    def test_token_estimate_is_conservative(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("a" * 300), 100)

    def test_projection_uses_per_100_requests(self):
        r = doc_result("a")
        r.prompt_tokens_est, r.output_tokens_est = 1_000_000, 1_000_000
        out = cost_summary([r], Settings(), 100.0)
        first = out["projections"][0]
        self.assertAlmostEqual(first["usd_per_100"], 100 * (first["input_usd_per_mtok"] + first["output_usd_per_mtok"]))
        self.assertIsNone(out["measured_llm"])


class TestReport(unittest.TestCase):
    def build(self, llm=False):
        results = [doc_result("a"), doc_result("b", ok=False)]
        agg = aggregate(results)
        config = {"label": "Rules-based fallback", "llm_evaluated": llm, "tolerance": 0.5}
        return build_report(results=results, agg=agg, oracle=oracle_validation(TRUTH, 0.5),
                            cost=cost_summary(results, Settings(), 95.0), config=config), results

    def test_report_states_what_was_and_was_not_evaluated(self):
        text, _ = self.build()
        self.assertIn("LLM extraction path evaluated?", text)
        self.assertIn("**No.**", text)
        self.assertIn("No LLM calls were made in this run", text)
        self.assertIn("Projected LLM cost (NOT measured)", text)
        self.assertIn("50.0% (1/2)", text)  # computed document-level exact match

    def test_csv_outputs(self):
        _, results = self.build()
        self.assertEqual(per_document_csv(results).count("\n"), 3)
        self.assertIn("grand_total", failures_csv(results))

    def test_undefined_precision_recall_report_does_not_crash(self):
        results = [doc_result("a")]
        agg = aggregate(results)
        self.assertIsNone(agg["arithmetic_detection"]["precision"])
        self.assertIsNone(agg["arithmetic_detection"]["recall"])
        text = build_report(results=results, agg=agg, oracle=oracle_validation(TRUTH, 0.5),
                            cost=cost_summary(results, Settings(), 95.0),
                            config={"label": "Rules", "llm_evaluated": False, "tolerance": 0.5})
        self.assertIn("Precision **n/a**, recall **n/a**", text)


class TestCompareEngines(unittest.TestCase):
    def test_compare_engines_rules_vs_mock_llm_and_unconfigured(self):
        from evaluation.compare_engines import compare_invoice_engines
        from tests.helpers import FakeProvider

        doc = SAMPLES / "inv01_classic_digital.pdf"
        gt = TRUTH / "inv01_classic_digital.json"
        unconfigured = compare_invoice_engines(doc, Settings(), gt)
        self.assertFalse(unconfigured["llm"]["configured"])
        self.assertTrue(unconfigured["rules"]["ground_truth_comparison"]["exact_match"])

        gt_text = gt.read_text(encoding="utf-8")
        compared = compare_invoice_engines(doc, Settings(), gt, provider=FakeProvider([gt_text], 500, 200))
        self.assertTrue(compared["llm"]["configured"])
        self.assertTrue(compared["llm"]["ground_truth_comparison"]["exact_match"])
        self.assertEqual((compared["llm"]["input_tokens"], compared["llm"]["output_tokens"]), (500, 200))


if __name__ == "__main__":
    unittest.main()
