"""Runs the *actual* pipeline over every sample document and scores it against ground truth.

Nothing is hard-coded: every number in the evaluation report is computed here from real pipeline
output. Documents that crash the pipeline are kept in the denominators (counted as wrong).
"""
from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from src.config import Settings
from src.cost import estimate_tokens, get_price
from src.evaluation.metrics import compare_document, prf, rate
from src.extraction.llm_client import ChatProvider
from src.extraction.prompts import SYSTEM_PROMPT, build_user_prompt
from src.pipeline import process_document
from src.schemas.invoice import Invoice
from src.utils.errors import BillSightError
from src.validation.invoice_validator import validate_invoice

HEADER_FIELDS = ["seller_name", "buyer_name", "seller_gstin", "buyer_gstin", "invoice_number", "invoice_date"]
TAX_FIELDS = ["cgst", "sgst", "igst", "cess", "total_tax"]
AMOUNT_FIELDS = ["subtotal", "discount", "other_charges", "round_off", "grand_total"]


@dataclass
class DocResult:
    name: str
    source_kind: str
    template: str
    split: str
    processed: bool
    error: str | None = None
    seconds: float | None = None
    comparison: dict | None = None
    predicted: dict | None = None
    gstin_expected: dict = field(default_factory=dict)
    gstin_predicted: dict = field(default_factory=dict)
    mismatch_expected: bool = False
    mismatch_detected: bool = False
    expected_checks: list[str] = field(default_factory=list)
    failed_checks: list[str] = field(default_factory=list)
    needs_review: bool | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_inr: float | None = None
    prompt_tokens_est: int | None = None
    output_tokens_est: int | None = None
    ocr_confidence: float | None = None
    gt_items: int = 0


def load_ground_truth(gt_dir: Path) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(gt_dir.glob("*.json"))}


def run_evaluation(settings: Settings, mode: str, doc_dir: Path, gt_dir: Path, provider: ChatProvider | None = None,
                   progress: Callable[[str], None] = print, limit: int | None = None) -> list[DocResult]:
    truths = load_ground_truth(gt_dir)
    files = {p.stem: p for p in sorted(doc_dir.iterdir()) if p.suffix.lower() in (".pdf", ".png", ".jpg", ".jpeg")}
    missing = sorted(set(truths) - set(files))
    if missing:
        raise FileNotFoundError(f"Ground truth without a document: {missing}")
    results: list[DocResult] = []
    items = [(stem, truths[stem], files[stem]) for stem in truths]
    if limit:
        items = items[:limit]
    for index, (stem, gt, path) in enumerate(items, start=1):
        meta = gt["_meta"]
        expected = gt["expected_validation"]
        result = DocResult(
            name=path.name, source_kind=meta["source_kind"], template=meta["template"],
            split=meta.get("split", "development"), processed=False,
            gstin_expected={"seller": expected["seller_gstin_status"], "buyer": expected["buyer_gstin_status"]},
            mismatch_expected=not expected["arithmetic_consistent"], expected_checks=expected["expected_failed_checks"],
            gt_items=len(gt["line_items"]))
        started = time.perf_counter()
        try:
            processed = process_document(path.read_bytes(), path.name, settings, mode=mode, provider=provider,
                                         with_previews=False)
            invoice = processed.invoice.to_dict()
            result.processed = True
            result.predicted = invoice
            result.comparison = compare_document(invoice, gt)
            result.gstin_predicted = {c["role"]: c["status"] for c in invoice["validation"]["gstin_checks"]}
            summary = invoice["validation"]["summary"]
            result.mismatch_detected = bool(summary["arithmetic_mismatch_detected"])
            result.failed_checks = sorted({c["check"] for c in invoice["validation"]["arithmetic_checks"]
                                           if c["status"] == "fail"})
            result.needs_review = invoice["validation"]["needs_review"]
            meta_out = invoice["extraction_metadata"]
            result.input_tokens, result.output_tokens = meta_out["input_tokens"], meta_out["output_tokens"]
            result.cost_inr = meta_out["estimated_cost_inr"]
            result.ocr_confidence = meta_out["ocr_mean_confidence"]
            # Projection inputs: the exact prompt that WOULD be sent to an LLM for this document.
            user_prompt, _ = build_user_prompt(processed.text.full_text, settings.llm_max_input_chars)
            result.prompt_tokens_est = estimate_tokens(SYSTEM_PROMPT) + estimate_tokens(user_prompt)
            reference_output = {k: v for k, v in gt.items() if k not in ("_meta", "expected_validation")}
            result.output_tokens_est = estimate_tokens(json.dumps(reference_output, separators=(",", ":")))
        except BillSightError as exc:
            result.error = f"{type(exc).__name__}: {exc.message}"
        except Exception as exc:  # a crash is a result, not a reason to stop the evaluation
            result.error = f"{type(exc).__name__}: {exc}"
        result.seconds = round(time.perf_counter() - started, 3)
        results.append(result)
        status = "ok " if result.processed and result.comparison["exact_match"] else ("ERR" if result.error else "diff")
        progress(f"[{index:>2}/{len(items)}] {status} {path.name:<46} {result.seconds:>5.1f}s")
    return results


# ------------------------------------------------------------------ aggregation
def _acc(correct: int, total: int) -> dict:
    return {"correct": correct, "total": total, "accuracy": rate(correct, total)}


def aggregate(results: list[DocResult]) -> dict:
    total = len(results)
    processed = [r for r in results if r.processed]
    out: dict = {"documents": total, "processed": len(processed), "processing_success_rate": rate(len(processed), total)}

    def field_ok(r: DocResult, name: str) -> bool:
        return bool(r.processed and r.comparison["fields"].get(name))

    out["fields"] = {name: _acc(sum(field_ok(r, name) for r in results), total)
                     for name in HEADER_FIELDS + TAX_FIELDS + AMOUNT_FIELDS}

    # GSTIN: extraction (string equality) and format-check (valid/invalid/missing status)
    slots = [(r, role) for r in results for role in ("seller", "buyer")]
    out["gstin"] = {
        "extraction": _acc(sum(field_ok(r, f"{role}_gstin") for r, role in slots), len(slots)),
        "format_check": _acc(sum(bool(r.processed and r.gstin_predicted.get(role) == r.gstin_expected[role])
                                 for r, role in slots), len(slots)),
    }
    tp = sum(1 for r, role in slots if r.gstin_expected[role] == "invalid" and r.gstin_predicted.get(role) == "invalid")
    fp = sum(1 for r, role in slots if r.gstin_expected[role] != "invalid" and r.gstin_predicted.get(role) == "invalid")
    fn = sum(1 for r, role in slots if r.gstin_expected[role] == "invalid" and r.gstin_predicted.get(role) != "invalid")
    out["gstin"]["invalid_detection"] = {"tp": tp, "fp": fp, "fn": fn, **prf(tp, fp, fn)}

    # Line items: ground-truth items of documents that failed completely count as missed
    gt_items = sum(r.gt_items for r in results)
    pred_items = sum(r.comparison["lines"]["pred_items"] for r in processed)
    matched = sum(r.comparison["lines"]["matched"] for r in processed)
    line = {"documents_with_correct_count": _acc(sum(r.comparison["lines"]["count_match"] for r in processed), total),
            "items_in_ground_truth": gt_items, "items_extracted": pred_items, "items_matched": matched,
            **prf(matched, pred_items - matched, gt_items - matched)}
    line["fields"] = {k: _acc(sum(r.comparison["lines"]["field_correct"][k] for r in processed), gt_items)
                      for k in ("description", "hsn_code", "quantity", "unit", "rate", "amount", "full")}
    out["line_items"] = line

    # Taxes
    cells = [(r, k) for r in results for k in TAX_FIELDS]
    out["taxes"] = {
        "cell_accuracy": _acc(sum(field_ok(r, k) for r, k in cells), len(cells)),
        "split_correct_all_components": _acc(sum(all(field_ok(r, k) for k in TAX_FIELDS) for r in results), total),
    }

    out["document_exact_match"] = _acc(sum(bool(r.processed and r.comparison["exact_match"]) for r in results), total)

    # Arithmetic mismatch detection (document level)
    tp = sum(r.mismatch_expected and r.mismatch_detected for r in results)
    fp = sum((not r.mismatch_expected) and r.mismatch_detected for r in results)
    fn = sum(r.mismatch_expected and not r.mismatch_detected for r in results)
    tn = sum((not r.mismatch_expected) and (not r.mismatch_detected) for r in results)
    expected_checks = [(r, c) for r in results for c in r.expected_checks]
    out["arithmetic_detection"] = {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, **prf(tp, fp, fn), "accuracy": rate(tp + tn, total),
        "expected_check_recall": _acc(sum(c in r.failed_checks for r, c in expected_checks), len(expected_checks)),
        "false_positive_documents": [r.name for r in results if (not r.mismatch_expected) and r.mismatch_detected],
        "false_negative_documents": [r.name for r in results if r.mismatch_expected and not r.mismatch_detected],
    }

    def group(key: str) -> dict:
        groups: dict[str, list[DocResult]] = {}
        for r in results:
            groups.setdefault(getattr(r, key), []).append(r)
        summary = {}
        for name, rs in sorted(groups.items()):
            ok = [r for r in rs if r.processed]
            m = sum(r.comparison["lines"]["matched"] for r in ok)
            g = sum(r.comparison["lines"]["gt_items"] for r in ok)
            p = sum(r.comparison["lines"]["pred_items"] for r in ok)
            summary[name] = {
                "documents": len(rs),
                "exact_match": _acc(sum(bool(r.processed and r.comparison["exact_match"]) for r in rs), len(rs)),
                "grand_total": _acc(sum(field_ok(r, "grand_total") for r in rs), len(rs)),
                "line_item_f1": prf(m, p - m, g - m)["f1"],
                "mean_seconds": round(statistics.mean(r.seconds for r in rs), 2),
                "mean_ocr_confidence": (round(statistics.mean([r.ocr_confidence for r in rs if r.ocr_confidence is not None]), 1)
                                        if any(r.ocr_confidence is not None for r in rs) else None),
            }
        return summary

    out["by_source_kind"], out["by_template"], out["by_split"] = group("source_kind"), group("template"), group("split")
    seconds = [r.seconds for r in results if r.seconds is not None]
    out["timing"] = {"mean_seconds": round(statistics.mean(seconds), 2), "median_seconds": round(statistics.median(seconds), 2),
                     "max_seconds": round(max(seconds), 2), "total_seconds": round(sum(seconds), 1)} if seconds else {}
    needs = [r for r in processed if r.needs_review is not None]
    out["human_review"] = {"flagged_for_review": sum(bool(r.needs_review) for r in needs), "of": len(needs)}
    return out


def oracle_validation(gt_dir: Path, tolerance: float) -> dict:
    """Feed the *ground-truth* invoices (no extraction involved) to the validators.

    This isolates validator correctness from extraction errors: if this is not 100%, the validation
    logic itself is wrong.
    """
    rows = []
    for stem, gt in load_ground_truth(gt_dir).items():
        invoice, _ = Invoice.from_dict({k: v for k, v in gt.items() if k not in ("_meta", "expected_validation")})
        validate_invoice(invoice, None, tolerance)
        summary = invoice.validation.summary
        expected = gt["expected_validation"]
        failed = sorted({c["check"] for c in invoice.validation.arithmetic_checks if c["status"] == "fail"})
        gstin = {c["role"]: c["status"] for c in invoice.validation.gstin_checks}
        rows.append({
            "document": stem,
            "mismatch_ok": summary["arithmetic_mismatch_detected"] == (not expected["arithmetic_consistent"]),
            "checks_ok": all(c in failed for c in expected["expected_failed_checks"]) and
                         (expected["arithmetic_consistent"] is False or not failed),
            "gstin_ok": gstin["seller"] == expected["seller_gstin_status"] and gstin["buyer"] == expected["buyer_gstin_status"],
            "failed_checks": failed, "expected_checks": expected["expected_failed_checks"]})
    n = len(rows)
    return {"documents": n, "mismatch_detection": _acc(sum(r["mismatch_ok"] for r in rows), n),
            "expected_checks_fired_exactly": _acc(sum(r["checks_ok"] for r in rows), n),
            "gstin_status": _acc(sum(r["gstin_ok"] for r in rows), n),
            "failures": [r for r in rows if not (r["mismatch_ok"] and r["checks_ok"] and r["gstin_ok"])]}


def cost_summary(results: list[DocResult], settings: Settings, usd_to_inr: float) -> dict:
    """Measured cost (if an LLM actually ran) and clearly-labelled projections for priced models."""
    processed = [r for r in results if r.processed]
    out: dict = {"usd_to_inr": usd_to_inr, "documents": len(processed)}
    llm_docs = [r for r in processed if r.input_tokens is not None]
    out["measured_llm"] = None
    if llm_docs:
        costs = [r.cost_inr for r in llm_docs if r.cost_inr is not None]
        out["measured_llm"] = {
            "documents": len(llm_docs), "mean_input_tokens": round(statistics.mean(r.input_tokens for r in llm_docs)),
            "mean_output_tokens": round(statistics.mean(r.output_tokens or 0 for r in llm_docs)),
            "cost_per_100_requests_inr": round(statistics.mean(costs) * 100, 2) if costs and len(costs) == len(llm_docs) else None}
    in_est = [r.prompt_tokens_est for r in processed if r.prompt_tokens_est]
    out_est = [r.output_tokens_est for r in processed if r.output_tokens_est]
    projections = []
    if in_est and out_est:
        mean_in, mean_out = statistics.mean(in_est), statistics.mean(out_est)
        pricing = json.loads(Path(settings.pricing_file).read_text(encoding="utf-8")).get("models", {})
        for key, entry in pricing.items():
            provider, model = key.split("/", 1)
            price = get_price(settings, provider, model)
            if price is None:
                continue
            usd = (mean_in * price.input_per_mtok + mean_out * price.output_per_mtok) / 1_000_000
            projections.append({"model": key, "input_usd_per_mtok": price.input_per_mtok,
                                "output_usd_per_mtok": price.output_per_mtok, "mean_input_tokens": round(mean_in),
                                "mean_output_tokens": round(mean_out), "usd_per_request": usd,
                                "usd_per_100": usd * 100, "inr_per_100": usd * 100 * usd_to_inr,
                                "source_url": price.source_url, "confidence": price.confidence,
                                "free_tier_available": price.free_tier_available})
    out["projections"] = sorted(projections, key=lambda p: p["usd_per_100"])
    ocr_docs = [r for r in processed if r.source_kind != "digital_pdf"]
    out["measured_local"] = {"mean_seconds_all": round(statistics.mean(r.seconds for r in processed), 2) if processed else None,
                             "mean_seconds_ocr_docs": round(statistics.mean(r.seconds for r in ocr_docs), 2) if ocr_docs else None,
                             "mean_seconds_digital_pdf": (round(statistics.mean(r.seconds for r in processed if r.source_kind == "digital_pdf"), 2)
                                                          if any(r.source_kind == "digital_pdf" for r in processed) else None)}
    return out
