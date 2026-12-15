#!/usr/bin/env python
"""Compare rules-based extraction and LLM extraction side by side on the same invoice.

    python evaluation/compare_engines.py sample_data/invoices/heldout01_boxed_digital.pdf
    python evaluation/compare_engines.py sample_data/invoices/inv01_classic_digital.pdf --json

If a matching file exists in sample_data/ground_truth/<stem>.json (or --ground-truth is given),
both engine outputs are scored against ground truth using src/evaluation/metrics.py.
If no LLM is configured in .env, the LLM column clearly reports that it is not configured
without fabricating results.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Settings, load_settings  # noqa: E402
from src.evaluation.metrics import compare_document  # noqa: E402
from src.extraction.llm_client import ChatProvider  # noqa: E402
from src.pipeline import process_document  # noqa: E402
from src.utils.errors import BillSightError  # noqa: E402
from src.utils.file_utils import GROUND_TRUTH_DIR  # noqa: E402
from src.utils.logging_config import setup_logging  # noqa: E402


def _summarize(inv: dict, gt: dict | None) -> dict:
    meta = inv["extraction_metadata"]
    val = inv["validation"]
    summary = {
        "method": meta["method"],
        "provider": meta["provider"],
        "model": meta["model"],
        "is_fallback": meta["is_fallback"],
        "processing_time_seconds": meta["processing_time_seconds"],
        "input_tokens": meta["input_tokens"],
        "output_tokens": meta["output_tokens"],
        "total_tokens": meta.get("total_tokens"),
        "estimated_cost_inr": meta["estimated_cost_inr"],
        "seller_name": inv["seller"]["name"],
        "buyer_name": inv["buyer"]["name"],
        "seller_gstin": inv["seller"]["gstin"],
        "buyer_gstin": inv["buyer"]["gstin"],
        "invoice_number": inv["invoice_number"],
        "invoice_date": inv["invoice_date"],
        "line_item_count": len(inv["line_items"]),
        "subtotal": inv["subtotal"],
        "grand_total": inv["grand_total"],
        "is_valid": val["is_valid"],
        "needs_review": val["needs_review"],
        "arithmetic_failed": val["summary"].get("arithmetic_failed"),
        "gstin_invalid": val["summary"].get("gstin_invalid"),
    }
    if gt is not None:
        cmp = compare_document(inv, gt)
        summary["ground_truth_comparison"] = {
            "exact_match": cmp["exact_match"],
            "fields_matched": sum(1 for v in cmp["fields"].values() if v),
            "fields_total": len(cmp["fields"]),
            "line_items_matched": cmp["lines"]["matched"],
            "line_items_gt": cmp["lines"]["gt_items"],
            "mismatches": cmp["mismatches"],
        }
    return summary


def compare_invoice_engines(
    doc_path: Path,
    settings: Settings,
    gt_path: Path | None = None,
    provider: ChatProvider | None = None,
) -> dict:
    """Run rules extraction and (when configured/provided) LLM extraction on one document."""
    data = doc_path.read_bytes()
    gt = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path and gt_path.exists() else None

    rules_res = process_document(data, doc_path.name, settings, mode="rules", with_previews=False)
    rules_summary = _summarize(rules_res.invoice.to_dict(), gt)

    llm_summary: dict
    if provider is None and not settings.llm_configured:
        llm_summary = {
            "configured": False,
            "error": "No LLM provider configured in .env (set LLM_PROVIDER and an API key to compare).",
        }
    else:
        try:
            llm_res = process_document(data, doc_path.name, settings, mode="llm", provider=provider, with_previews=False)
            llm_summary = {"configured": True, **_summarize(llm_res.invoice.to_dict(), gt)}
        except BillSightError as exc:
            llm_summary = {"configured": True, "error": exc.message}

    return {
        "document": doc_path.name,
        "ground_truth": str(gt_path) if gt is not None else None,
        "rules": rules_summary,
        "llm": llm_summary,
    }


def _fmt(value) -> str:
    return "null" if value is None else str(value)


def _print_table(report: dict) -> None:
    rules = report["rules"]
    llm = report["llm"]
    print(f"\nDocument: {report['document']}")
    if report["ground_truth"]:
        print(f"Ground truth: {report['ground_truth']}")
    print("-" * 78)
    print(f"{'Metric':<26} | {'Rules':<24} | {'LLM':<24}")
    print("-" * 78)

    if "error" in llm:
        llm_get = lambda k: "(unavailable)" if k != "model" else llm["error"][:24]  # noqa: E731
    else:
        llm_get = lambda k: _fmt(llm.get(k))  # noqa: E731

    rows = [
        ("model", _fmt(rules["model"]), llm_get("model")),
        ("time_s", _fmt(rules["processing_time_seconds"]), llm_get("processing_time_seconds")),
        ("seller_name", _fmt(rules["seller_name"])[:24], llm_get("seller_name")[:24]),
        ("buyer_name", _fmt(rules["buyer_name"])[:24], llm_get("buyer_name")[:24]),
        ("invoice_number", _fmt(rules["invoice_number"]), llm_get("invoice_number")),
        ("invoice_date", _fmt(rules["invoice_date"]), llm_get("invoice_date")),
        ("line_item_count", _fmt(rules["line_item_count"]), llm_get("line_item_count")),
        ("subtotal", _fmt(rules["subtotal"]), llm_get("subtotal")),
        ("grand_total", _fmt(rules["grand_total"]), llm_get("grand_total")),
        ("arithmetic_failed", _fmt(rules["arithmetic_failed"]), llm_get("arithmetic_failed")),
        ("tokens (in/out)", "n/a", f"{llm.get('input_tokens')}/{llm.get('output_tokens')}" if "error" not in llm else "n/a"),
        ("cost_inr", _fmt(rules["estimated_cost_inr"]), llm_get("estimated_cost_inr")),
    ]
    if "ground_truth_comparison" in rules:
        r_gt = rules["ground_truth_comparison"]
        l_gt = llm.get("ground_truth_comparison", {})
        rows.extend([
            ("gt_exact_match", str(r_gt["exact_match"]), str(l_gt.get("exact_match", "n/a"))),
            ("gt_fields_matched", f"{r_gt['fields_matched']}/{r_gt['fields_total']}",
             f"{l_gt['fields_matched']}/{l_gt['fields_total']}" if l_gt else "n/a"),
            ("gt_lines_matched", f"{r_gt['line_items_matched']}/{r_gt['line_items_gt']}",
             f"{l_gt['line_items_matched']}/{l_gt['line_items_gt']}" if l_gt else "n/a"),
        ])
    for metric, r_val, l_val in rows:
        print(f"{metric:<26} | {r_val:<24} | {l_val:<24}")
    if "error" in llm:
        print(f"\nLLM note: {llm['error']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare rules vs LLM extraction on one invoice.")
    parser.add_argument("file", type=Path, help="Path to PDF/PNG/JPG invoice")
    parser.add_argument("--ground-truth", type=Path, default=None, help="Optional ground-truth JSON")
    parser.add_argument("--json", action="store_true", help="Print full JSON comparison")
    args = parser.parse_args()

    settings = load_settings()
    setup_logging("WARNING")
    gt_path = args.ground_truth
    if gt_path is None:
        candidate = GROUND_TRUTH_DIR / f"{args.file.stem}.json"
        if candidate.exists():
            gt_path = candidate

    report = compare_invoice_engines(args.file, settings, gt_path)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        _print_table(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
