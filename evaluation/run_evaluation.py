#!/usr/bin/env python
"""Run the full evaluation with one command:

    python evaluation/run_evaluation.py                 # rules fallback + real OCR (no API key needed)
    python evaluation/run_evaluation.py --mode llm      # LLM path (needs a key in .env)
    python evaluation/run_evaluation.py --mode auto     # LLM if configured, else rules

Writes (in evaluation/):
    evaluation_report.md                        human-readable report
    results/<tag>_results.json                  all metrics + per-document predictions
    results/<tag>_per_document.csv              one row per document
    results/<tag>_failures.csv                  every field mismatch
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_settings  # noqa: E402
from src.evaluation.evaluator import aggregate, cost_summary, oracle_validation, run_evaluation  # noqa: E402
from src.evaluation.report import build_report, failures_csv, per_document_csv  # noqa: E402
from src.utils.file_utils import GROUND_TRUTH_DIR, SAMPLE_DIR  # noqa: E402
from src.utils.logging_config import setup_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate BillSight AI on the bundled synthetic invoices.")
    parser.add_argument("--mode", choices=["rules", "llm", "auto"], default="rules",
                        help="extraction engine (default: rules, which needs no API key)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N documents (quick smoke run)")
    parser.add_argument("--tag", default=None, help="file-name prefix for result files")
    args = parser.parse_args()

    settings = load_settings()
    setup_logging("WARNING")
    if args.mode == "llm" and not settings.llm_configured:
        print("ERROR: --mode llm needs a configured provider. Set LLM_PROVIDER and an API key in .env "
              "(see .env.example), or run without --mode to evaluate the rules fallback.", file=sys.stderr)
        return 2
    if args.mode == "auto" and not settings.llm_configured:
        print("NOTE: no LLM configured; 'auto' will use the rules fallback (reported as such).")

    print(f"Evaluating {SAMPLE_DIR} against {GROUND_TRUTH_DIR} (mode={args.mode})\n")
    results = run_evaluation(settings, args.mode, SAMPLE_DIR, GROUND_TRUTH_DIR, limit=args.limit)
    agg = aggregate(results)
    oracle = oracle_validation(GROUND_TRUTH_DIR, settings.amount_tolerance_inr)
    cost = cost_summary(results, settings, settings.usd_to_inr)

    methods = Counter((r.predicted or {}).get("extraction_metadata", {}).get("method") for r in results if r.processed)
    llm_docs = methods.get("llm", 0)
    if llm_docs and llm_docs == sum(methods.values()):
        label = f"LLM extraction ({settings.llm_provider} / {settings.llm_model})"
    elif llm_docs:
        label = f"Mixed: {llm_docs} documents by LLM, {methods.get('rules', 0)} by the rules fallback"
    else:
        label = "Rules-based fallback (deterministic, no LLM) + local Tesseract OCR"
    config = {"label": label, "llm_evaluated": llm_docs > 0, "tolerance": settings.amount_tolerance_inr,
              "mode": args.mode}

    tag = args.tag or ("llm" if llm_docs else "rules")
    out_dir = ROOT / "evaluation" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"config": config, "aggregate": agg, "oracle_validation": oracle, "cost": cost,
               "documents": [dataclasses.asdict(r) for r in results]}
    (out_dir / f"{tag}_results.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    (out_dir / f"{tag}_per_document.csv").write_text(per_document_csv(results), encoding="utf-8")
    (out_dir / f"{tag}_failures.csv").write_text(failures_csv(results), encoding="utf-8")
    report = build_report(results=results, agg=agg, oracle=oracle, cost=cost, config=config,
                          notes_path=ROOT / "evaluation" / "error_analysis_notes.md")
    (ROOT / "evaluation" / "evaluation_report.md").write_text(report, encoding="utf-8")

    pct = lambda a: "n/a" if a["accuracy"] is None else f"{a['accuracy'] * 100:.1f}% ({a['correct']}/{a['total']})"  # noqa: E731
    print("\n" + "=" * 70)
    print(f"Configuration           : {label}")
    print(f"Documents               : {agg['documents']} (processed {agg['processed']})")
    print(f"Document exact match    : {pct(agg['document_exact_match'])}")
    print(f"Grand total accuracy    : {pct(agg['fields']['grand_total'])}")
    print(f"Line items F1           : {agg['line_items']['f1'] * 100:.1f}%")
    print(f"GSTIN extraction        : {pct(agg['gstin']['extraction'])}")
    a = agg["arithmetic_detection"]
    fmt_pr = lambda v: "n/a" if v is None else f"{v:.2f}"  # noqa: E731
    print(f"Mismatch detection      : precision {fmt_pr(a['precision'])} recall {fmt_pr(a['recall'])} (TP {a['tp']} FP {a['fp']} FN {a['fn']} TN {a['tn']})")
    print(f"Report                  : evaluation/evaluation_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
