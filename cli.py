#!/usr/bin/env python
"""Command-line extraction: process one or more invoices and write JSON / CSV / Excel.

    python cli.py invoice.pdf photo.jpg --mode rules --json out.json --csv out.csv --xlsx out.xlsx

With several inputs, --json writes a list; --csv and --xlsx contain one invoice per source file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import load_settings
from src.export.tabular_export import to_csv, to_xlsx
from src.pipeline import process_document
from src.utils.errors import BillSightError
from src.utils.logging_config import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract and validate Indian GST invoices.")
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--mode", choices=["auto", "llm", "rules"], default=None)
    parser.add_argument("--json", type=Path, help="write JSON here (default: print to stdout)")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--xlsx", type=Path)
    args = parser.parse_args()

    settings = load_settings()
    setup_logging("WARNING")
    done: list[tuple[str, dict]] = []
    status = 0
    for path in args.files:
        try:
            result = process_document(path.read_bytes(), path.name, settings, mode=args.mode, with_previews=False)
        except (BillSightError, OSError) as exc:
            print(f"{path.name}: ERROR: {getattr(exc, 'message', exc)}", file=sys.stderr)
            status = 1
            continue
        invoice = result.invoice.to_dict()
        done.append((path.name, invoice))
        v = invoice["validation"]
        print(f"{path.name}: {'OK' if not v['needs_review'] else 'NEEDS REVIEW'} "
              f"({v['summary']['arithmetic_failed']} failed arithmetic checks, "
              f"{v['summary']['gstin_invalid']} invalid GSTINs)", file=sys.stderr)
    payload = [dict(source_file=name, **inv) for name, inv in done]
    text = json.dumps(payload[0] if len(payload) == 1 else payload, indent=2, ensure_ascii=False)
    if args.json:
        args.json.write_text(text, encoding="utf-8")
    elif not (args.csv or args.xlsx):
        print(text)
    if args.csv:
        args.csv.write_bytes(to_csv(done))
    if args.xlsx:
        args.xlsx.write_bytes(to_xlsx(done))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
