#!/usr/bin/env python
"""Run the whole automated test suite (no API key, no network needed).

    python scripts/run_tests.py          # same as: python -m unittest discover -s tests -t .
    python -m pytest                     # also works if pytest is installed
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    print(f"\nTests run: {result.testsRun}, failures: {len(result.failures)}, errors: {len(result.errors)}, "
          f"skipped: {len(result.skipped)}")
    raise SystemExit(0 if result.wasSuccessful() else 1)
