"""JSON export. The exported document is exactly the structure shown in the UI."""
from __future__ import annotations

import json


def to_json(invoice_dict: dict, *, indent: int = 2) -> str:
    return json.dumps(invoice_dict, indent=indent, ensure_ascii=False)


def to_json_bytes(invoice_dict: dict) -> bytes:
    return to_json(invoice_dict).encode("utf-8")
