"""Result objects produced by the validators."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

PASS, FAIL, WARN, SKIPPED = "pass", "fail", "warn", "skipped"


@dataclass
class CheckResult:
    check: str  # machine name, e.g. "grand_total_reconciliation"
    label: str  # human name, e.g. "Grand total reconciles"
    status: str  # pass | fail | warn | skipped
    message: str
    reported: float | None = None  # value printed on the invoice (as extracted)
    calculated: float | None = None  # value recomputed from other extracted fields
    difference: float | None = None  # reported - calculated
    line_index: int | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        for key in ("reported", "calculated", "difference"):
            if data[key] is not None:
                data[key] = round(data[key], 2)
        return data


@dataclass
class GSTINCheck:
    role: str  # seller | buyer
    raw: str | None
    normalized: str | None
    status: str  # valid | invalid | missing
    message: str
    state_code: str | None = None
    state_name: str | None = None
    pan: str | None = None
    rule_results: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)
