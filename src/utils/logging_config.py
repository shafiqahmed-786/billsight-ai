"""Logging setup with secret redaction. Logs record sizes, timings and outcomes only; document
text and API keys are never logged."""
from __future__ import annotations

import logging
import os
import re

_KEY_PATTERNS = re.compile(r"(AIza[0-9A-Za-z_\-]{20,}|gsk_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z_\-]{20,}|"
                           r"Bearer\s+[0-9A-Za-z._\-]{16,})")


class RedactSecretsFilter(logging.Filter):
    def _secrets(self) -> list[str]:
        values = []
        for name, value in os.environ.items():
            if any(tag in name.upper() for tag in ("KEY", "TOKEN", "SECRET", "PASSWORD")) and len(value) >= 8:
                values.append(value)
        return values

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        for secret in self._secrets():
            message = message.replace(secret, "[REDACTED]")
        record.msg, record.args = _KEY_PATTERNS.sub("[REDACTED]", message), None
        return True


def setup_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    if getattr(root, "_billsight_configured", False):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    handler.addFilter(RedactSecretsFilter())
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root._billsight_configured = True  # type: ignore[attr-defined]
    logging.getLogger("pdfminer").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
